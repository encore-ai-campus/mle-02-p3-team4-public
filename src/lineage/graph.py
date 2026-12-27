"""Neo4j 읽기 전용 연결과 Cypher. 실행한 쿼리는 query_log에 남긴다."""

import logging
import os
from neo4j import READ_ACCESS, GraphDatabase

from . import config, tracing
from .query_log import record_query

logger = logging.getLogger(__name__)

VECTOR_CTX = """
CALL db.index.vector.queryNodes('ctx_embedding', $k, $v) YIELD node, score
WITH node, score WHERE node.project = $project
MATCH (node)-[:FROM]->(a:Paper {project:$project}), (node)-[:ABOUT]->(b:Paper {project:$project})
OPTIONAL MATCH (a)-[c:CITES]->(b)
RETURN a.pid AS citing_id, a.title AS citing, b.pid AS cited_id, b.title AS cited,
       c.labels AS labels, node.text AS text, node.cid AS cid, score
"""
VECTOR_PAPER = """
CALL db.index.vector.queryNodes('paper_embedding', $k, $v) YIELD node, score
WITH node, score WHERE node.project = $project
RETURN node.pid AS id, node.title AS title, node.year AS year, coalesce(node.abstract, node.tldr, "") AS summary, score
"""
# 색인은 전체 라벨을 검색한다. 태그 필터는 반환 전에 적용하므로,
# 같은 DB에 다른 프로젝트가 섞여 있으면 ANN/텍스트 후보 수가 요청보다 적을 수 있다.
# 본문 청크 (scripts/load_fulltext.py를 실행한 DB에만 있다)
CHUNK_INDEX = """
SHOW INDEXES YIELD name, state, type, entityType, labelsOrTypes, properties
WHERE state='ONLINE' AND entityType='NODE' AND labelsOrTypes=['Chunk']
  AND ((name='chunk_embedding' AND type='VECTOR' AND properties=['embedding'])
    OR (name='chunk_text' AND type='FULLTEXT' AND properties=['text']))
RETURN name
"""
PAGE_TRANSLATIONS = """
UNWIND $pages AS ref
MATCH (p:Page {project:$project, pid:ref.pid, page:ref.page})
RETURN p.pid AS pid, p.page AS page, p.ko_text AS ko_text, p.text AS text
"""

CITES_EXISTS = """
MATCH (:Paper {pid:$a, project:$project})-[c:CITES]->(:Paper {pid:$b, project:$project})
RETURN count(c) AS n
"""

CHUNK_RETURN = """
RETURN c.chunk_id AS chunk_id, p.pid AS pid, p.title AS title, c.page AS page, c.end_page AS end_page,
       c.section AS section, p.url AS url, p.canonical_url AS canonical_url, c.text AS text, score
"""
VECTOR_CHUNK = """
CALL db.index.vector.queryNodes('chunk_embedding', $k, $v) YIELD node AS c, score
WITH c, score WHERE c.project = $project
MATCH (p:Paper {pid: c.pid, project:$project})
""" + CHUNK_RETURN
WORD_CHUNK = """
CALL db.index.fulltext.queryNodes('chunk_text', $q, {limit: $pool}) YIELD node AS c, score
WHERE c.project = $project AND ($ids IS NULL OR c.pid IN $ids)
MATCH (p:Paper {pid: c.pid, project:$project})-[:HAS_PAGE]->(:Page {project:$project})-[:HAS_CHUNK]->(c)
WITH DISTINCT p, c, score ORDER BY score DESC, c.chunk_id ASC LIMIT $k
""" + CHUNK_RETURN
SCOPED_CHUNK = """
MATCH (p:Paper {project:$project})-[:HAS_PAGE]->(:Page {project:$project})-[:HAS_CHUNK]->(c:Chunk {project:$project})
WHERE p.pid IN $ids AND c.embedding IS NOT NULL
WITH DISTINCT p, c
WITH p, c, vector.similarity.cosine(c.embedding, $v) AS score
ORDER BY score DESC LIMIT $k
""" + CHUNK_RETURN
# 한글 번역 조각 (config.BODY_LANG="ko"). 영어 조회와 노드·색인 이름만 다르다
# 근거에 붙일 한글 번역
KO_CONTEXTS = "UNWIND $ids AS cid MATCH (x:CitationContext {cid: cid, project:$project}) WHERE x.ko_text IS NOT NULL RETURN x.cid AS id, x.ko_text AS ko"
KO_ABSTRACTS = "UNWIND $ids AS pid MATCH (p:Paper {pid: pid, project:$project}) WHERE p.abstract_ko IS NOT NULL RETURN p.pid AS id, p.abstract_ko AS ko"


def korean(query: str) -> str:
    return (query.replace("'ctx_embedding'", "'ko_ctx_embedding'").replace("'paper_embedding'", "'ko_paper_embedding'").replace("chunk_embedding", "ko_chunk_embedding").replace("'chunk_text'", "'ko_chunk_text'")
            .replace("HAS_CHUNK", "HAS_KO_CHUNK").replace("c:Chunk ", "c:KoChunk "))


# 이름 나온 논문이 인용한 앞 논문 가운데 본문이 있는 것. 인용 경로의 앞쪽 원문을 붙인다
CITED_PAPERS = """
MATCH (p:Paper {project:$project})-[:CITES]->(o:Paper {project:$project})
WHERE p.pid IN $ids AND NOT o.pid IN $ids AND EXISTS { (o)-[:HAS_PAGE]->(:Page {project:$project}) }
RETURN DISTINCT o.pid AS pid
"""
# 이름 나온 논문을 고치거나 비교한 후속 논문. 그 본문에 개선점·한계·평가 데이터셋이 적혀 있다
FOLLOW_PAPERS = """
MATCH (p:Paper {project:$project})-[r:CITES]->(o:Paper {project:$project})
WHERE o.pid IN $ids AND NOT p.pid IN $ids AND any(l IN r.labels WHERE l IN ['CRITIQUES','CONTRASTS','OUTPERFORMS','EXTENDS'])
RETURN DISTINCT p.pid AS pid
"""
EDGES_FROM = """
UNWIND $ids AS pid
MATCH (p:Paper {pid: pid, project:$project})-[c:CITES]->(q:Paper {project:$project})
WHERE $strong IS NULL OR any(l IN c.labels WHERE l IN $strong)
OPTIONAL MATCH (x:CitationContext {project:$project})-[:FROM]->(p), (x)-[:ABOUT]->(q)
WITH p, q, c, collect(CASE WHEN x IS NULL THEN null ELSE {cid: x.cid, text: x.text} END)[0..3] AS sentences
RETURN p.pid AS citing_id, p.title AS citing, q.pid AS cited_id, q.title AS cited, c.labels AS labels,
       c.label_source AS label_source, sentences, [s IN sentences | s.text] AS texts
"""
# 양 끝 논문을 아는 두 단계 경로. 두 인용 모두 문장이 있는 것만, 문장이 많은 경로부터
PATHS_BETWEEN = """
MATCH (a:Paper {pid:$start, project:$project})-[r1:CITES]->(m:Paper {project:$project})-[r2:CITES]->(z:Paper {pid:$end, project:$project})
OPTIONAL MATCH (x:CitationContext {project:$project})-[:FROM]->(a), (x)-[:ABOUT]->(m)
WITH a, m, z, r1, r2, x ORDER BY x.cid
WITH a, m, z, r1, r2, collect(CASE WHEN x IS NULL THEN null ELSE {cid: x.cid, text: x.text} END) AS first
WHERE size(first) > 0
OPTIONAL MATCH (y:CitationContext {project:$project})-[:FROM]->(m), (y)-[:ABOUT]->(z)
WITH a, m, z, r1, r2, first, y ORDER BY y.cid
WITH a, m, z, r1, r2, first, collect(CASE WHEN y IS NULL THEN null ELSE {cid: y.cid, text: y.text} END) AS second
WHERE size(second) > 0
RETURN a.pid AS start_id, a.title AS start, m.pid AS mid_id, m.title AS mid, z.pid AS end_id, z.title AS end,
       r1.labels AS labels1, r1.label_source AS source1, first[0..3] AS sentences1,
       r2.labels AS labels2, r2.label_source AS source2, second[0..3] AS sentences2
ORDER BY CASE WHEN m.pid IN $linked THEN 0 ELSE 1 END, size(first) + size(second) DESC, mid_id
LIMIT $k
"""
EDGES_TO = """
UNWIND $ids AS pid
MATCH (q:Paper {project:$project})-[c:CITES]->(p:Paper {pid: pid, project:$project})
WHERE any(l IN c.labels WHERE l IN ['CRITIQUES','CONTRASTS','OUTPERFORMS','EXTENDS'])
OPTIONAL MATCH (x:CitationContext {project:$project})-[:FROM]->(q), (x)-[:ABOUT]->(p)
WITH q, p, c, collect(CASE WHEN x IS NULL THEN null ELSE {cid: x.cid, text: x.text} END)[0..3] AS sentences
ORDER BY size(c.labels) DESC, q.cited_by_openalex DESC
WITH p, collect({citing_id: q.pid, citing: q.title, cited_id: p.pid, cited: p.title, labels: c.labels,
                 label_source: c.label_source, sentences: sentences})[0..$per] AS rows
UNWIND rows AS r
RETURN r.citing_id AS citing_id, r.citing AS citing, r.cited_id AS cited_id, r.cited AS cited, r.labels AS labels,
       r.label_source AS label_source, r.sentences AS sentences, [s IN r.sentences | s.text] AS texts
"""
# 두 논문이 함께 인용한 논문. 양쪽 인용 문장이 모두 있는 것을 먼저
COMMON_CITED = """
MATCH (a:Paper {pid:$a, project:$project})-[r1:CITES]->(m:Paper {project:$project})<-[r2:CITES]-(b:Paper {pid:$b, project:$project})
OPTIONAL MATCH (x:CitationContext {project:$project})-[:FROM]->(a), (x)-[:ABOUT]->(m)
WITH a, b, m, r1, r2, collect(CASE WHEN x IS NULL THEN null ELSE {cid: x.cid, text: x.text} END)[0..2] AS first
OPTIONAL MATCH (y:CitationContext {project:$project})-[:FROM]->(b), (y)-[:ABOUT]->(m)
WITH a, b, m, r1, r2, first, collect(CASE WHEN y IS NULL THEN null ELSE {cid: y.cid, text: y.text} END)[0..2] AS second
WHERE size(first) > 0 AND size(second) > 0
RETURN a.pid AS a_id, a.title AS a, b.pid AS b_id, b.title AS b, m.pid AS mid_id, m.title AS mid,
       r1.labels AS labels1, r1.label_source AS source1, first, r2.labels AS labels2, r2.label_source AS source2, second
ORDER BY size(first) + size(second) DESC, m.pid LIMIT $k
"""
PAPER_INFO = """
UNWIND $ids AS pid MATCH (p:Paper {pid: pid, project:$project})
RETURN p.pid AS pid, p.title AS title, p.year AS year, coalesce(p.tldr, left(p.abstract, 600)) AS summary
"""
AUTHORS_OF = """
UNWIND $ids AS pid
MATCH (p:Paper {pid: pid, project:$project})<-[:AUTHORED]-(au:Author {project:$project})-[:AUTHORED]->(o:Paper {project:$project}) WHERE o <> p
RETURN au.name AS author, p.pid AS paper_id, collect(DISTINCT o.pid) AS other_ids, collect(DISTINCT o.title) AS others
"""
PAPERS_BY_AUTHOR = """
UNWIND $names AS n
MATCH (au:Author {name:n, project:$project})-[:AUTHORED]->(p:Paper {project:$project})
RETURN au.name AS author, collect(p.pid) AS ids, collect(p.title) AS titles
"""
SHARED_AUTHORS = """
MATCH (au:Author {project:$project})-[:AUTHORED]->(p:Paper {project:$project}) WHERE p.pid IN $ids
WITH au, collect(p.pid) AS ps WHERE size(ps) >= 2
MATCH (au)-[:AUTHORED]->(o:Paper {project:$project})
RETURN au.name AS author, ps AS shared_ids, collect(o.pid) AS all_ids, collect(o.title) AS all_titles
"""
NAMES = "MATCH (p:Paper {project:$project}) RETURN p.pid AS id, p.title AS title"
AUTHOR_NAMES = "MATCH (a:Author {project:$project}) RETURN a.name AS name"
CONTEXT_TEXTS = """
MATCH (x:CitationContext {project:$project})-[:FROM]->(:Paper {project:$project}),
      (x)-[:ABOUT]->(:Paper {project:$project})
RETURN DISTINCT x.cid AS cid, x.text AS text
"""


# 논문 계보 탐색 탭
LINEAGE_PAPERS = """
MATCH (p:Paper {project:$project})
OPTIONAL MATCH (p)<-[c:CITES]-(:Paper {project:$project})
RETURN p.pid AS pid, p.title AS title, p.year AS year, count(c) AS n
ORDER BY n DESC LIMIT 300
"""
_LINEAGE_EDGES = """
MATCH (a:Paper {{project:$project}})-[c:CITES]->(b:Paper {{project:$project}}) WHERE {side}.pid = $pid AND any(l IN c.labels WHERE l IN $labels)
OPTIONAL MATCH (x:CitationContext {{project:$project}})-[:FROM]->(a), (x)-[:ABOUT]->(b)
RETURN a.title AS citing, a.year AS citing_year, b.title AS cited, b.year AS cited_year, c.labels AS labels,
       c.label_source AS src, collect(coalesce(x.ko_text, x.text))[0..2] AS texts ORDER BY a.year DESC LIMIT 40
"""
LINEAGE_INCOMING = _LINEAGE_EDGES.format(side="b")      # 이 논문을 인용한 쪽
LINEAGE_OUTGOING = _LINEAGE_EDGES.format(side="a")      # 이 논문이 인용한 쪽


# ==============================================================
# 읽기 전용 세션을 연다
# 입력: driver / 반환: session
# ==============================================================
def open_session(driver):
    """읽기 전용 세션 하나. 세션은 요청(스레드)마다 따로 연다."""
    return driver.session(database=os.environ.get("NEO4J_DATABASE") or None, default_access_mode=READ_ACCESS)


# ==============================================================
# 드라이버와 읽기 전용 세션을 연다
# 입력: 없음 / 반환: (driver, session)
# ==============================================================
def connect():
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
                                  notifications_min_severity="OFF")
    return driver, open_session(driver)


# ==============================================================
# 읽기 쿼리 한 건 실행과 파일 기록
# 입력: session, 단계 이름, Cypher, 바인드 값 / 반환: 행 dict 목록
# ==============================================================
def fetch(session, stage: str, query: str, **params) -> list[dict]:
    if "$project" in query:
        params["project"] = config.PROJECT_TAG
    with tracing.span(stage, as_type="retriever") as obs, record_query(stage, query, params) as entry:
        rows = session.execute_read(lambda tx: tx.run(query, **params).data())     # 읽기 트랜잭션
        entry["rows"] = len(rows)
        if obs is not None:
            obs.update(metadata={"rows": len(rows)})                               # 값과 글은 보내지 않는다
    logger.info("%s: %d건", stage, len(rows))
    return rows
