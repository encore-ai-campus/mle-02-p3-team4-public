"""적재 후 README_poc.md의 홉 질문 일부를 Cypher로 확인한다.
실행: python scripts/check_hops.py   (load_neo4j.py와 같은 접속 환경변수)"""
import os
from neo4j import GraphDatabase
from load_neo4j import load_env

CHECKS = [
    ("1-hop #1 Self-RAG가 차별화한 선행연구",
     """MATCH (a:Paper {pid:'2310.11511'})-[c:CITES]->(b:Paper)
        WHERE any(l IN c.labels WHERE l IN ['CRITIQUES','CONTRASTS'])
        MATCH (x:CitationContext)-[:FROM]->(a), (x)-[:ABOUT]->(b)
        RETURN b.title AS answer, c.labels AS labels, collect(x.text)[0..2] AS evidence""",
     "Active Retrieval Augmented Generation"),
    ("1-hop #8 Patrick Lewis 논문",
     """MATCH (au:Author {name:'Patrick Lewis'})-[:AUTHORED]->(p:Paper) RETURN collect(p.title) AS answer""",
     "Dense Passage Retrieval"),
    ("2-hop #1 CRAG → Self-RAG → 차별화 대상",
     """MATCH (:Paper {pid:'2401.15884'})-[:CITES]->(m:Paper {pid:'2310.11511'})-[c:CITES]->(b:Paper)
        WHERE 'CRITIQUES' IN c.labels OR 'CONTRASTS' IN c.labels
        RETURN m.title AS via, b.title AS answer""",
     "Active Retrieval Augmented Generation"),
    ("2-hop #6 GraphRAG → Lost in the Middle → 검색기",
     """MATCH (:Paper {pid:'2404.16130'})-[:CITES]->(m:Paper {pid:'2307.03172'})-[c:CITES]->(b:Paper)
        WHERE 'USES' IN c.labels RETURN m.title AS via, b.title AS answer""",
     "Contrastive"),
    ("2-hop #8 DPR·REPLUG 공저자의 다른 논문",
     """MATCH (:Paper {pid:'2004.04906'})<-[:AUTHORED]-(au:Author)-[:AUTHORED]->(:Paper {pid:'2301.12652'})
        MATCH (au)-[:AUTHORED]->(p:Paper) WHERE NOT p.pid IN ['2004.04906','2301.12652']
        RETURN au.name AS via, collect(p.title) AS answer""",
     "Compositionality Gap"),
    ("2-hop #10 REPLUG·HippoRAG 공저자 → HippoRAG가 인용한 GraphRAG",
     """MATCH (:Paper {pid:'2301.12652'})<-[:AUTHORED]-(au:Author)-[:AUTHORED]->(h:Paper {pid:'2405.14831'})
        MATCH (h)-[:CITES]->(g:Paper {pid:'2404.16130'})
        MATCH (x:CitationContext)-[:FROM]->(h), (x)-[:ABOUT]->(g)
        RETURN au.name AS via, g.title AS answer, x.text AS evidence""",
     "Graph RAG"),
    ("데이터 품질: S2 매칭 오류 의심 엣지",
     """MATCH (a:Paper)-[c:CITES]->(b:Paper) WHERE 'UNCLEAR_TARGET' IN c.labels
        RETURN count(c) AS answer""", None),
    ("데이터 품질: 한 출처에만 있는 엣지",
     """MATCH (:Paper)-[c:CITES]->(:Paper)
        RETURN sum(CASE WHEN c.in_s2 AND NOT c.in_openalex THEN 1 ELSE 0 END) AS only_s2,
               sum(CASE WHEN c.in_openalex AND NOT c.in_s2 THEN 1 ELSE 0 END) AS only_openalex""", None),
]


# ==============================================================
# 여러 단계 경로를 확인한다.
# 입력: data/ 의 그래프 자료 / 반환: 출력
# ==============================================================
def main():
    load_env()
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    ok = 0
    with drv.session(database=os.environ.get("NEO4J_DATABASE") or None) as s:
        for name, q, expect in CHECKS:
            rows = s.run(q).data()
            text = str(rows)
            passed = expect is None or expect in text
            ok += passed
            print(f"[{'OK' if passed else 'FAIL'}] {name}\n    {text[:400]}")
    print(f"{ok}/{len(CHECKS)} 통과")
    drv.close()


if __name__ == "__main__":
    main()
