"""받은 본문을 정제·청킹해 Neo4j에 (Paper)-[:HAS_PAGE]->(Page)-[:HAS_CHUNK]->(Chunk)로 넣고 (청크는 한 쪽 안),
청크를 임베딩하고 단어 검색 색인을 만든다. 문서(논문) 정보는 Paper 노드에 둔다.

플래그가 없으면 세기만 한다(dry-run). 적재 범위는 src/lineage/config.py의 BODY_SCOPE이며 비어 있으면 적재하지 않는다.
범위나 청크 기준이 바뀌어 지워야 할 청크가 생기면 --replace를 줘야 지운다. 지울 청크에 임베딩이 있으면 --allow-delete-embedded도 줘야 하고(재임베딩은 유료), 이번 결과가 0청크면 지우지 않는다. 본문이 없는 논문은 초록을 0쪽 청크 하나로 넣는다. 청크 원문은 data_private/fulltext/chunks.jsonl에도 남긴다(커밋 안 함).
임베딩이 이미 있는 청크는 다시 계산하지 않는다. load_neo4j.py --reset을 했으면 이 스크립트를 다시 실행한다.

실행: python scripts/load_fulltext.py                                        # dry-run: 문서·청크 수만
      python scripts/load_fulltext.py --verify                               # 원본과 DB 대조 (읽기 전용)
      python scripts/load_fulltext.py --execute --confirm-database neo4j [--replace [--allow-delete-embedded]]
"""
import argparse
import base64                                                                                                 # 실행 옵션
import hashlib                                                                                                  # 본문·청크 해시
import json                                                                                                     # jsonl 기록
import logging                                                                                                  # 진행 로그
import os                                                                                                       # Neo4j 접속 값
import re                                                                                                       # arXiv 버전 표기
import sys                                                                                                      # 프로젝트 경로 추가
from time import perf_counter                                                                                   # 실행 시간
from concurrent.futures import ProcessPoolExecutor                                                              # PDF 병렬 추출
from pathlib import Path                                                                                        # 경로

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pypdf                                                                                                    # noqa: E402 - PDF 글 추출
import tiktoken                                                                                                 # noqa: E402 - 토큰 수 계산
from neo4j import GraphDatabase                                                                                 # noqa: E402 - 쓰기 세션

import run_modes                                                                                                 # noqa: E402 - 실행 방식
from fetch_fulltext import ARXIV_ID, OUT, file_of                                                               # noqa: E402 - 원문 위치
from lineage import chunking, config                                                                            # noqa: E402 - 청킹 규칙과 설정
from lineage.llm import EMBED_USAGE, embed                                                                 # noqa: E402 - 청크 임베딩

TAG = config.PROJECT_TAG                                                                                        # 이 프로젝트 노드 표시
BATCH = 200                                                                                                     # 임베딩 한 번에 보내는 개수
logger = logging.getLogger(__name__)
EXTRACTOR = f"pypdf {pypdf.__version__}"                                                                        # 추출기 버전


# ==============================================================
# PDF에서 쪽 글을 추출
# 입력: pid / 반환: (pid, 쪽 글 목록, 오류 유형)
# ==============================================================
def read_pdf(pid: str):
    """(pid, 쪽 글 목록, 오류). PDF가 없거나 못 읽으면 쪽 목록이 비어 있다."""
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    path = file_of(pid)
    if not path.exists():
        return pid, [], "no_pdf"
    try:
        return pid, [page.extract_text() or "" for page in pypdf.PdfReader(path).pages], None
    except Exception as error:      # 깨진 PDF 하나 때문에 전체를 멈추지 않는다
        return pid, [], type(error).__name__


# ==============================================================
# 글의 sha256
# 입력: text / 반환: 16진 문자열
# ==============================================================
def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ==============================================================
# 문서 출처·이력 값 (문서 테이블의 컬럼과 같은 이름)
# 입력: 논문, PDF 여부 / 반환: dict
# ==============================================================
def source_of(paper: dict, has_pdf: bool) -> dict:
    pid = paper["pid"]
    arxiv = bool(ARXIV_ID.fullmatch(pid))
    month = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}", pid)                                                        # arXiv ID의 제출 연월
    return {"data_source_id": "arxiv" if has_pdf else "openalex",          # 글을 가져온 곳 (PDF 없으면 OpenAlex 초록)
             "doc_key": pid, "doc_kind": "paper",
            "title": paper.get("title"), "issuer_nm": paper.get("venue"),
            "event_date": f"20{month.group(1)}-{month.group(2)}-01" if month else None,
            "canonical_url": f"https://arxiv.org/abs/{pid}" if arxiv else paper.get("url"),
            "artifact_id": hashlib.sha256(file_of(pid).read_bytes()).hexdigest() if has_pdf else None}


# ==============================================================
# 논문별 문서·청크를 생성
# 입력: 논문 목록 / 반환: (문서, 청크, 통계)
# ==============================================================
def build(papers: list[dict], *, encoding=None) -> tuple[list, list, dict]:
    """(문서 목록, 청크 목록, 통계). 문서에는 전체 본문과 쪽 목록이 들어 있다."""
    info = {p["pid"]: p for p in papers}                                                                        # pid로 논문 조회
    if encoding is None:
        encoding = tiktoken.get_encoding("cl100k_base")                                                             # 임베딩 모델의 토큰 방식
    docs, chunks = [], []                                                                                       # 결과
    stats = {"papers": len(papers), "fulltext": 0, "abstract_only": 0, "no_text": 0, "pdf_pages": 0, "errors": {}, "excluded": 0}
    skip = chunking.listed_exclusions()                                                                         # 확정 제외 청크 (목차·숫자 나열)
    with ProcessPoolExecutor() as pool:                                                                         # PDF 추출은 병렬
        for pid, pages, error in pool.map(read_pdf, list(info), chunksize=4):
            if error and error != "no_pdf":                                                                     # 읽지 못한 PDF 기록
                stats["errors"][pid] = error
            body, spans, found = chunking.chunk(pages) if pages else ("", [], [])                               # 본문과 청크 생성
            if found:
                status = "fulltext"
                stats["pdf_pages"] += len(pages)
                version = re.search(r"arXiv:\S+?v(\d+)", pages[0])      # 판 표기는 첫 쪽에 있다 (추출하면 쪽 끝에 온다)
            elif info[pid].get("abstract"):                                                                     # 본문이 없으면 초록 청크 하나
                status, version = "abstract_only", None
                body = chunking.tidy(info[pid]["abstract"])
                spans = [(0, 0, len(body))]
                found = [{"page": 0, "chunk_no": 0, "section": "Abstract", "start": 0, "end": len(body), "text": body}]
            else:
                stats["no_text"] += 1
                continue                                                                                        # 본문도 초록도 없음
            stats[status] += 1
            kept = chunking.drop_listed(pid, found, skip)                                                       # 제외 목록의 청크를 뺌 (번호는 그대로)
            stats["excluded"] += len(found) - len(kept)
            source = source_of(info[pid], status == "fulltext")
            docs.append({"pid": pid, "status": status, "version": f"v{version.group(1)}" if version else None,  # 문서와 쪽
                         **source, "body": body, "hash": sha(body),
                         "pages": [{"page": n, "file_page_no": n or None, "start": a, "end": b, "text": body[a:b],
                                    "hash": sha(body[a:b])} for n, a, b in spans]})
            chunks += [{"chunk_id": f"{pid}#p{c['page']}#c{c['chunk_no']}", "pid": pid,                        # 청크 ID는 pid#p쪽#c번호
                        "chunk_no": c["chunk_no"], "page": c["page"], "end_page": c["page"],
                        "start": c["start"], "end": c["end"], "section": c["section"], "text": c["text"],
                        "hash": sha(c["text"]), "tokens": len(encoding.encode(c["text"], disallowed_special=()))}
                       for c in kept]
    stats.update(pages=sum(len(d["pages"]) for d in docs), chunks=len(chunks))
    return docs, chunks, stats


# ==============================================================
# 이번 결과에 없어서 지워질 청크를 DB에서 센다 (읽기 전용)
# 입력: session, chunks / 반환: {"stale", "embedded", "tokens", "papers"}
# ==============================================================
def replace_plan(session, chunks: list) -> dict:
    row = session.run("MATCH (c:Chunk {project: $t}) WHERE NOT c.chunk_id IN $ids "
                      "RETURN count(c) AS stale, count(c.embedding) AS embedded, "
                      "coalesce(sum(CASE WHEN c.embedding IS NULL THEN 0 ELSE c.token_count END), 0) AS tokens, "
                      "count(DISTINCT c.pid) AS papers",
                      t=TAG, ids=[c["chunk_id"] for c in chunks]).single()
    return {k: int(row[k]) for k in ("stale", "embedded", "tokens", "papers")}


# ==============================================================
# 지우기를 허용해도 되는지 검사한다. 안 되면 SystemExit (DB는 건드리지 않음)
# - 지울 청크가 있으면 --replace 가 필요하다
# - 이번 결과가 비어 있으면(Paper 노드가 없거나 범위가 비었을 때) 전부 지우게 되므로 항상 거부한다
# - 임베딩이 있는 청크를 지우려면 --allow-delete-embedded 가 더 필요하다 (재임베딩에 유료 호출)
# 입력: 계획, 새 청크 수, --replace, --allow-delete-embedded / 반환: 없음
# ==============================================================
def check_replace(plan: dict, new_chunks: int, replace: bool, allow_embedded: bool) -> None:
    if not plan["stale"]:
        return
    if not replace:
        raise SystemExit(f"이번 결과에 없는 청크 {plan['stale']}개가 있습니다(임베딩 있는 것 {plan['embedded']}개). "
                         "지우고 반영하려면 --replace")
    if new_chunks == 0:
        raise SystemExit(f"이번 결과의 청크가 0개라 DB의 청크 {plan['stale']}개를 모두 지우게 됩니다. "
                         "Paper 노드와 BODY_SCOPE 를 확인하세요. 이 경우 --replace 로도 지우지 않습니다")
    if plan["embedded"] and not allow_embedded:
        cost = plan["tokens"] * 0.02 / 1_000_000                                 # text-embedding-3-small 100만 토큰당 $0.02
        raise SystemExit(f"임베딩이 있는 청크 {plan['embedded']}개(논문 {plan['papers']}편, 약 {plan['tokens']:,}토큰)가 지워집니다. "
                         f"같은 청크를 다시 임베딩하려면 유료 호출이 필요합니다(약 ${cost:.4f}). "
                         "정말 지우려면 --allow-delete-embedded 를 함께 주세요")


# ==============================================================
# 문서·페이지·청크를 Neo4j에 반영 (본문이 그대로인 청크의 임베딩은 유지)
# 입력: session, docs, chunks, replace / 반환: 없음
# ==============================================================
def load(session, docs: list, chunks: list, replace: bool, allow_embedded: bool = False) -> None:
    check_replace(replace_plan(session, chunks), len(chunks), replace, allow_embedded)                          # 쓰기 전에 검사
    session.run("CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE")
    session.run("CREATE CONSTRAINT page_key IF NOT EXISTS FOR (p:Page) REQUIRE p.key IS UNIQUE")
    session.run("CREATE INDEX chunk_pid IF NOT EXISTS FOR (c:Chunk) ON (c.pid)")
    pages = [{**p, "pid": d["pid"], "key": f"{d['pid']}#p{p['page']}", "artifact_id": d["artifact_id"]}        # 쪽 key는 pid#p번호
             for d in docs for p in d["pages"]]
    heads = [{k: d[k] for k in ("pid", "status", "version", "canonical_url", "data_source_id",
                                  "doc_key", "doc_kind", "event_date", "hash")} for d in docs]                  # Paper에 둘 문서 정보
    session.run("""UNWIND $rows AS r MATCH (p:Paper {pid: r.pid})
                   SET p.body_status = r.status, p.arxiv_version = r.version, p.canonical_url = r.canonical_url,
                       p.data_source_id = r.data_source_id, p.doc_key = r.doc_key, p.doc_kind = r.doc_kind,
                       p.event_date = date(r.event_date),
                       p.body_updated_at = CASE WHEN p.body_hash = r.hash THEN p.body_updated_at ELSE datetime() END,
                       p.body_hash = r.hash, p.extractor = $extractor""", rows=heads, extractor=EXTRACTOR)
    for i in range(0, len(pages), 1000):                                                                        # 쪽 1000개씩
        session.run("""UNWIND $rows AS r MATCH (p:Paper {pid: r.pid})
                       MERGE (g:Page {key: r.key})
                         SET g.pid = r.pid, g.page = r.page, g.start_offset = r.start, g.end_offset = r.end,
                             g.text = r.text, g.hash = r.hash, g.file_page_no = r.file_page_no,
                             g.source_artifact_id = r.artifact_id, g.ocr_used = false, g.project = $t
                       MERGE (p)-[:HAS_PAGE]->(g)""", rows=pages[i:i + 1000], t=TAG)
    for i in range(0, len(chunks), 2000):                                                                       # 청크 2000개씩
        session.run("""UNWIND $rows AS r
                       MERGE (c:Chunk {chunk_id: r.chunk_id})
                         SET c.embedding = CASE WHEN c.hash = r.hash THEN c.embedding ELSE null END,
                             c.pid = r.pid, c.chunk_no = r.chunk_no, c.page = r.page, c.end_page = r.end_page,
                             c.start_offset = r.start, c.end_offset = r.end, c.section = r.section,
                             c.text = r.text, c.hash = r.hash, c.token_count = r.tokens, c.project = $t,
                             c.policy_key = $policy, c.created_at = coalesce(c.created_at, datetime())
                       WITH c, r MATCH (g:Page {key: r.pid + '#p' + toString(r.page)})
                       MERGE (g)-[:HAS_CHUNK]->(c)""", rows=chunks[i:i + 2000], t=TAG, policy=config.CHUNK_POLICY_KEY)
    session.run("MATCH (c:Chunk {project: $t}) WHERE NOT c.chunk_id IN $ids DETACH DELETE c",                   # 지우기는 새 청크를 다 쓴 뒤
                t=TAG, ids=[c["chunk_id"] for c in chunks])                                                      # (중간에 실패해도 임베딩을 잃지 않음)
    session.run("MATCH (g:Page {project: $t}) WHERE NOT g.key IN $keys DETACH DELETE g",
                t=TAG, keys=[p["key"] for p in pages])


# ==============================================================
# 임베딩이 없는 청크를 임베딩하고 벡터·단어 색인을 생성
# 입력: session / 반환: 없음
# ==============================================================
def add_embeddings(session) -> None:
    todo = session.run("""MATCH (p:Paper)-[:HAS_PAGE]->()-[:HAS_CHUNK]->(c:Chunk {project: $t})
                          WHERE c.embedding IS NULL RETURN c.chunk_id AS id, p.title + '\\n' + c.text AS text""",
                       t=TAG).data()
    logger.info("임베딩 대상 %d개", len(todo))
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        vectors = embed([r["text"][:6000] for r in part])                                                       # 제목을 붙인 본문을 임베딩
        session.run("UNWIND $rows AS r MATCH (c:Chunk {chunk_id: r.id}) SET c.embedding = r.v, c.embedding_model = $m, "
                    "c.search_text_hash = r.h, c.embedding_created_at = coalesce(c.embedding_created_at, datetime()), "
                    "c.embedded_at = datetime()",
                    rows=[{"id": r["id"], "v": v, "h": sha(r["text"][:6000])} for r, v in zip(part, vectors)],
                    m=config.setting("OPENAI_EMBED_MODEL", config.EMBEDDING_MODEL))
        if i // BATCH % 20 == 0:                                                                                # 진행 표시
            logger.info("  %d/%d", i + len(part), len(todo))
    session.run("""CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS FOR (c:Chunk) ON (c.embedding)
                   OPTIONS {indexConfig: {`vector.dimensions`: 1536, `vector.similarity_function`: 'cosine'}}""")
    # 단어 검색 색인 (영어 어간 분석)
    session.run("""CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS FOR (c:Chunk) ON EACH [c.text]
                   OPTIONS {indexConfig: {`fulltext.analyzer`: 'english'}}""")
    session.run("CALL db.awaitIndexes(600)")


# ==============================================================
# 문서·청크 원본과 DB 를 읽기 전용으로 대조
# 입력: session, docs, chunks / 반환: 대조 목록
# ==============================================================
def verify(session, docs: list, chunks: list) -> list:
    expected = {"Page": sum(len(d["pages"]) for d in docs), "Chunk": len(chunks), "해시 일치 Chunk": len(chunks),
                "임베딩 없는 Chunk": 0, "차원 다른 Chunk": 0, "쪽 연결 없는 Chunk": 0}
    queries = {
        "Page": "MATCH (n:Page {project:$t}) RETURN count(n) AS n",
        "Chunk": "MATCH (n:Chunk {project:$t}) RETURN count(n) AS n",
        "해시 일치 Chunk": "UNWIND $rows AS r MATCH (n:Chunk {chunk_id:r.id}) WHERE n.hash = r.hash RETURN count(n) AS n",
        "임베딩 없는 Chunk": "MATCH (n:Chunk {project:$t}) WHERE n.embedding IS NULL RETURN count(n) AS n",
        "차원 다른 Chunk": "MATCH (n:Chunk {project:$t}) WHERE size(n.embedding) <> 1536 RETURN count(n) AS n",
        "쪽 연결 없는 Chunk": "MATCH (n:Chunk {project:$t}) WHERE NOT ()-[:HAS_CHUNK]->(n) RETURN count(n) AS n"}
    rows = [{"id": c["chunk_id"], "hash": c["hash"]} for c in chunks]
    actual = {name: session.execute_read(lambda tx: tx.run(q, t=TAG, rows=rows).single()["n"])
              for name, q in queries.items()}
    return run_modes.compare(expected, actual)


# ==============================================================
# 범위의 논문을 읽어 청크를 만들고 적재
# 입력: 실행 방식, --replace / 반환: 없음
# ==============================================================
def cached_local_encoder():
    """기존 캐시만 읽는다. tiktoken의 다운로드·캐시 복구 경로를 사용하지 않는다."""
    from tiktoken_ext import openai_public

    cache = os.environ.get("TIKTOKEN_CACHE_DIR", os.environ.get(
        "DATA_GYM_CACHE_DIR", str(Path(os.environ.get("TMPDIR") or "/tmp") / "data-gym-cache")))

    def read_ranks(url, expected_hash):
        if not cache:
            raise SystemExit("로컬 토크나이저 캐시가 비활성화되어 있습니다.")
        path = Path(cache) / hashlib.sha1(url.encode()).hexdigest()
        try:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected_hash:
                raise ValueError("checksum")
            return {base64.b64decode(token, validate=True): int(rank)
                    for token, rank in (line.split() for line in raw.splitlines() if line)}
        except (OSError, ValueError):
            raise SystemExit("cl100k_base 로컬 캐시가 없거나 손상되었습니다. 다운로드하지 않고 종료합니다.") from None

    # 고정된 tiktoken 버전의 공식 정규식/특수 토큰 설정을 재사용한다.
    # 워커를 만들기 전에 명령행 단일 스레드에서 잠깐 데이터 판독기만 바꾼다.
    original = openai_public.load_tiktoken_bpe
    try:
        openai_public.load_tiktoken_bpe = read_ranks
        return tiktoken.Encoding(**openai_public.cl100k_base())
    finally:
        openai_public.load_tiktoken_bpe = original


def local_plan(scope):
    """다운로드·.env·DB·파일 쓰기 없이 현재 로컬 PDF의 집계만 출력한다."""
    from collect_papers import SEEDS

    encoder = cached_local_encoder()
    pids = list(dict.fromkeys(SEEDS if scope == "seed" else config.BODY_SCOPE))
    # 파서가 개별 PDF의 세부 오류나 파일 경로를 출력하지 않게 한다.
    pdf_log = logging.getLogger("pypdf")
    pdf_log.handlers = [logging.NullHandler()]
    pdf_log.propagate = False
    docs, chunks, stats = build([{"pid": pid} for pid in pids], encoding=encoder)
    present = {c["chunk_id"] for c in chunks}
    spans = {(d["pid"], p["page"]): (p["start"], p["end"]) for d in docs for p in d["pages"]}
    bad_offsets = sum(not spans[c["pid"], c["page"]][0] <= c["start"] < c["end"]
                      <= spans[c["pid"], c["page"]][1] for c in chunks)
    issues = bad_offsets + len(chunks) - len(present)
    issues += sum(sha(c["text"]) != c["hash"] for c in chunks)
    question_rows = json.loads((ROOT / "data" / "body_eval_v1.json").read_text(encoding="utf-8"))
    gold = [g for q in question_rows for g in q.get("gold", []) if g.startswith("C:")]
    covered = sum(any(alt[2:] in present for alt in g.split("|")) for g in gold)
    print(json.dumps({"scope": scope, "pdf_present": sum(file_of(pid).is_file() for pid in pids),
                      **stats, "errors": len(stats["errors"]), "integrity_issues": issues,
                      "body_tokens_excluding_titles": sum(c["tokens"] for c in chunks),
                      "body_gold_requirements_met": covered, "body_gold_requirements_total": len(gold)},
                     ensure_ascii=False, sort_keys=True))
    return 1 if not pids or stats["fulltext"] != len(pids) or issues or (scope == "seed" and covered != len(gold)) else 0


def main():
    ap = argparse.ArgumentParser()
    modes = run_modes.add_mode_args(ap)                                                                                 # 기본은 dry-run
    ap.add_argument("--replace", action="store_true")                                                           # 없어진 청크 삭제 허용
    ap.add_argument("--allow-delete-embedded", action="store_true")                                             # 임베딩 있는 청크 삭제까지 허용
    modes.add_argument("--local-plan", action="store_true", help="로컬 PDF만 검사하고 집계 출력 (DB·API·쓰기 없음)")
    ap.add_argument("--scope", choices=("enabled", "seed"), help="--local-plan에서만: 설정된 범위 또는 시드 전체")
    args = ap.parse_args()
    if args.local_plan:
        if args.confirm is not None or args.replace or args.allow_delete_embedded:
            ap.error("--local-plan에는 DB 확인·교체 플래그를 사용할 수 없습니다.")
        raise SystemExit(local_plan(args.scope or "enabled"))
    if args.scope:
        ap.error("--scope는 --local-plan과 함께 써야 합니다.")
    mode = run_modes.resolve_mode(args)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config.load_env()                                                                                           # .env 읽기
    if mode == "execute" and not config.BODY_SCOPE:                                                              # 범위를 정하기 전에는 적재하지 않음
        raise SystemExit("BODY_SCOPE가 비어 있습니다. 범위를 정한 뒤 실행하세요.")
    if mode == "execute":
        if config.setting("OPENAI_EMBED_MODEL", config.EMBEDDING_MODEL) != config.EMBEDDING_MODEL:
            raise SystemExit("본문 적재의 임베딩 모델이 현재 검색 앱 기본 모델과 맞지 않습니다.")
        if not (os.environ.get("OPENAI_API_KEY") or "").strip():
            raise SystemExit("OPENAI_API_KEY가 없어 본문 적재를 시작하지 않습니다.")
    started = perf_counter()
    driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
                                  notifications_min_severity="OFF")
    with driver.session(database=os.environ.get("NEO4J_DATABASE") or None) as s:
        if mode == "execute":                                                                                   # 쓰기 전 DB 이름 확인
            run_modes.check_confirm(args.confirm, run_modes.database_name(s))
        papers = s.run("MATCH (p:Paper {project: $t}) RETURN p.pid AS pid, p.abstract AS abstract, p.url AS url, "
                       "p.title AS title, p.venue AS venue",  # 적재 대상 논문
                       t=TAG).data()
        if config.BODY_SCOPE:                                                                                   # 범위 안 논문만
            papers = [x for x in papers if x["pid"] in config.BODY_SCOPE]
        docs, chunks, stats = build(papers)                                                                     # 문서·청크 생성
        chars = sum(len(c["text"]) for c in chunks)
        logger.info("%s", json.dumps({**stats, "errors": len(stats["errors"]), "chars": chars}, ensure_ascii=False))
        plan = replace_plan(s, chunks)                                                                          # 지워질 청크(읽기만)
        if plan["stale"]:
            logger.info("이번 결과에 없는 청크: %s", json.dumps(plan, ensure_ascii=False))
        report = {**stats, "errors": len(stats["errors"]), "chars": chars, "scope": len(config.BODY_SCOPE), "stale": plan}
        if mode == "verify":
            run_modes.finish_verify("load_fulltext", verify(s, docs, chunks))
        if mode == "execute":                                                                                   # 파일 기록, 적재, 임베딩
            check_replace(plan, len(chunks), args.replace, args.allow_delete_embedded)
            OUT.mkdir(parents=True, exist_ok=True)
            with (OUT / "chunks.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks)
            (OUT / "chunk_stats.json").write_text(json.dumps({**stats, "chars": chars}, indent=1), encoding="utf-8")
            with (OUT / "docs.jsonl").open("w", encoding="utf-8") as f:
                f.writelines(json.dumps(d, ensure_ascii=False) + "\n" for d in docs)
            load(s, docs, chunks, args.replace, args.allow_delete_embedded)
            add_embeddings(s)
            run_modes.usage_line("load_fulltext 청크 임베딩", config.EMBEDDING_MODEL, EMBED_USAGE["calls"],
                                 embedding=EMBED_USAGE["tokens"])
            logger.info("완료: %.1fs", perf_counter() - started)
        if mode != "verify":
            run_modes.write_report("load_fulltext", mode, report)
    driver.close()                                                                                              # 접속 종료


if __name__ == "__main__":
    if "--local-plan" in sys.argv[1:]:
        try:
            main()               # 로컬 모드 실패 시에도 run report 파일을 쓰지 않는다.
        except Exception as error:
            sys.exit(f"로컬 본문 점검 실패: {type(error).__name__}")
    else:
        run_modes.guarded("load_fulltext", main)
