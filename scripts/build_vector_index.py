"""Neo4j 안의 인용 문장(CitationContext)과 논문 초록(Paper)에 임베딩을 붙이고 벡터 인덱스를 만든다.

- 임베딩: OpenAI (기본 text-embedding-3-small, OPENAI_EMBED_MODEL로 변경). 표준 라이브러리 HTTP 호출.
- 저장: 노드 속성 embedding + Neo4j 벡터 인덱스 (ctx_embedding, paper_embedding)
- 이미 임베딩이 있는 노드는 건너뛴다 (--force로 전부 다시).
- 호출 수와 토큰 수를 출력한다. 플래그가 없으면 대상 수만 센다(dry-run).

실행: python scripts/build_vector_index.py                                            # dry-run
      python scripts/build_vector_index.py --verify                                   # 빠진 임베딩·차원·색인 확인
      python scripts/build_vector_index.py --execute --confirm-database neo4j [--force] [--max-calls 20]
"""
import argparse
import json
import math
import os
import urllib.request

from neo4j import GraphDatabase

import run_modes
from load_neo4j import TAG, load_env
from lineage import config
from scripts.vector_readiness import SHOW, TARGETS, status
from scripts.vector_readiness import LABELS  # noqa: F401 (compatibility: callers inspect index labels)

MODEL = None
DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}
BATCH = 100


# ==============================================================
# 임베딩 요청 1회.
# 입력: 글 목록 / 반환: (벡터 목록, 토큰 수)
# ==============================================================
def embed(texts):
    req = urllib.request.Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps({"model": MODEL, "input": texts}).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}", "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.load(r)
    indexed = sorted(d["data"], key=lambda x: x["index"])
    indices = [x["index"] for x in indexed]
    if any(type(i) is not int for i in indices) or indices != list(range(len(texts))):
        raise ValueError("임베딩 응답 번호가 요청과 일치하지 않습니다.")
    return [x["embedding"] for x in indexed], d["usage"]["total_tokens"]


def validate_vectors(vectors, count, dim):
    """잘못된 배치는 한 건도 쓰지 않는다."""
    if len(vectors) != count or any(not isinstance(v, list) or len(v) != dim or
                                    any(type(x) not in (int, float) or not math.isfinite(x) for x in v)
                                    for v in vectors):
        raise ValueError("임베딩 응답의 개수·차원·값이 올바르지 않습니다.")


# ==============================================================
# 임베딩할 대상을 읽는다.
# 입력: 세션, 다시 만들지 여부 / 반환: (인용 문장, 논문)
# ==============================================================
def targets(s, force):
    cond = "" if force else "AND n.embedding IS NULL"
    ctx = s.run(f"""MATCH (n:CitationContext {{project:$t}})-[:FROM]->(a:Paper {{project:$t}}), (n)-[:ABOUT]->(b:Paper {{project:$t}})
                    WHERE true {cond}
                    RETURN DISTINCT elementId(n) AS id, 'Citing: ' + a.title + '\\nCited: ' + b.title + '\\n' + n.text AS text""",
                t=TAG).data()
    pap = s.run(f"""MATCH (n:Paper {{project:$t}}) WHERE true {cond}
                    RETURN DISTINCT elementId(n) AS id, n.title + '\\n' + coalesce(n.abstract, n.tldr, '') AS text""",
                t=TAG).data()
    return ctx, pap


# ==============================================================
# 임베딩이 없거나 차원이 다른 노드와 벡터 색인을 읽기 전용으로 확인
# 입력: session, 차원 / 반환: 대조 목록
# ==============================================================
def coverage(s, label, dim):
    return s.run(TARGETS[label] + """ WITH DISTINCT n
                 RETURN count(n) AS total, count(n.embedding) AS embedded,
                        count(CASE WHEN size(n.embedding) <> $d THEN 1 END) AS wrong""",
                 t=TAG, d=dim).single()


def verify(s, dim: int) -> list:
    actual = {}
    for label in TARGETS:
        row = coverage(s, label, dim)
        actual[f"{label} 범위 및 임베딩"] = bool(row["total"] and row["total"] == row["embedded"] and not row["wrong"])
    rows = s.run(SHOW).data()
    for name in ("ctx_embedding", "paper_embedding"):
        actual[f"색인 {name}"] = status(rows, name, dim) == "정상"
    return run_modes.compare(dict.fromkeys(actual, True), actual)


# ==============================================================
# 벡터 색인을 만든다. 임베딩이 없는 것만 처리한다.
# 입력: 명령행 옵션 / 반환: 없음 (Neo4j 에 임베딩 저장)
# ==============================================================
def main():
    global MODEL
    ap = argparse.ArgumentParser()
    run_modes.add_mode_args(ap)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-calls", type=int, default=20)
    args = ap.parse_args()
    mode = run_modes.resolve_mode(args)
    load_env()
    MODEL = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    dim = DIMS.get(MODEL)
    if dim != config.EMBEDDING_DIMENSION:
        raise SystemExit("임베딩 모델의 차원이 현재 검색 앱과 맞지 않습니다.")
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    db = os.environ.get("NEO4J_DATABASE") or None
    try:
        with drv.session(database=db) as s:
            if mode == "verify":
                run_modes.finish_verify("build_vector_index", verify(s, dim))
                return
            ctx, pap = targets(s, args.force)
            n_calls = sum((len(x) + BATCH - 1) // BATCH for x in (ctx, pap))
            print(f"모델 {MODEL} | 대상: 인용문장 {len(ctx)}, 논문 {len(pap)} | 예상 호출 {n_calls}")
            plan = {"model": MODEL, "contexts": len(ctx), "papers": len(pap), "calls_planned": n_calls}
            if mode == "dry_run":
                run_modes.write_report("build_vector_index", mode, plan)
                return
            run_modes.check_confirm(args.confirm, run_modes.database_name(s))
            if any(not coverage(s, label, dim)["total"] for label in TARGETS):
                raise SystemExit("프로젝트 내 임베딩 대상이 비어 있어 중단합니다.")
            schema = s.run(SHOW).data()
            for name in ("ctx_embedding", "paper_embedding"):
                if status(schema, name, dim, require_online=False) not in ("없음", "정상"):
                    raise SystemExit(f"기존 벡터 색인 {name}의 스키마 또는 상태가 달라 중단합니다.")
            if n_calls > args.max_calls:
                raise SystemExit(f"호출 {n_calls}회가 상한 {args.max_calls}회를 넘어 중단")
            if n_calls and not (os.environ.get("OPENAI_API_KEY") or "").strip():
                raise SystemExit("OPENAI_API_KEY가 없어 임베딩 쓰기를 시작하지 않습니다.")
            if any(not isinstance(r["text"], str) or not r["text"].strip() for r in ctx + pap):
                raise SystemExit("임베딩할 대상 중 제목 또는 본문을 읽을 수 없는 항목이 있습니다.")
            calls = tokens = 0
            for rows in (ctx, pap):
                for i in range(0, len(rows), BATCH):
                    chunk = rows[i:i + BATCH]
                    vecs, tok = embed([r["text"][:8000] for r in chunk])
                    calls += 1
                    tokens += tok
                    validate_vectors(vecs, len(chunk), dim)
                    s.run("""UNWIND $rows AS r MATCH (n) WHERE elementId(n)=r.id AND n.project=$project
                             SET n.embedding = r.v""",
                          project=TAG, rows=[{"id": r["id"], "v": v} for r, v in zip(chunk, vecs)]).consume()
            for name, label in (("ctx_embedding", "CitationContext"), ("paper_embedding", "Paper")):
                s.run(f"""CREATE VECTOR INDEX {name} IF NOT EXISTS FOR (n:{label}) ON (n.embedding)
                          OPTIONS {{indexConfig: {{`vector.dimensions`: {dim}, `vector.similarity_function`: 'cosine'}}}}""")
            s.run("CALL db.awaitIndexes(300)").consume()
            if not all(row["ok"] for row in verify(s, dim)):
                raise SystemExit("적재 후 범위 또는 벡터 색인 검증을 통과하지 못했습니다.")
            run_modes.write_report("build_vector_index", mode, plan | {"calls": calls, "tokens": tokens})
            print(f"완료: 호출 {calls}회, 토큰 {tokens} (text-embedding-3-small 기준 약 ${tokens * 0.02 / 1e6:.4f})")
            run_modes.usage_line("build_vector_index", MODEL, calls, embedding=tokens)
    finally:
        drv.close()


if __name__ == "__main__":
    run_modes.guarded("build_vector_index", main)
