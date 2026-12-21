"""시연·평가 전에 돌리는 점검. 읽기만 하고 OpenAI 는 부르지 않는다(키가 있는지만 본다). 비밀값은 출력하지 않는다.

  uv run --locked python -B scripts/preflight.py --offline  # 공개 합성 데모만 확인
  uv run python scripts/preflight.py            # 전부
  uv run python scripts/preflight.py --no-db    # DB 접속 없이 (.env·저장 답·문서만)

항목:
  환경    NEO4J_URI·USER·PASSWORD, OPENAI_API_KEY 가 있는지(있다/없다만 출력), OPENAI_TEMPERATURE=0 권장
  저장 답  data/demo_fallback.json 6건과 시연 질문이 일치하는지
  DB      Paper·CITES·CitationContext 수가 기대값(expanded)과 같은지, 벡터 인덱스 ONLINE, 인용 문장·논문 임베딩, 시연 논문 존재
  본문    Chunk 수(0이면 본문 근거를 쓰는 질문은 못 한다. 33편 적재 전에는 6편 279청크가 정상)
종료 코드: 필수 항목에 NG 가 있으면 1. 경고(WARN)는 종료 코드에 영향이 없다.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.vector_readiness import SHOW, TARGETS, status

EXPECTED = {"Paper": 744, "CITES": 18506, "CitationContext": 23168}            # expanded 세트 (docs/consistency_check_20261219.md)
INDEXES = ("ctx_embedding", "paper_embedding", "chunk_embedding")
DEMO_PIDS = {"2310.11511": "Self-RAG (계보 탐색 탭 시연)", "2005.11401": "RAG (시연 1번)", "2005.14165": "GPT-3"}
OK, WARN, NG = "OK", "WARN", "NG"


def check_env(env=None) -> list:
    env = os.environ if env is None else env
    rows = []
    for name in ("NEO4J_URI", "NEO4J_PASSWORD"):
        rows.append((name, OK if env.get(name) else NG, "있다" if env.get(name) else "없다"))
    rows.append(("NEO4J_DATABASE", OK if env.get("NEO4J_DATABASE") else WARN,
                 "있다" if env.get("NEO4J_DATABASE") else "없다(기본 DB 를 쓴다. 적재 --confirm-database 에는 DB 이름이 필요)"))
    user = env.get("NEO4J_USER") or env.get("NEO4J_USERNAME")
    rows.append(("NEO4J_USER(또는 NEO4J_USERNAME)", OK if user else NG, "있다" if user else "없다"))
    key = bool((env.get("OPENAI_API_KEY") or "").strip())
    rows.append(("OPENAI_API_KEY", OK if key else WARN, "있다" if key else "없다: 질문 실행·평가는 못 한다(시연 전 필요)"))
    temp = env.get("OPENAI_TEMPERATURE")
    rows.append(("OPENAI_TEMPERATURE", OK if temp == "0" else WARN, f"{'0' if temp == '0' else '0 이 아님(권장: 0)'}"))
    return rows


def check_fallback(items: list, demo_questions=None) -> list:
    rows = [("저장 답 개수", OK if len(items) == 6 else NG, f"{len(items)}건 (기대 6)")]
    if demo_questions is not None:
        have = {i["question"] for i in items}
        missing = [q for q in demo_questions if q not in have]
        rows.append(("시연 질문의 저장 답", OK if not missing else NG, "모두 있음" if not missing else f"없음 {len(missing)}건"))
    rows.append(("저장 답 본문", OK if all(i.get("answer") or i["status"] != "answered" for i in items) else NG,
                 "답변 있는 질문에 본문이 있다"))
    return rows


def check_public_offline(root: Path = ROOT) -> list:
    """Check the public fixture through the actual demo resolver; no provider."""
    from demo import find_paths

    path = root / "fixtures" / "synthetic_graph.json"
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError("symbolic fixture links are not allowed")
        payload = json.loads(path.read_text(encoding="utf-8"))
        papers, edges = payload["papers"], payload["edges"]
        if not isinstance(papers,dict) or not isinstance(edges,list):
            raise ValueError("invalid synthetic schema")
        if len(papers)<3 or not all(k in papers for k in ("seed","bridge","root")):
            raise ValueError("required synthetic nodes missing")
        found = find_paths("seed","root",payload)
        reverse = find_paths("root","seed",payload)
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as e:
        return [("Synthetic fixture", NG, f"Invalid or missing fixture: {type(e).__name__}.")]
    expected = any(row["paper_ids"]==["seed","bridge","root"] for row in found)
    return [("Synthetic fixture",OK,f"{len(papers)} papers, {len(edges)} edges."),
            ("Source-linked direction",OK if expected and not reverse else NG,
             "Forward two steps checked; reverse must not qualify.")]


def check_offline(root: Path = ROOT) -> list:
    """시연 정의와 공개 저장 자료만 읽는다."""
    try:
        from make_demo_fallback import DEMO
    except ModuleNotFoundError as e:
        if e.name != "make_demo_fallback":
            raise
        return [("Legacy evaluation package", NG,
                 "Historical demos and evaluator inputs are not distributed in this public edition.")]

    def nonblank(value):
        return isinstance(value, str) and bool(value.strip())

    rows = []
    for filename, label in (("demo_fallback.json", "저장 시연 파일"), ("hybrid_eval_v1.json", "예시 질문 파일")):
        path = root / "data" / filename
        try:
            if path.is_symlink() or path.parent.is_symlink():
                raise ValueError("심볼릭 링크는 읽지 않습니다.")
            items = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            rows.append((label, NG, f"{filename}: 읽기 실패 ({type(error).__name__})"))
            continue
        if not isinstance(items, list) or not items or not all(
            isinstance(i, dict) and nonblank(i.get("id")) and nonblank(i.get("question")) for i in items
        ):
            rows.append((label, NG, f"{filename}: 문항 형식 오류"))
            continue
        if filename == "demo_fallback.json":
            expected = [(qid, question, order, role) for order, question, qid, role in DEMO]
            actual = [(i["id"], i["question"], i.get("demo"), i.get("role")) for i in items]
            valid = actual == expected and all(
                nonblank(i.get("status")) and isinstance(i.get("answer"), str)
                and (i["status"] != "answered" or nonblank(i["answer"]))
                and isinstance(i.get("paths", []), list)
                and all(isinstance(path, str) for path in i.get("paths", []))
                for i in items
            )
        else:
            valid = len({i["id"] for i in items}) == len(items)
        rows.append((label, OK if valid else NG, f"{len(items)}건" if valid else f"{filename}: 정의 또는 저장 형식 불일치"))
    return rows


def check_db(session) -> list:
    rows = []
    for label, expected in EXPECTED.items():
        query = {"Paper": "MATCH (n:Paper) RETURN count(n) AS n", "CITES": "MATCH ()-[r:CITES]->() RETURN count(r) AS n",
                 "CitationContext": "MATCH (n:CitationContext) RETURN count(n) AS n"}[label]
        n = session.execute_read(lambda tx, q=query: tx.run(q).single()["n"])
        rows.append((f"DB {label}", OK if n == expected else WARN, f"{n:,} (기대 {expected:,})"))
    from lineage.config import EMBEDDING_DIMENSION
    indexes = session.execute_read(lambda tx: tx.run(SHOW).data())
    states = {name: status(indexes, name, EMBEDDING_DIMENSION) for name in INDEXES}
    for name in INDEXES:
        state = states.get(name)
        rows.append((f"벡터 인덱스 {name}", OK if state == "정상" else (NG if name != "chunk_embedding" else WARN), state or "없음"))
    for label, name in (("CitationContext", "인용 문장"), ("Paper", "논문")):
        n = session.execute_read(lambda tx, l=label: tx.run(f"MATCH (n:{l}) WHERE n.embedding IS NOT NULL RETURN count(n) AS n").single()["n"])
        rows.append((f"{name} 임베딩", OK if n else NG, f"{n:,}개" + ("" if n else " (없으면 벡터·결합 경로 질문이 모두 실패: build_vector_index.py, OpenAI 키 필요)")))
    for pid, why in DEMO_PIDS.items():
        n = session.execute_read(lambda tx, p=pid: tx.run("MATCH (n:Paper {pid:$p}) RETURN count(n) AS n", p=p).single()["n"])
        rows.append((f"시연 논문 {pid}", OK if n == 1 else NG, why))
    chunks = session.execute_read(lambda tx: tx.run("MATCH (c:Chunk) RETURN count(c) AS n").single()["n"])
    rows.append(("본문 Chunk", OK if chunks else WARN, f"{chunks:,}개" + ("" if chunks else " (본문 근거 질문은 못 한다)")))
    return rows


def check_required_embeddings(session) -> list:
    """최종 평가용: 적재 대상의 임베딩 누락과 검색 앱 차원 불일치를 확인한다."""
    from lineage import config

    # build_vector_index.targets와 같은 대상. 관계가 여러 개여도 노드는 한 번만 센다.
    targets = (
        ("인용 문장", TARGETS["CitationContext"]),
        ("논문", TARGETS["Paper"]),
    )
    rows = []
    for name, match in targets:
        query = (match + " WITH DISTINCT n RETURN count(n) AS total, "
                 "count(n.embedding) AS embedded, "
                 "count(CASE WHEN size(n.embedding) <> $d THEN 1 END) AS wrong")
        counts = session.execute_read(lambda tx: tx.run(
            query, t=config.PROJECT_TAG, d=config.EMBEDDING_DIMENSION).single())
        total, embedded, wrong = counts["total"], counts["embedded"], counts["wrong"]
        rows.append((f"최종 평가 {name} 임베딩", OK if total and embedded == total and not wrong else NG,
                     f"{embedded:,}/{total:,}개 · 누락 {total - embedded:,}개 · 차원 불일치 {wrong:,}개"))
    return rows


def check_required_body(session) -> list:
    """최종 평가용: 시드 33편 및 청크 임베딩을 모두 확인한다(읽기 전용)."""
    from collect_papers import SEEDS
    from lineage.config import EMBEDDING_DIMENSION
    indexes = session.execute_read(lambda tx: tx.run(SHOW).data())
    states = {name: status(indexes, name, EMBEDDING_DIMENSION) for name in INDEXES}
    from lineage.config import PROJECT_TAG
    counts = session.execute_read(lambda tx: tx.run(
        "MATCH (c:Chunk {project:$t}) RETURN c.pid AS pid, count(c) AS total, count(c.embedding) AS embedded, "
        "count(CASE WHEN size(c.embedding) <> $d THEN 1 END) AS wrong",
        t=PROJECT_TAG, d=EMBEDDING_DIMENSION).data())
    by_pid = {r["pid"]: r for r in counts}
    missing = [pid for pid in SEEDS if not by_pid.get(pid, {}).get("total")]
    unembedded = sum(r["total"] - r["embedded"] for r in counts)
    return [("최종 평가 본문 벡터 인덱스", OK if states.get("chunk_embedding") == "정상" else NG,
             states.get("chunk_embedding") or "없음"),
            ("시드 논문 본문", NG if missing else OK, f"{len(SEEDS) - len(missing)}/{len(SEEDS)}편"),
            ("미임베딩 본문 청크", NG if unembedded else OK, f"{unembedded}개"),
            ("본문 청크 차원 불일치", NG if any(r["wrong"] for r in counts) else OK,
             f"{sum(r['wrong'] for r in counts)}개")]


def render(rows: list) -> str:
    width = max(len(r[0]) for r in rows)
    return "\n".join(f"[{status:4}] {name.ljust(width)}  {detail}" for name, status, detail in rows)


def exit_code(rows: list) -> int:
    return 1 if any(r[1] == NG for r in rows) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Check the public synthetic demo without .env, DB, or provider.")
    mode.add_argument("--no-db", action="store_true", help="DB 에 접속하지 않는다")
    ap.add_argument("--require-body", action="store_true", help="최종 평가: 논문·인용 벡터 전체 및 시드 33편 본문 필수")
    args = ap.parse_args(argv)
    if args.require_body and (args.no_db or args.offline):
        ap.error("--require-body 는 DB 접속이 필요합니다.")
    if args.offline:
        rows = check_public_offline()
        print(render(rows))
        print("Public synthetic check only; no DB, provider, or live validation.")
        return exit_code(rows)
    legacy = check_offline()
    if exit_code(legacy):
        print(render(legacy))
        print("Live readiness not verified; credentials and services were not accessed.")
        return 1
    from lineage import config
    config.load_env()
    rows = check_env() + legacy
    if not args.no_db:
        try:
            from lineage import graph
            driver, session = graph.connect()
            try:
                rows += check_db(session)
                if args.require_body:
                    rows += check_required_embeddings(session)
                    rows += check_required_body(session)
            finally:
                session.close()
                driver.close()
        except Exception as error:                                           # 접속 정보가 섞일 수 있어 종류만 보인다
            rows.append(("DB 접속", NG, f"{type(error).__name__} (인증서 오류면 load_env() 가 불렸는지, 접속 정보가 맞는지 확인)"))
    print(render(rows))
    print("OpenAI 는 부르지 않았습니다. 키가 실제로 되는지는 앱에서 질문 1건(또는 시연 사전 실행)으로 확인하세요.")
    return exit_code(rows)


if __name__ == "__main__":
    sys.exit(main())
