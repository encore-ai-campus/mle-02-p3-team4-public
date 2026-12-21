"""비교 기준선: 그래프 확장·이름 연결 없이 벡터 검색만 쓰는 RAG와 현재 하이브리드를 비교한다.

문항: hybrid_eval_v1 20 (1-hop 10, 2-hop 10) + out_of_scope_v0 4. 추론·검증 흐름과 채점은 같다.
- 벡터 전용: 같은 인용 문맥·논문·본문 벡터 인덱스에 접근. 그래프 확장, 이름 연결, 재순위화, 계획, 고유명 보류는 끔
- 검색 지표: 전체 후보에서 정답 근거를 모두 찾은 문항 수(found), 실제 추론기에 보이는 근거 안에서 모두 찾은 문항 수(within_limit)
- 유형(H1·H2)별 Hit Rate·MRR·Recall@K 를 두 방식 모두 낸다 (scripts/retrieval_metrics.py)
- 하이브리드 답변 점수는 scripts/eval_multi.py 결과(--hybrid)에서 같은 24문항만 뽑는다

실행: OPENAI_TEMPERATURE=0 python scripts/vector_only_baseline.py --hybrid data/eval_r2_main.json --runs 2
결과: data/eval_vector_only.json (점수와 답), data_private/eval/vector_only_contexts.json (커밋 안 함)
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lineage import answer, config, graph, planner, search as hs  # noqa: E402
from lineage.llm import EMBED_USAGE, USAGE, embed  # noqa: E402
from lineage.comparison_receipt import mark
import retrieval_metrics  # noqa: E402
from eval_multi import answer_one  # noqa: E402
from eval_diagnostics import summarize_run  # noqa: E402
from eval_manifest import build_manifest, require_comparable  # noqa: E402
from run_modes import usage_line, Progress, free_path, publish_json, evaluation_lock  # noqa: E402

K_CTX = 40
K_BODY = config.BODY_SLOTS


# ==============================================================
# 벡터 검색만 한다.
# 입력: 세션, 질문, 강제 경로(무시), 개수 / 반환: search.search 와 같은 dict
# ==============================================================
def vector_search(session, question, forced_route=None, k=K_CTX):
    v = embed([question])[0]
    ctx = graph.fetch(session, "baseline_context", graph.VECTOR_CTX, k=k, v=v)
    papers = graph.fetch(session, "baseline_papers", graph.VECTOR_PAPER, k=config.VECTOR_PAPER_K, v=v)
    mark("step", "vector_lookup")
    mark("ranking", "vector")
    evidence = []
    for c in ctx:
        evidence.append({"id": f"E:{c['citing_id']}>{c['cited_id']}", "kind": "citation_sentence", "source": "vector",
                         "score": round(c["score"], 3), "citing": c["citing"], "cited": c["cited"],
                         "labels": c["labels"], "text": c["text"],
                         "sentences": [{"cid": c["cid"], "text": c["text"]}]})
    for p in papers:
        evidence.append({"id": f"P:{p['id']}", "kind": "paper", "source": "vector", "score": round(p["score"], 3),
                         "title": p["title"], "year": p["year"], "summary": p.get("summary")})
    if hs.body_ready(session):
        mark("body_query", "original")
        # 범위 필터·BM25·그래프 확장 없이 같은 전체 본문 청크 벡터 인덱스를 검색한다.
        for r in graph.fetch(session, "baseline_chunks", graph.VECTOR_CHUNK, k=K_BODY, v=v):
            evidence.append({"id": f"C:{r['chunk_id']}", "kind": "body", "source": "vector", "via": "all",
                             "score": round(r["score"], 3), "pid": r["pid"], "title": r["title"],
                             "page": r["page"], "end_page": r["end_page"], "section": r["section"],
                             "url": r["url"], "text": r["text"]})
        mark("step", "body_global")
    else:
        mark("body_query", "not_used")
    return {"question": question, "linked": [], "authors": [], "unknown": [], "route": "hybrid", "route_reason": "벡터 전용 기준선",
            "ranking": "vector", "evidence": evidence}


# ==============================================================
# 문항 파일을 읽는다.
# 입력: 문항 셋 이름 / 반환: 문항 목록
# ==============================================================
def load(name):
    return json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8"))


# ==============================================================
# 유형별 검색 지표 평균 (API 없음)
# 입력: 문항별 지표 행 / 반환: {"H1": {hit_rate, mrr, recall@K}, "H2": {...}}
# ==============================================================
def type_metrics(rows: list) -> dict:
    return retrieval_metrics.summarize([{**r, "method": r["id"].split("-")[0]} for r in rows])


# ==============================================================
# 두 검색의 정답 근거 확보를 같은 방식으로 잰다. 답변 생성 없음.
# 입력: 세션, 하이브리드 검색 함수, 진행 저장 / 반환: {방식: {found, within_limit, metrics, rows}}
# ==============================================================
def retrieval_eval(session, hybrid_search, progress):
    out = {}
    for mode in ("vector", "hybrid"):
        rows = []
        for q in [q for q in load("hybrid_eval_v1") if not retrieval_metrics.path_excluded(q)]:
            def measure(q=q):
                if mode == "vector":
                    res = vector_search(session, q["question"])
                    evidence = res["evidence"]
                else:
                    res = hybrid_search(session, q["question"])
                    evidence = res["evidence"]
                    if (res["linked"] or res["authors"]) and not res.get("unknown") and config.setting("LINEAGE_PLANNER", config.PLANNER) == "on":
                        evidence, _ = planner.expand(session, q["question"], evidence, res["linked"], res["authors"])
                ranked = list(dict.fromkeys(e["id"] for e in evidence))
                _, shown = answer.evidence_table(evidence)
                ranks = [next((n for n, i in enumerate(ranked, 1) if retrieval_metrics.matches(i, g)), None) for g in q["gold"]]
                return {"id": q["id"], "found": all(r is not None for r in ranks), "ranks": ranks,
                        **retrieval_metrics.evaluate(ranked, q["gold"]),
                        "within_limit": all(any(retrieval_metrics.matches(i, g) for i in shown.values()) for g in q["gold"])}
            rows.append(progress.get(f"{mode}:{q['id']}", measure))
        out[mode] = {key: {g: sum(r[key] for r in rows if r["id"].startswith(g)) for g in ("H1", "H2")}
                     for key in ("found", "within_limit")}
        out[mode]["metrics"] = type_metrics(rows)
        out[mode]["rows"] = rows
        print(mode, {k: v for k, v in out[mode].items() if k != "rows"}, flush=True)
    return out


# ==============================================================
# 유형별 맞은 수.
# 입력: 채점 행 / 반환: {H1, H2, OOS, total}
# ==============================================================
def score(rows):
    result = {g: sum(r["ok"] for r in rows if r["id"].startswith(g)) for g in ("H1", "H2", "OOS")}
    result["total"] = sum(result.values())
    return result


# ==============================================================
# 벡터 검색만 쓰는 흐름으로 답하고 채점한다.
# 입력: 세션, 반복 수, 진행 저장 / 반환: 실행별 {score, rows}
# ==============================================================
def graph_eval(session, runs, progress):
    qs = load("hybrid_eval_v1") + load("out_of_scope_v0")
    out, contexts = [], []
    original = hs.search
    hs.search = vector_search  # 이 CLI 프로세스에서만, 반드시 복구
    try:
        for k in range(runs):
            rows = []
            for q in qs:
                saved = progress.get(f"run{k + 1}:{q['id']}", lambda q=q: answer_one(session, q))
                rows.append(saved["row"])
                contexts.append({"run": k + 1, "id": q["id"], "contexts": saved["context"]["contexts"]})
                print(f"[run{k + 1}] [{'OK' if saved['row']['ok'] else 'NG'}] {q['id']} {saved['row']['status']}", flush=True)
            out.append({"score": score(rows), "metrics": summarize_run(qs, rows), "rows": rows})
            print(f"[run{k + 1}] {out[-1]['score']}", flush=True)
    finally:
        hs.search = original
    private = ROOT / "data_private" / "eval"
    private.mkdir(parents=True, exist_ok=True)
    free_path(private / "vector_only_contexts.json").write_text(json.dumps(contexts, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ==============================================================
# 벡터 전용 기준선을 실행한다.
# 입력: 명령행 옵션 / 반환: 결과 파일
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default=str(ROOT / "data" / "eval_r2_main.json"))
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default=str(ROOT / "data" / "eval_vector_only.json"), help="결과 파일(있으면 번호를 붙여 새로 만든다)")
    args = ap.parse_args()
    with evaluation_lock(ROOT / "data_private" / "eval", "vector-only"):
        return run_baseline(args)


def run_baseline(args):
    config.load_env()
    os.environ["LINEAGE_RANKING"] = "rrf_rerank"
    qs = load("hybrid_eval_v1") + load("out_of_scope_v0")
    manifest = build_manifest(ROOT, qs, args.runs)
    hybrid_data = json.loads(Path(args.hybrid).read_text(encoding="utf-8"))
    require_comparable(hybrid_data.get("manifest"), manifest)
    ids = {q["id"] for q in qs}
    hybrid_rows = [[r for r in run["rows"] if r["id"] in ids] for run in hybrid_data["runs"]]
    if len(hybrid_rows) != args.runs:
        raise ValueError("하이브리드의 실제 평가 반복수가 다릅니다.")
    hybrid = [score(rows) for rows in hybrid_rows]
    hybrid_metrics = [summarize_run(qs, rows) for rows in hybrid_rows]
    progress = Progress(ROOT / "data_private" / "eval" / "vector_only.progress.jsonl",
                        {"manifest": manifest, "baseline": "context_paper_body_vector_v2"})
    drv, sess = graph.connect()
    try:
        with sess:
            retrieval = retrieval_eval(sess, hs.search, progress)
            vector = graph_eval(sess, args.runs, progress)
    finally:
        drv.close()
    summary = {"retrieval": {m: {k: v for k, v in d.items() if k != "rows"} for m, d in retrieval.items()},
               "answers": {"vector": [r["score"] for r in vector], "hybrid": hybrid},
               "metrics": {"vector": [r["metrics"] for r in vector], "hybrid": hybrid_metrics}}
    publish_json(free_path(Path(args.out)), {"summary": summary, "manifest": manifest,
                                            "baseline": "context_paper_body_vector_v2", "usage": USAGE,
                                            "retrieval": retrieval, "vector_runs": vector})
    progress.finish()
    print(json.dumps(summary, ensure_ascii=False))
    usage_line("vector_only_baseline (이번 실행분)", config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL), USAGE["calls"],
               USAGE["prompt_tokens"], USAGE["completion_tokens"])
    usage_line("vector_only_baseline 질문 임베딩", config.EMBEDDING_MODEL, EMBED_USAGE["calls"], embedding=EMBED_USAGE["tokens"])


if __name__ == "__main__":
    main()
