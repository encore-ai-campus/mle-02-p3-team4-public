"""44문항 평가: 1-hop 10 + 2-hop 30 + 범위 밖 4. 순위 방식(--ranking)을 바꿔 여러 번(--runs) 돌린다.

채점 기준은 구조 변경 전과 같다(답 상태가 answered이고 정답 표기가 모두 있음 / 범위 밖은 보류).
실행: OPENAI_TEMPERATURE=0 python scripts/eval_multi.py --ranking structural --runs 2
      python scripts/eval_multi.py --retrieval-only                   # 검색 지표 MRR·Recall@K (답변 생성 없음)
      python scripts/eval_multi.py --set insufficient                 # 근거 부족 문항
      python scripts/eval_multi.py --set body --stage 1               # 본문 문항 (1단계 6편 적재 뒤. 2단계는 --stage 없이)
      python scripts/eval_multi.py --set heldout                      # 확인용 20문항 (--set extra: 추가 10문항)
결과: data/eval_<이름>.json (점수와 답), data_private/eval/<이름>_contexts.json (인용 근거 글 포함, 커밋 안 함)
"""
import argparse
import json
import os
import statistics
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lineage import answer, config, graph, search  # noqa: E402
from lineage.app import run_question  # noqa: E402
from lineage.evidence import describe  # noqa: E402
from lineage.llm import EMBED_USAGE, USAGE  # noqa: E402
import retrieval_metrics  # noqa: E402
from eval_diagnostics import summarize_run  # noqa: E402
from eval_manifest import build_manifest  # noqa: E402
from grading import answer_ok  # noqa: E402
from run_modes import usage_line, Progress, free_path, publish_json, evaluation_lock  # noqa: E402

FILES = {"main": ("hybrid_eval_v1.json", "hybrid_eval_v2_2hop_extra.json", "out_of_scope_v0.json"),
         "insufficient": ("insufficient_v1.json",),
         "heldout": ("heldout_v1.json",),        # 확인용. 튜닝에 쓰지 않는다
         "extra": ("eval_extra_v1.json",),        # main 44 + insufficient 6에 더하는 유형 보강 문항
         "extra2": ("eval_extra2_v1.json",),     # 한계·약점 5 + 저자·논문 조회 6 + 범위 밖 4 (12-19 추가, 튜닝에 쓰지 않는다)
         "hop3": ("eval_3hop_v1.json",),         # 3홉 5문항 (12-19 추가, 튜닝에 쓰지 않는다)
         "check2": ("check_v2.json",),           # 거절 규칙 수정 뒤 만든 확인용. 튜닝에 쓰지 않는다
        "body": ("body_eval_v1.json",)}          # 본문 청크가 있어야 답할 수 있는 문항
GROUPS = ("H1", "H2", "H3", "H4", "H5", "OOS", "NE", "B")


# ==============================================================
# stage: 본문 문항의 단계 (1 = 핵심 6편만으로 답할 수 있는 문항).
# 입력: 문항 셋 이름, 단계 / 반환: 문항 목록
# ==============================================================
def questions(name: str, stage: int | None = None) -> list:
    found = [q for f in FILES[name] for q in json.loads((ROOT / "data" / f).read_text(encoding="utf-8"))]
    return [q for q in found if stage is None or q.get("stage") == stage]


# ==============================================================
# 기대 상태와 필수 표현으로 채점한다.
# 입력: 문항, 마지막 State / 반환: bool
# ==============================================================
def grade(q: dict, state: dict) -> bool:
    if q["expected_status"] == "WITHHELD":
        accepted = ("out_of_scope", "held")
        if q["id"].startswith("OOS"):                              # 범위 밖은 입력 검사에서 막혀도 맞다
            accepted += ("blocked_input",)
        return state.get("status") in accepted
    text = (state.get("draft") or {}).get("answer", "")
    return state.get("status") == "answered" and answer_ok(q, text)


# ==============================================================
# 답의 주장이 정답 근거를 모두 인용했는가. 채점(ok)과 따로 적는다.
# 입력: 문항, 마지막 State / 반환: bool, 정답 근거가 없는 문항은 None
# ==============================================================
def gold_cited(q: dict, state: dict) -> bool | None:
    if not q.get("gold") or retrieval_metrics.path_excluded(q):                   # 경로 지표에서 뺀 문항은 계산하지 않는다
        return None
    cited = [i for c in (state.get("draft") or {}).get("claims") or [] for i in c.get("evidence_ids", [])]
    return state.get("status") == "answered" and all(
        any(retrieval_metrics.matches(i, g) for i in cited) for g in q["gold"])


# ==============================================================
# 정답 근거가 있는 문항(H1·H2)의 검색 지표. 답변은 만들지 않는다.
# 결과: logs/paper_lineage/eval/<시각>_retrieval/{retrieval.jsonl, retrieval_summary.jsonl} (덮어쓰지 않음)
# within_limit 은 정답 근거가 모두 추론기 근거 목록(상한 45) 안에 있는가.
# 입력: 세션, 순위 방식 목록, 문항 셋, 단계 / 반환: 결과 파일
# ==============================================================
def retrieval_only(session, rankings: list, name: str = "main", stage: int | None = None) -> None:
    run_dir = config.ROOT / "logs" / "paper_lineage" / "eval" / f"{datetime.now():%Y%m%d_%H%M%S}_retrieval"
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for q in [q for q in questions(name, stage) if q.get("gold") and not retrieval_metrics.path_excluded(q)]:
        for mode in rankings:
            started = perf_counter()
            res = search.search(session, q["question"], ranking=mode)
            ranked = list(dict.fromkeys(e["id"] for e in res["evidence"]))
            _, num2id = answer.evidence_table(res["evidence"])
            shown = set(num2id.values())
            row = {"question_id": q["id"], "group": q["id"].split("-")[0], "method": mode, "used": res["ranking"],
                   "ranked": ranked[:config.EVIDENCE_LIMIT], "seconds": round(perf_counter() - started, 2),
                   "within_limit": float(all(any(retrieval_metrics.matches(i, g) for i in shown) for g in q["gold"])),
                   **retrieval_metrics.evaluate(ranked, q["gold"])}
            append_jsonl(run_dir / "retrieval.jsonl", row)
            rows.append(row)
    for group in sorted({r["group"] for r in rows}):
        summary = retrieval_metrics.summarize([r for r in rows if r["group"] == group])
        for method, values in summary.items():
            n = sum(r["group"] == group and r["method"] == method for r in rows)
            append_jsonl(run_dir / "retrieval_summary.jsonl", {"group": group, "method": method, "n": n, **values})
            print(f"{group} {method} (n={n}): " + ", ".join(f"{k}={v:.3f}" for k, v in values.items()), flush=True)
    print(f"저장: {run_dir}")


# ==============================================================
# JSON 한 줄을 덧붙인다.
# 입력: 파일, 행 / 반환: 없음
# ==============================================================
def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


# ==============================================================
# 문항 하나를 실행한 결과. row 는 공개 파일, context 는 비공개 파일에 쓴다.
# 입력: 세션, 문항 / 반환: {row, context}
# ==============================================================
def answer_one(session, q: dict) -> dict:
    before, before_embed, started = dict(USAGE), dict(EMBED_USAGE), perf_counter()
    state = run_question(session, q["question"])
    seconds = round(perf_counter() - started, 2)
    found = state.get("evidence") or []
    shown_entries = {}
    _, shown = answer.evidence_table(found, entries=shown_entries)
    shown_ids = list(dict.fromkeys(shown.values()))
    gold_retrieved = (all(any(retrieval_metrics.matches(i, g) for i in shown_ids) for g in q["gold"])
                      if q.get("gold") and not retrieval_metrics.path_excluded(q) else None)
    ok = grade(q, state)
    text = (state.get("draft") or {}).get("answer", "")
    row = {"id": q["id"], "question": q["question"], "status": state.get("status"), "ok": ok,
           "route": state.get("route"), "expected_status": q["expected_status"], "answer": text, "request_id": state.get("request_id"),
           "seconds": seconds, "evidence_ids": [e["id"] for e in found],
           "shown_evidence_ids": shown_ids, "gold_retrieved": gold_retrieved,
           "planner_used": bool(state.get("planned")), "withheld_reason": state.get("withheld_reason"),
           "blocked_reason": state.get("blocked_reason"),   # 근거 글은 비공개 파일에만
           "verified": (state.get("check") or {}).get("ok"), "attempts": state.get("attempts"),
           "dropped": (state.get("draft") or {}).get("dropped") or [], "gold_cited": gold_cited(q, state),
           "embedding_calls": EMBED_USAGE["calls"] - before_embed["calls"],
           "embedding_tokens": EMBED_USAGE["tokens"] - before_embed["tokens"],
           **{key: USAGE[key] - before[key] for key in USAGE}}
    context = {**row, "contexts": answer.cited_contexts(state),
               "context_provenance": "final-citations-and-ranked-shown-v1",
               "ranked_shown_contexts": [describe(e) for e in shown_entries.values()],
               "retrieved": [{"id": e["id"], "text": describe(e)} for e in found],
               "problems": (state.get("check") or {}).get("problems"), "trace": state.get("trace")}
    return {"row": row, "context": context}


# ==============================================================
# 문항 셋 전체에 답하고 채점한다.
# 입력: 세션, 명령행 옵션 / 반환: 결과 파일
# ==============================================================
def run_eval(session, args) -> None:
    with evaluation_lock(ROOT / "data_private" / "eval", "multi-" + args.name):
        return _run_eval(session, args)


def _run_eval(session, args) -> None:
    qs = questions(args.set, args.stage)
    runs, contexts = [], []
    manifest = build_manifest(ROOT, qs, args.runs)
    progress = Progress(ROOT / "data_private" / "eval" / f"{args.name}.progress.jsonl",
                        {"manifest": manifest, "context_export": 2, "set": args.set, "stage": args.stage, "ranking": os.environ["LINEAGE_RANKING"],
                         "temperature": os.environ.get("OPENAI_TEMPERATURE") or "default",
                         "model": config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL)})
    for k in range(args.runs):
        rows = []
        for q in qs:
            saved = progress.get(f"run{k + 1}:{q['id']}", lambda: answer_one(session, q))
            row = saved["row"]
            rows.append(row)
            contexts.append({"run": k + 1, **saved["context"]})
            print(f"[run{k + 1}] [{'OK' if row['ok'] else 'NG'}] {q['id']} {row['status']} | {row['answer'][:80]}", flush=True)
        score = {g: sum(r["ok"] for r in rows if r["id"].startswith(g)) for g in GROUPS
                 if any(r["id"].startswith(g) for r in rows)}
        score["total"] = sum(r["ok"] for r in rows)
        score["ok_with_gold_cited"] = sum(bool(r["ok"] and r.get("gold_cited")) for r in rows)   # 통과 중 정답 근거 인용 (경로 제외 문항은 gold_cited 가 None 이라 세지 않음)
        score["path_eligible"] = sum(bool(q.get("gold")) and not retrieval_metrics.path_excluded(q) and q["id"] in {r["id"] for r in rows} for q in qs)  # 경로 지표의 분모
        runs.append({"score": score, "metrics": summarize_run(qs, rows), "rows": rows})
        print(f"[run{k + 1}] {score}", flush=True)
    usage = {key: sum(r[key] for run in runs for r in run["rows"]) for key in USAGE}   # 이어서 실행해도 전체 합
    summary = {key: {"runs": [r["score"][key] for r in runs],
                     "mean": round(statistics.mean(r["score"][key] for r in runs), 2)} for key in runs[0]["score"]}
    out = {"set": args.set, "ranking": os.environ["LINEAGE_RANKING"], "guardrails": True, "n": len(qs),
           "temperature": os.environ.get("OPENAI_TEMPERATURE") or "default",
           "model": config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL), "summary": summary, "manifest": manifest, "usage": usage, "runs": runs}
    path = free_path(ROOT / "data" / f"eval_{args.name}.json")
    private = ROOT / "data_private" / "eval"
    private.mkdir(parents=True, exist_ok=True)
    publish_json(free_path(private / f"{path.stem.removeprefix('eval_')}_contexts.json"), {"rows": contexts})
    publish_json(path, out)
    progress.finish()
    print(json.dumps({"summary": summary, "usage": usage, "file": path.name}, ensure_ascii=False))
    usage_line(f"eval_multi {path.stem}", out["model"], usage["calls"], usage["prompt_tokens"], usage["completion_tokens"])
    usage_line(f"eval_multi {path.stem} 임베딩", config.setting("OPENAI_EMBED_MODEL", config.EMBEDDING_MODEL),
               sum(r.get("embedding_calls", 0) for run in runs for r in run["rows"]),
               embedding=sum(r.get("embedding_tokens", 0) for run in runs for r in run["rows"]))


# ==============================================================
# 평가 실행.
# 입력: 명령행 옵션 / 반환: 없음
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(FILES), default="main")
    ap.add_argument("--ranking", choices=["structural", "rrf", "rrf_rerank"], default=config.RANKING)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--retrieval-only", action="store_true",
                    help="답변 생성만 생략. 경로·순위 방식에 따라 유료 임베딩·재순위화 호출이 발생합니다.")
    ap.add_argument("--stage", type=int, choices=[1, 2])
    ap.add_argument("--name")
    args = ap.parse_args()
    args.name = args.name or f"{args.set}_{args.ranking}"
    config.load_env()
    os.environ["LINEAGE_RANKING"] = args.ranking
    driver, session = graph.connect()
    try:
        if args.retrieval_only:
            retrieval_only(session, ["structural", "rrf", "rrf_rerank"], args.set, args.stage)
        else:
            run_eval(session, args)
    finally:
        session.close()
        driver.close()


if __name__ == "__main__":
    main()
