"""저비용 평가: 헤드라인 36문항을 하이브리드와 벡터 각각 1회. 기본은 무료 계획."""
import argparse
import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILES = ("check_v2.json", "eval_extra_v1.json", "insufficient_v1.json")
MODES = ("hybrid", "vector")
# 대표 검사는 이미 고정된 문항만 선택한다. 문항·gold·36개 집계 순서는 바꾸지 않는다.
SMOKE = (("H1-N01", "ANSWERED", "1홉"), ("H2-N01", "ANSWERED", "2홉"), ("NE-09", "WITHHELD", "보류"))
# 기존 run_final의 과거 추정: 헤드라인 2회 약 $1.18, 276회 기록 호출.
# 벡터 기존 24문항×2회(별도 검색 포함) $0.52, 145회 기록 호출 → 36문항×1회로 환산.
HISTORICAL_USD = 1.18 / 2 + .52 * 36 / 48
HISTORICAL_CALLS = math.ceil(276 / 2 + 145 * 36 / 48)


def questions(root: Path = ROOT) -> list:
    qs = [q for f in FILES for q in json.loads((root / "data" / f).read_text(encoding="utf-8"))]
    if len(qs) != 36 or len({q["id"] for q in qs}) != 36 or sum(q["expected_status"] == "WITHHELD" for q in qs) != 12:
        raise ValueError("고정된 헤드라인 36문항(보류 12)인지 확인하세요.")
    return qs


def smoke_questions(qs):
    """같은 36개 중 대표 1홉·2홉·보류를 고른다. 선택한 문항이 바뀌었으면 실행하지 않는다."""
    by_id = {q["id"]: q for q in qs}
    selected = []
    for qid, status, label in SMOKE:
        q = by_id.get(qid)
        if q is None or q.get("expected_status") != status:
            raise ValueError(f"대표 {label} 문항({qid})이나 기대 상태가 바뀌었습니다.")
        selected.append(q)
    return selected


def plan_text() -> str:
    return (
        "최소 평가: 동일 36문항 × 하이브리드/벡터 1회 = 72개의 질문 실행\n"
        f"과거 사용량 기록을 기준으로 약 {HISTORICAL_CALLS}회 기록 호출 / ${HISTORICAL_USD:.2f} 추정\n"
        "별도 검색 재실행·전체 132문항 반복·RAGAS/Judge 호출 없음.\n"
        "실제 비용/호출 수는 새 코드 및 Guardrails 사용량에 따라 달라짐. 초기 임베딩·적재 비용 별도.\n"
        "--max-estimated-usd는 과거 추정치 기준 안전장치이며 실제 청구액 상한이 아님."
    )


def next_keys(qs, done, limit):
    """문항별 두 방법을 번갈아 평가한다. 완료된 실행은 다시 호출하지 않는다."""
    return [(q, mode) for q in qs for mode in MODES if f"{mode}:{q['id']}" not in done][:limit]


@contextmanager
def use_search(module, replacement):
    original = module.search
    try:
        module.search = replacement
        yield
    finally:
        module.search = original


def run_batch(session, qs, progress, limit, answer_one, search_module, vector_search, corpus_revision=None):
    """기존 생성·검증·채점기를 공유. 두 방식의 결과와 private contexts는 Progress에 기록."""
    from lineage.comparison_receipt import capture

    def observe(q, mode):
        with capture(mode, corpus_revision) as receipt:
            value = answer_one(session, q)
        return {**value, "row": {**value["row"], "comparison_receipt": receipt}}

    new = []
    for q, mode in next_keys(qs, progress.done, limit):
        key = f"{mode}:{q['id']}"
        with use_search(search_module, vector_search if mode == "vector" else search_module.search):
            saved = progress.get(key, lambda: observe(q, mode))
        new.append(saved["row"])
        print(f"{mode} {q['id']} {'OK' if saved['row']['ok'] else 'NG'}", flush=True)
    return new


def run_pending(*, batch, progress, limit, has_key, preflight, connect, evaluate):
    """호출할 항목이 없으면 DB 접속이나 API 키 확인 없이 종료한다."""
    if not next_keys(batch, progress.done, 1):
        return 0, []
    if not has_key():
        print("OPENAI_API_KEY 없음: 평가하지 않았습니다.")
        return 2, []
    code = preflight()
    if code:
        return code, []
    driver, session = connect()
    try:
        return 0, evaluate(session, batch, progress, limit)
    finally:
        session.close()
        driver.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--execute", action="store_true", help="승인 후 실행")
    ap.add_argument("--max-estimated-usd", type=float, help="과거 추정치 상한. 실제 청구액 제한은 아님")
    ap.add_argument("--max-new", type=int, default=72, help="이번에 새로 수행할 실행 수 상한(두 방식은 별도 건).")
    ap.add_argument("--smoke", action="store_true", help="고정 1홉·2홉·보류 각 1문항을 두 방식으로 점검한다.")
    args = ap.parse_args(argv)
    if not args.smoke:
        print(plan_text())
    if not args.execute and not args.smoke:
        return 0
    qs = questions()
    batch = smoke_questions(qs) if args.smoke else qs
    if args.smoke:
        print("대표 점검: 3문항 × 두 방식(hybrid/vector), 최대 6건.")
        print("대표 6건의 비용은 아직 실측하지 않았습니다. 실제 청구액 상한은 아닙니다.")
        print(f"호출 승인에는 보수적으로 전체 72건의 과거 예상 비용 ${HISTORICAL_USD:.2f}을 기준으로 씁니다.")
        print("전체 평가로 이어갈 수 있도록 같은 33편 본문·벡터 인덱스·gold 선행 점검을 적용합니다.")
        for q, (_, status, label) in zip(batch, SMOKE):
            print(f"  {label} | {q['id']} | 기대 {status} | {q['question']}")
    if not args.execute:
        print("동일한 스냅샷인지 별도로 확인하세요. 선택: LINEAGE_EVAL_CORPUS_REVISION=corpus-r20261219-1")
        return 0
    if args.max_estimated_usd is None or not math.isfinite(args.max_estimated_usd) or args.max_estimated_usd < HISTORICAL_USD:
        print("유료 실행 중단: 예상 비용 승인 상한을 명시해야 합니다.")
        return 2
    if not 1 <= args.max_new <= 72:
        ap.error("--max-new는 1~72이어야 합니다.")
    from run_modes import evaluation_lock

    with evaluation_lock(ROOT / "data_private" / "eval", "minimum"):
        return execute(args, qs, batch)


def execute(args, qs, batch) -> int:
    from lineage import config, graph, search
    from eval_multi import answer_one
    from eval_diagnostics import summarize_run
    from eval_manifest import build_manifest, corpus_revision
    from run_final import check_prerequisites, has_key
    from run_modes import Progress, publish_json, usage_line
    from vector_only_baseline import vector_search

    config.load_env()
    os.environ["OPENAI_TEMPERATURE"] = "0"
    os.environ["LINEAGE_RANKING"] = "rrf_rerank"
    # 대표 점검도 같은 36개 manifest와 체크포인트를 사용한다. 과거 다른 코드의 체크포인트는 재사용하지 않는다.
    try:
        revision = corpus_revision()
    except ValueError as error:
        print(f"평가 보류: {error}")
        return 2
    if revision is None:
        print("코퍼스 라벨 없음: 비교·이어하기 전 동일한 스냅샷인지 별도로 확인하세요.")
    manifest = build_manifest(ROOT, qs, 1)
    output = ROOT / "data" / "eval_minimum.json"
    if output.exists():
        print("이미 eval_minimum.json이 있습니다. 기존 결과를 보존하고 새 이름으로 옮기기 전에는 재실행하지 않습니다.")
        return 2
    private = ROOT / "data_private" / "eval"
    progress = Progress(private / "minimum.progress.jsonl", {"manifest": manifest, "context_export": 2, "modes": list(MODES)})
    code, new = run_pending(batch=batch, progress=progress, limit=args.max_new, has_key=has_key,
                            preflight=check_prerequisites, connect=graph.connect,
                            evaluate=lambda session, batch, progress, limit: run_batch(
                                session, batch, progress, limit, answer_one, search, vector_search, revision))
    if code:
        return code
    if new:
        usage_line("minimum 이번 실행분", config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL),
                   sum(r["calls"] for r in new), sum(r["prompt_tokens"] for r in new), sum(r["completion_tokens"] for r in new))
        usage_line("minimum 이번 임베딩", config.setting("OPENAI_EMBED_MODEL", config.EMBEDDING_MODEL),
                   sum(r.get("embedding_calls", 0) for r in new), embedding=sum(r.get("embedding_tokens", 0) for r in new))
    else:
        print("요청한 비교는 체크포인트에 모두 있어 DB 점검이나 새 호출을 하지 않았습니다.")
    if next_keys(qs, progress.done, 1):
        if args.smoke:
            print(f"대표 점검 완료 {6 - len(next_keys(batch, progress.done, 6))}/6. 전체 평가는 --smoke 없이 이어가세요.")
        print(f"부분 완료 {len(progress.done)}/72. 다음 실행은 같은 조건으로 이어가며 완료 건은 재호출하지 않습니다.")
        return 0
    results = {}
    for mode in MODES:
        rows = [progress.done[f"{mode}:{q['id']}"]["row"] for q in qs]
        results[mode] = {"metrics": summarize_run(qs, rows), "rows": rows}
    report = {"manifest": manifest, "n": 36, "runs_per_mode": 1, "results": results,
              "comparison": "vector_only_vs_full_hybrid",
              "note": "단일 실행 탐색 결과. 독립적인 반복 성능 및 의미 정확도는 별도 검증 필요."}
    # 원문 근거·진행 기록은 이미 비공개 checkpoint에 있다. 자동 삭제하지 않는다.
    publish_json(output, report, indent=2)
    print(json.dumps({m: r["metrics"] for m, r in results.items()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
