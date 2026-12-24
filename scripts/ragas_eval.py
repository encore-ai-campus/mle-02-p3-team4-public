"""RAGAS 평가 4지표: Faithfulness(답이 인용 근거에 충실한가), Answer Relevancy(답이 질문에 맞는가),
Context Precision·Context Recall(제시 순위 근거를 기준 답변과 대조. 기준 답변과 순위 근거가 있는 행만).

입력: data_private/eval/<이름>_contexts.json (scripts/eval_multi.py 결과의 첫 실행, rows[].contexts = 답이 인용한 근거)
출력: --out (기본 data/ragas_result.json) (문항별 점수 + 평균)

각 지표는 유한 점수만 평균하고 미채점·보류·오류를 따로 보고한다.
- 실제로 답한(answered) 문항만 잰다. 보류·범위 밖은 답이 없어서 지표가 의미가 없으므로 따로 센다.
- 평가 LLM은 RAGAS_LLM_MODEL(기본 gpt-6-luna), 임베딩은 OPENAI_EMBED_MODEL(기본 text-embedding-3-small).
기준 답변: --references (기본 data/reference_answers_draft.json, 사람이 검토하지 않은 초안). 'none' 이면 두 지표를 빼고 잰다.
Offline eligibility: python3 -B -S scripts/ragas_eval.py --eligibility [--input PATH] [--limit N]
Paid execution is disabled pending an independently trusted input/snapshot lease verifier.
결과 파일이 이미 있으면 시각을 붙인 새 이름으로 쓴다.
"""
import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_modes import Progress, free_path, publish_json  # noqa: E402

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
# 빌려 쓰는 로컬 채점 서버의 조건 (2026-12-24): 동시 2개, 넉넉한 시간 초과, 재시도 1~2회
LOCAL_CONCURRENCY = 2
LOCAL_TIMEOUT_SECONDS = 300
LOCAL_RETRIES = 2
LOCAL_MAX_TOKENS = 4096                              # RAGAS 기본 1024 는 긴 채점 JSON 이 잘릴 수 있다


# ==============================================================
# 기준 답변 읽기
# 입력: 파일 경로 또는 'none' / 반환: {문항 id: 기준 답변}
# ==============================================================
def load_references(path: str) -> dict:
    if path == "none":
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))["references"]


# ==============================================================
# 문항 점수의 평균 (API 없음)
# 입력: 채점한 행, 대상 행, 문항 접두어 / 반환: {n, n_scored, n_held, 지표: {answered_only, held_as_zero}}
# 그 지표를 잰 행이 없으면 값은 None 이다.
# ==============================================================
def metric_value(value):
    if value is None:
        return None, "missing_value"
    if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
        return None, "invalid_or_nonfinite"
    if not 0 <= value <= 1:
        return None, "outside_metric_range"
    return value, "finite"


def plan_rows(source, limit, groups=("H1", "H2")):
    rows = [r for r in json.loads(source)["rows"]
            if r.get("run", 1) == 1 and r["id"].startswith(groups)]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate scoring IDs")
    answered = [r for r in rows if r.get("status") == "answered"]
    eligible_answer = [r for r in answered if isinstance(r.get("answer"), str) and r["answer"].strip()]
    selected = eligible_answer[:limit] if limit else eligible_answer
    return rows, eligible_answer, selected


def has_cited(row):
    cited = context_sets(row)[0]
    return bool(isinstance(cited, list) and cited and all(isinstance(x, str) and x.strip() for x in cited))


def summarize(out, rows, group, *, eligible_answer, selected):
    pop, answers, chosen, attempted = ([x for x in seq if x["id"].startswith(group)]
                                      for seq in (rows, eligible_answer, selected, out))
    def failed(row):
        return (row.get("withheld_reason") in ("verification_unavailable", "guard_unavailable", "operational_error")
                or row.get("status") not in
                ("held", "answered", "out_of_scope", "blocked_input", "blocked_output", "blocked_document"))

    held = sum(x.get("status") == "held" and not failed(x) for x in pop)
    operational = sum(failed(x) and x.get("status") != "answered" for x in pop)
    result = {"n": len(pop), "n_held": held, "n_operational_error": operational,
              "n_other_not_answered": sum(x.get("status") != "answered" for x in pop)-held-operational,
              "n_answer_missing": sum(x.get("status") == "answered" for x in pop) - len(answers),
              "n_unselected": len(answers) - len(chosen), "n_selected": len(chosen),
              "n_selected_missing_cited": sum(not has_cited(x) for x in chosen), "n_attempted": len(attempted)}
    for key in METRICS:
        finite = [x[key] for x in attempted if x["metric_status"][key] == "finite"]
        not_applicable = sum(x["metric_status"][key] == "not_applicable" for x in attempted)
        result[key] = {"answered_only": round(sum(finite)/len(finite), 3) if finite else None,
                       "n_attempted": len(attempted) - not_applicable, "n_finite": len(finite),
                       "n_unavailable": len(attempted) - not_applicable - len(finite),
                       "n_not_applicable": not_applicable}
    return result


def check_resume(done, selected_ids):
    for key, row in done.items():
        try:
            if key not in selected_ids or row["id"] != key or set(row["metric_status"]) != set(METRICS):
                raise ValueError
            json.dumps(row, allow_nan=False)
            for metric in METRICS:
                state = row["metric_status"][metric]
                value, reason = metric_value(row[metric])
                if state == "finite":
                    if reason != state:
                        raise ValueError
                elif row[metric] is not None or state not in (
                        "missing_value", "invalid_or_nonfinite", "outside_metric_range", "not_applicable"):
                    raise ValueError
        except (ValueError, TypeError, KeyError):
            raise SystemExit("Invalid RAGAS checkpoint; preserve it and use a separate checkpoint before a new run.") from None


# ==============================================================
# 답한 문항을 채점해 결과 파일 저장 (유료 API)
# 입력: 명령행 옵션 / 반환: 없음
# ==============================================================
def score_manifest(source, references, llm, embedding, limit, ragas_version):
    return {"version": 3, "metric_policy": "run1-H1H2-v3-finite-accounting", "metrics": list(METRICS),
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "reference_sha256": None if references is None else hashlib.sha256(references).hexdigest(),
            "llm": llm, "embedding": embedding, "limit": limit, "ragas": ragas_version}


def local_judge_settings(env):
    """로컬 채점 모델 설정. 주소·키 값은 출력·결과에 남기지 않는다. 임베딩 이름은 선택."""
    missing = [name for name in ("HYEMI_BASE_URL", "HYEMI_MODEL") if not env.get(name, "").strip()]
    if missing:
        raise SystemExit(f"로컬 채점 설정이 없습니다: {', '.join(missing)}")
    return {"base_url": env["HYEMI_BASE_URL"].strip(), "api_key": env.get("HYEMI_API_KEY", "").strip() or "none",
            "model": env["HYEMI_MODEL"].strip(), "embed_model": env.get("HYEMI_EMBED_MODEL", "").strip() or None}


def context_sets(row):
    """Keep legacy Faithfulness available without pretending it is ranked retrieval."""
    cited = row.get("contexts")
    ranked = row.get("ranked_shown_contexts")
    exact = row.get("context_provenance") == "final-citations-and-ranked-shown-v1"
    ranked = ranked if exact and isinstance(ranked, list) and ranked and all(
        isinstance(text, str) and text.strip() for text in ranked) else None
    return cited, ranked, ("exact_final_citations" if exact else "legacy_export_unverified")


async def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data_private" / "eval" / "main_rrf_rerank_contexts.json"))
    ap.add_argument("--out", default=str(ROOT / "data" / "ragas_result.json"))
    ap.add_argument("--references", default=str(ROOT / "data" / "reference_answers_draft.json"))
    ap.add_argument("--limit", type=int, default=0)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="reserved: unavailable until a trusted pilot lease can be verified")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--eligibility", action="store_true", help="입력 자격만 확인 (외부 호출 없음)")
    mode.add_argument("--local-judge", action="store_true",
                      help="HYEMI_* 로컬 모델로 채점 (비공식 점수)")
    ap.add_argument("--openai-embed", action="store_true",
                    help="로컬 임베딩이 없을 때 답변 관련성의 임베딩만 OpenAI 로 계산 (유료)")
    ap.add_argument("--checkpoint", type=Path, help="기존 진행 내용 보존 후 새 실행을 위한 별도 파일 경로")
    ap.add_argument("--require-current", action="store_true", help="require an independently attested current input")
    args = ap.parse_args(argv)
    if args.require_current:
        ap.error("M5 current certification refused: UNATTESTED (no independent input/snapshot attestation verifier).")
    if args.execute:
        # Do not relax on receipt presence, matching metadata, or a CLI flag.
        # The local producer explicitly cannot attest the snapshot and there
        # is no trusted lease verifier wired to this entry point.
        ap.error("M5 execution disabled: no trusted input/snapshot lease verifier. Use --eligibility.")
    if args.limit < 0:
        ap.error("--limit은 0 이상이어야 합니다.")
    if args.eligibility:
        raw = Path(args.input).read_bytes()
        rows, answers, selected = plan_rows(raw, args.limit)
        ref_raw = None if args.references == "none" else Path(args.references).read_bytes()
        refs = {} if ref_raw is None else json.loads(ref_raw)["references"]
        usable = [row for row in selected if has_cited(row)]
        preflight = summarize([], rows, ("H1", "H2"), eligible_answer=answers, selected=selected)
        print(json.dumps({"input_attestation": "UNATTESTED", "current_certified": False,
                          "source_sha256": hashlib.sha256(raw).hexdigest(),
                          "reference_sha256": None if ref_raw is None else hashlib.sha256(ref_raw).hexdigest(),
                          "selected_ids": [row["id"] for row in selected],
                          "eligible_core": len(usable),
                          "legacy_unverified": sum(context_sets(row)[2] == "legacy_export_unverified" for row in usable),
                          "eligible_optional": sum(bool(refs.get(row["id"]) and context_sets(row)[1]) for row in usable),
                          "counts": {k:v for k,v in preflight.items() if k.startswith("n")},
                          "provider_calls": 0, "official_score": None}, ensure_ascii=False, indent=2))
        return
    if not args.local_judge:
        print("무료 계획: run=1 H1/H2 중 답변·근거가 있는 문항만 대상. "
              f"상한={args.limit or '없음'}, 지표: Faithfulness·Answer Relevancy"
              + (" 및 참조·순위 근거 목록이 있는 행의 Context Precision·Recall" if args.references != "none" else "")
              + ". 입력·.env 읽기, API·DB 호출, 결과 쓰기 없음.")
        return
    source = Path(args.input).read_bytes()
    ref_blob = None if args.references == "none" else Path(args.references).read_bytes()
    references = {} if ref_blob is None else json.loads(ref_blob)["references"]
    from lineage.config import load_env
    load_env()
    os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # 사용 통계 전송 끔
    local = local_judge_settings(os.environ)
    chat_model, emb_model = f"local:{local['model']}", local["embed_model"]
    openai_embed = args.openai_embed and not emb_model
    if openai_embed:
        emb_model = os.environ.get("OPENAI_EMBED_MODEL", "").strip() or "text-embedding-3-small"
    settings = score_manifest(source, ref_blob, chat_model, emb_model, args.limit, version("ragas"))
    path = args.checkpoint or ROOT / "data_private" / "eval" / f"ragas_local_{Path(args.input).stem}.progress.jsonl"
    groups = ("H1", "H2", "G3")
    rows, answers, todo = plan_rows(source, args.limit, groups)
    progress = Progress(path, settings)  # Old/incompatible progress fails before provider initialization.
    check_resume(progress.done, {r["id"] for r in todo if has_cited(r)})
    import instructor
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI(base_url=local["base_url"], api_key=local["api_key"],
                         max_retries=LOCAL_RETRIES, timeout=LOCAL_TIMEOUT_SECONDS)
    # 서버가 response_format·tools 를 받지 않아 프롬프트로 JSON 을 받는다
    llm = llm_factory(local["model"], client=client, mode=instructor.Mode.MD_JSON,
                      max_tokens=LOCAL_MAX_TOKENS, max_retries=1)   # 형식 오류 재시도 (연결 재시도는 client)
    faith = Faithfulness(llm=llm)
    rel = None                                  # 로컬 임베딩 모델이 없으면 답변 관련성은 재지 않는다
    if emb_model:
        embed_client = AsyncOpenAI(max_retries=LOCAL_RETRIES, timeout=60) if openai_embed else client
        rel = AnswerRelevancy(llm=llm, embeddings=OpenAIEmbeddings(client=embed_client, model=emb_model))
    precision, recall = ContextPrecision(llm=llm), ContextRecall(llm=llm)

    gate = asyncio.Semaphore(LOCAL_CONCURRENCY)   # 문항 안의 호출은 차례로 하므로 서버 요청도 2개를 넘지 않는다
    failed = []

    async def score(r):
        cited, ranked, provenance = context_sets(r)
        if not has_cited(r):
            print(f"[skip] {r['id']}: contexts 없음 (scripts/eval_multi.py를 새 코드로 다시 돌려야 함)")
            return None
        if r["id"] in progress.done:
            return progress.done[r["id"]]
        async with gate:
            if len(failed) >= 3:                      # 서버가 계속 실패하면 남은 문항은 보내지 않는다
                return None
            started = perf_counter()
            try:
                f = await faith.ascore(user_input=r["question"], response=r["answer"], retrieved_contexts=cited)
                a = (await rel.ascore(user_input=r["question"], response=r["answer"])).value if rel else None
                reference = references.get(r["id"])
                p = c = None
                if reference and ranked:
                    p = (await precision.ascore(user_input=r["question"], reference=reference, retrieved_contexts=ranked)).value
                    c = (await recall.ascore(user_input=r["question"], retrieved_contexts=ranked, reference=reference)).value
            except Exception as error:                # 주소가 섞일 수 있어 오류 이름만 남긴다
                failed.append(r["id"])
                print(f"{r['id']} 채점 실패: {type(error).__name__}")
                return None
            raw_values = dict(zip(METRICS, (f.value, a, p, c), strict=True))
            measured = {METRICS[0]} | ({METRICS[1]} if rel else set()) | (set(METRICS[2:]) if reference and ranked else set())
            normalized = {key: metric_value(raw) if key in measured
                          else (None, "not_applicable") for key, raw in raw_values.items()}
            broken = [key for key in measured if normalized[key][1] != "finite"]
            if broken:                                # 잘못된 점수는 완료로 저장하지 않고 다음 실행에서 다시 잰다
                failed.append(r["id"])
                print(f"{r['id']} 채점 실패: 유효하지 않은 점수 ({', '.join(sorted(broken))})")
                return None
            row = {"id": r["id"], "ok": r.get("ok"),
                   **{key:value for key,(value,_) in normalized.items()},
                   "metric_status": {key:reason for key,(_,reason) in normalized.items()},
                   "n_contexts": len(cited), "n_ranked_shown_contexts": len(ranked or []), "faithfulness_context_provenance": provenance, "evidence_ids": r.get("evidence_ids"),
                   "seconds": round(perf_counter() - started, 2)}
            row = progress.get(r["id"], lambda: row)
            print(f"{r['id']} {row['seconds']}초 faithfulness={row['faithfulness']} answer_relevancy={row['answer_relevancy']}")
            return row

    out = [row for row in await asyncio.gather(*(score(r) for r in todo)) if row]

    summary = {label: summarize(out, rows, group, eligible_answer=answers, selected=todo)
               for label, group in (("all", groups), ("H1", "H1"), ("H2", "H2"), ("G3", "G3"))}
    summary.update({
               "references": Path(args.references).name,
               "llm": chat_model, "embedding": emb_model, "current_certified": False})
    scored = {row["id"] for row in out}
    unscored = [r["id"] for r in todo if has_cited(r) and r["id"] not in scored]   # 실패했거나 중단으로 못 보낸 문항
    summary.update({"complete": not unscored, "failed_ids": sorted(failed), "unscored_ids": unscored})
    out_path = args.out if args.out != ap.get_default("out") else str(ROOT / "data_private" / "eval" / "ragas_local_result.json")
    publish_json(free_path(out_path), {"settings": settings, "summary": summary, "rows": out})
    if not unscored:
        progress.finish()
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if unscored:
        print(f"채점 못 한 문항 {len(unscored)}개. 진행 파일을 남겨 두었으니 같은 명령으로 이어서 채점할 수 있습니다.")
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
