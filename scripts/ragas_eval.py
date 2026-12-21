"""RAGAS 평가 4지표: Faithfulness(답이 인용 근거에 충실한가), Answer Relevancy(답이 질문에 맞는가),
Context Precision·Context Recall(인용 근거가 기준 답변에 비춰 정확하고 빠짐없는가. 기준 답변이 있는 문항만).

입력: data_private/eval/<이름>_contexts.json (scripts/eval_multi.py 결과의 첫 실행, rows[].contexts = 답이 인용한 근거)
출력: --out (기본 data/ragas_result.json) (문항별 점수 + 평균)

보류 문항 처리 기준: 정답이 있는 문항(H1·H2)만 대상으로 지표마다 두 값을 모두 낸다.
  - answered_only: 답한 문항만 평균 (보류는 n_held로 따로 셈)
  - held_as_zero: 보류를 0점으로 넣은 평균 (답을 적게 해서 점수가 오르는 것을 드러냄)
  범위 밖·근거 부족 문항은 답하지 않는 것이 정답이라 제외한다.
- 실제로 답한(answered) 문항만 잰다. 보류·범위 밖은 답이 없어서 지표가 의미가 없으므로 따로 센다.
- 평가 LLM은 RAGAS_LLM_MODEL(기본 gpt-4.1-mini), 임베딩은 OPENAI_EMBED_MODEL(기본 text-embedding-3-small).
기준 답변: --references (기본 data/reference_answers_draft.json, 사람이 검토하지 않은 초안). 'none' 이면 두 지표를 빼고 잰다.
기본은 무료 계획. 실행: uv run python scripts/ragas_eval.py --execute [--limit N] [--input <eval_multi 가 만든 contexts 파일>] [--references <파일|none>]
결과 파일이 이미 있으면 시각을 붙인 새 이름으로 쓴다.
"""
import argparse
import asyncio
import hashlib
from importlib.metadata import version
import json
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_modes import Progress, free_path, publish_json  # noqa: E402

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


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
def summarize(out: list, rows: list, group) -> dict:
    scored = [x for x in out if x["id"].startswith(group)]
    total = [r for r in rows if r["id"].startswith(group)]
    result = {"n": len(total), "n_scored": len(scored), "n_held": sum(r.get("status") != "answered" for r in total)}
    for key in METRICS:
        values = [x[key] for x in scored if isinstance(x.get(key), (int, float))]
        result[key] = {"answered_only": round(sum(values) / len(values), 3) if values else None,
                       "held_as_zero": round(sum(values) / (len(values) + result["n_held"]), 3) if values else None}
    return result


# ==============================================================
# 답한 문항을 채점해 결과 파일 저장 (유료 API)
# 입력: 명령행 옵션 / 반환: 없음
# ==============================================================
def score_manifest(source, references, llm, embedding, limit, ragas_version):
    return {"version": 2, "metric_policy": "run1-answered-H1H2-v2-ranked-contexts", "metrics": list(METRICS),
            "source_sha256": hashlib.sha256(source).hexdigest(),
            "reference_sha256": None if references is None else hashlib.sha256(references).hexdigest(),
            "llm": llm, "embedding": embedding, "limit": limit, "ragas": ragas_version}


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
    mode.add_argument("--execute", action="store_true", help="실제 유료 평가")
    mode.add_argument("--dry-run", action="store_true")
    ap.add_argument("--checkpoint", type=Path, help="기존 진행 내용 보존 후 새 실행을 위한 별도 파일 경로")
    args = ap.parse_args(argv)
    if args.limit < 0:
        ap.error("--limit은 0 이상이어야 합니다.")
    if not args.execute:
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
    chat_model = os.environ.get("RAGAS_LLM_MODEL", "gpt-4.1-mini")
    emb_model = os.environ.get("OPENAI_EMBED_MODEL", "text-embedding-3-small")
    settings = score_manifest(source, ref_blob, chat_model, emb_model, args.limit, version("ragas"))
    path = args.checkpoint or ROOT / "data_private" / "eval" / f"ragas_{Path(args.input).stem}.progress.jsonl"
    progress = Progress(path, settings)  # Old/incompatible progress fails before a provider client exists.
    from openai import AsyncOpenAI
    from ragas.embeddings import OpenAIEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    client = AsyncOpenAI(max_retries=0, timeout=30)  # 재시도 없음. OPENAI_API_KEY는 .env에서 읽힘 (값 출력 안 함)
    llm = llm_factory(chat_model, client=client)
    emb = OpenAIEmbeddings(client=client, model=emb_model)
    faith, rel = Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb)
    precision, recall = ContextPrecision(llm=llm), ContextRecall(llm=llm)

    rows = [r for r in json.loads(source)["rows"]
            if r.get("run", 1) == 1 and r["id"].startswith(("H1", "H2"))]
    todo = [r for r in rows if r.get("status") == "answered" and r.get("answer")]
    if args.limit:
        todo = todo[: args.limit]
    out = []
    for r in todo:
        cited, ranked, provenance = context_sets(r)
        if not cited:
            print(f"[skip] {r['id']}: contexts 없음 (scripts/eval_multi.py를 새 코드로 다시 돌려야 함)")
            continue
        if r["id"] in progress.done:
            out.append(progress.done[r["id"]])
            continue
        started = perf_counter()
        f = await faith.ascore(user_input=r["question"], response=r["answer"], retrieved_contexts=cited)
        a = await rel.ascore(user_input=r["question"], response=r["answer"])
        reference = references.get(r["id"])
        p = c = None
        if reference and ranked:
            p = (await precision.ascore(user_input=r["question"], reference=reference, retrieved_contexts=ranked)).value
            c = (await recall.ascore(user_input=r["question"], retrieved_contexts=ranked, reference=reference)).value
        row = {"id": r["id"], "ok": r.get("ok"), "faithfulness": f.value, "answer_relevancy": a.value,
               "context_precision": p, "context_recall": c,
               "n_contexts": len(cited), "n_ranked_shown_contexts": len(ranked or []), "faithfulness_context_provenance": provenance, "evidence_ids": r.get("evidence_ids"),
               "seconds": round(perf_counter() - started, 2)}
        out.append(progress.get(r["id"], lambda: row))
        print(f"{r['id']} faith={f.value:.2f} rel={a.value:.2f} ok={r.get('ok')}")

    summary = {"all": summarize(out, rows, ("H1", "H2")), "H1": summarize(out, rows, "H1"), "H2": summarize(out, rows, "H2"),
               "references": Path(args.references).name,
               "llm": os.environ.get("RAGAS_LLM_MODEL", "gpt-4.1-mini")}
    publish_json(free_path(args.out), {"settings": settings, "summary": summary, "rows": out})
    progress.finish()
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
