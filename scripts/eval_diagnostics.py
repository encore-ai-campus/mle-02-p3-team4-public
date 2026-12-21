"""답변·보류·근거·응답시간 지표를 분리한다. DB와 API 없이 계산한다."""
import math
import statistics


def ratio(n, d):
    return {"count": n, "n": d, "rate": round(n / d, 4) if d else None}


def summarize_run(questions, rows):
    """유효한 기존 채점(ok)을 사용한다. 의미 정확성을 새로 판정하지 않는다."""
    by_id = {q["id"]: q for q in questions}
    if (len(by_id) != len(questions) or len(rows) != len(questions)
            or len({r["id"] for r in rows}) != len(rows)
            or set(by_id) != {r["id"] for r in rows}):
        raise ValueError("문항과 결과 ID가 일대일로 대응해야 합니다.")
    ans, abstain = [], []
    for row in rows:
        q = by_id[row["id"]]
        expected = q.get("expected_status")
        if expected == "ANSWERED":
            ans.append(row)
        elif expected == "WITHHELD":
            abstain.append(row)
        else:
            raise ValueError(f"{q['id']}: 기대 상태가 올바르지 않습니다.")
    held = ("held", "out_of_scope")
    eligible = [r for r in ans if by_id[r["id"]].get("gold")
                and not by_id[r["id"]].get("path_metric_excluded")]
    cited = [r for r in eligible if isinstance(r.get("gold_cited"), bool)]
    retrieved = [r for r in eligible if isinstance(r.get("gold_retrieved"), bool)]
    times = sorted(r["seconds"] for r in rows if isinstance(r.get("seconds"), (int, float)))
    return {
        "overall_keyword_status_pass": ratio(sum(r["ok"] for r in rows), len(rows)),
        "answerable_keyword_status_pass": ratio(sum(r["ok"] for r in ans), len(ans)),
        "answerable_withheld": ratio(sum(r.get("status") in held for r in ans), len(ans)),
        "answerable_blocked": ratio(sum(str(r.get("status")).startswith("blocked_") for r in ans), len(ans)),
        "withhold_expected_pass": ratio(sum(r["ok"] for r in abstain), len(abstain)),
        "withhold_expected_answered": ratio(sum(r.get("status") == "answered" for r in abstain), len(abstain)),
        "withhold_expected_blocked": ratio(sum(str(r.get("status")).startswith("blocked_") for r in abstain), len(abstain)),
        "gold_retrieval_measurement_coverage": ratio(len(retrieved), len(eligible)),
        "gold_retrieved_at_shown_limit": (ratio(sum(r["gold_retrieved"] for r in retrieved), len(eligible))
                                         if len(retrieved) == len(eligible) else None),
        "gold_cited_measurement_coverage": ratio(len(cited), len(eligible)),
        "gold_cited_and_pass": (ratio(sum(r["ok"] and r["gold_cited"] for r in cited), len(eligible))
                                if len(cited) == len(eligible) else None),
        "latency_seconds": {"n": len(times), "mean": round(statistics.mean(times), 2) if times else None,
                            "p95": times[math.ceil(len(times) * 0.95) - 1] if times else None},
        "chat_calls_logged": sum(r.get("calls", 0) for r in rows),
        "embedding_calls_logged": sum(r.get("embedding_calls", 0) for r in rows),
        "embedding_tokens_logged": sum(r.get("embedding_tokens", 0) for r in rows),
    }
