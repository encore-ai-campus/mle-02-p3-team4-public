"""검색 지표: Hit Rate, MRR, Recall@K.

계산식은 참고 저장소의 RetrievalEvaluator 와 같다. MRR 은 정답 중 가장 높은 순위 하나를 쓰고,
Recall@K 는 상위 K 안에서 찾은 서로 다른 정답의 비율이다. 45 는 우리 추론기의 근거 상한이다.
"""
from lineage import search

RECALL_AT = (1, 3, 5, 10, 45)


# ==============================================================
# 경로 지표(정답 근거 인용·검색 지표)에서 뺀 문항인가. 답 채점(answer_must)과 정답률 등 다른 지표에는 영향이 없다.
# 입력: 문항 / 반환: bool
# ==============================================================
def path_excluded(q: dict) -> bool:
    return bool(q.get("path_metric_excluded"))


# ==============================================================
# 검색된 근거 id 가 정답 하나에 해당하는가 (논문 정답은 그 논문의 인용 근거도 인정)
# 입력: 근거 id, 정답 id / 반환: bool
# ==============================================================
def matches(evidence_id: str, gold: str) -> bool:
    return search.gold_hit({"evidence": [{"id": evidence_id}]}, gold)


# ==============================================================
# 한 문항의 지표
# 입력: 순위대로의 근거 id, 정답 id / 반환: {hit_rate, mrr, recall@K}
# ==============================================================
def evaluate(ranked: list, golds: list) -> dict:
    ranks = [n for n, i in enumerate(ranked, start=1) if any(matches(i, g) for g in golds)]
    metrics = {"hit_rate": float(bool(ranks)), "mrr": 1.0 / ranks[0] if ranks else 0.0}
    for k in RECALL_AT:
        metrics[f"recall@{k}"] = sum(any(matches(i, g) for i in ranked[:k]) for g in golds) / len(golds)
    return metrics


# ==============================================================
# 검색 방식별 평균
# 입력: 문항별 행 / 반환: {method: {지표: 평균}}
# ==============================================================
def summarize(rows: list) -> dict:
    names = ["hit_rate", "mrr", *(f"recall@{k}" for k in RECALL_AT), "within_limit"]
    grouped = {}
    for row in rows:
        grouped.setdefault(row["method"], []).append(row)
    return {method: {n: round(sum(r[n] for r in group) / len(group), 3) for n in names if n in group[0]}
            for method, group in grouped.items()}
