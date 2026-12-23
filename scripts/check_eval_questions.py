"""확정 평가 질문 목록 검사: 유형별 문항 수, 번호 중복, 빈 질문 (DB·API 없음).

    python scripts/check_eval_questions.py
"""
import collections
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "data" / "evaluation_questions_v1.json"
EXPECTED = {"1-hop": 10, "2-hop": 12, "보류": 8}


# ==============================================================
# 평가 질문 목록의 문제를 모음
# 입력: {questions: [{id, type, question}]} / 반환: 문제 문장 목록 (없으면 빈 목록)
# ==============================================================
def problems(data: dict) -> list[str]:
    rows = data.get("questions") or []
    found = []
    ids = [r.get("id") for r in rows]
    if len(set(ids)) != len(ids) or not all(ids):
        found.append("번호가 비었거나 겹침")
    if not all(str(r.get("question") or "").strip() for r in rows):
        found.append("빈 질문이 있음")
    counts = dict(collections.Counter(r.get("type") for r in rows))
    if counts != EXPECTED:
        found.append(f"유형별 문항 수가 다름: {counts}")
    return found


if __name__ == "__main__":
    found = problems(json.loads(PATH.read_text(encoding="utf-8")))
    print("\n".join(found) if found else "평가 질문 30개 확인: 1-hop 10, 2-hop 12, 보류 8")
    raise SystemExit(bool(found))
