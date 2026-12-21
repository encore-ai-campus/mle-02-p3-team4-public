"""평가 문항의 필수 표현(answer_must)이 우연히 맞을 수 있는지 점검한다. 읽기 전용, API·DB 없음.

채점은 공백·하이픈을 지운 소문자 부분 문자열 비교라서 짧은 영문 표기('RMS', 'Min', 'OPT')는 다른 낱말 안에서도 맞는다
('performs', 'determine', 'optimal'). 이 스크립트는 그런 위험 표기와 질문에 이미 들어 있는 표기를 찾아 출력한다.
문항 파일은 바꾸지 않는다. 본문 낱말 표는 data_private/fulltext/seed33_chunks.jsonl 이 있을 때만 쓴다.
사용: uv run python scripts/audit_keywords.py
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grading import norm  # noqa: E402

SETS = ["hybrid_eval_v1", "hybrid_eval_v2_2hop_extra", "heldout_v1", "check_v2", "eval_extra_v1", "body_eval_v1"]


def word_table():
    path = ROOT / "data_private" / "fulltext" / "seed33_chunks.jsonl"
    if not path.exists():
        return collections.Counter()
    text = " ".join(json.loads(line)["text"].lower() for line in path.read_text(encoding="utf-8").splitlines())
    return collections.Counter(re.findall(r"[a-z]+", text))


def risk(keyword: str, question: str, words) -> list[str]:
    k = norm(keyword)
    out = []
    if k in norm(question):
        out.append("질문에 이미 들어 있음")
    if k.isascii() and k.isalpha() and len(k) <= 4:
        inside = [w for w, _ in words.most_common() if k in w and w != k][:3]
        if inside:
            out.append("다른 낱말 안에서도 맞음: " + ", ".join(inside))
        elif not words:
            out.append("짧은 영문 표기(낱말 표 없음)")
    if k.isdigit() and len(k) <= 2:
        out.append("한두 자리 숫자(다른 숫자 안에서도 맞음)")
    return out


def main():
    words = word_table()
    found = 0
    for name in SETS:
        for q in json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8")):
            if q.get("expected_status") != "ANSWERED":
                continue
            for gi, group in enumerate(q["answer_must"]):
                for k in group:
                    r = risk(k, q["question"], words)
                    if r:
                        found += 1
                        print(f"{name} {q['id']} 묶음{gi + 1} '{k}': {'; '.join(r)}")
    print(f"위험 표기 {found}개")


if __name__ == "__main__":
    main()
