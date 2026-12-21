"""답변 채점의 공용 함수. eval_multi.py 와 vector_only_baseline.py 가 같이 쓴다.

`answer_must` 는 묶음의 목록이다. 한 묶음 안의 표기는 하나만 있으면 그 묶음이 맞다(OR).
- 기본: 모든 묶음이 맞아야 정답이다(AND). 예전 동작과 같다.
- 선택 필드 `min_groups`(정수): 맞은 묶음이 이 수 이상이면 정답이다. 없으면 기본 동작이다.
- 선택 필드 `word_boundary`(true/false): 켜면 영문·숫자 표기를 다른 낱말 안에서 맞추지 않는다
  ('RMS' 가 'performs' 에, 'Min' 이 'determine' 에 맞는 일을 막는다). 공백·하이픈은 있어도 없어도 같다
  ('RMS Norm' = 'RMS-Norm' = 'RMSNorm'). 한글 표기는 지금처럼 부분 문자열로 본다. 없으면 기본 동작(꺼짐)이다.
"""
import re


def norm(text) -> str:
    return "".join(ch for ch in (text or "").lower() if ch not in "- \u00ad")


def _alt_hit(alt: str, text: str, body: str, boundary: bool) -> bool:
    key = norm(alt)
    if not boundary or not key.isascii():                           # 기본 동작, 한글 등 영문 아닌 표기
        return key in body
    letters = [c for c in key if c.isalnum() or c == "."]           # 점은 '2.1' 같은 숫자 표기에서만 쓴다
    pattern = r"(?<![a-z0-9])" + r"[\s\-\u00ad]*".join(re.escape(c) for c in letters) + r"(?![a-z0-9])"
    return re.search(pattern, (text or "").lower()) is not None


def groups_hit(q: dict, text: str) -> int:
    body = norm(text)
    boundary = q.get("word_boundary", False)
    if not isinstance(boundary, bool):
        raise ValueError(f"{q.get('id')}: word_boundary 는 true/false 여야 합니다 ({boundary!r})")
    return sum(1 for alts in q["answer_must"] if any(_alt_hit(a, text, body, boundary) for a in alts))


def answer_ok(q: dict, text: str) -> bool:
    """답 글이 필수 표현을 충분히 담았는가. 상태(answered)는 따로 본다."""
    groups = q["answer_must"]
    need = q.get("min_groups", len(groups))
    if not isinstance(need, int) or isinstance(need, bool) or not 1 <= need <= len(groups):
        raise ValueError(f"{q.get('id')}: min_groups 는 1 이상 묶음 수 이하의 정수여야 합니다 ({need!r})")
    return groups_hit(q, text) >= need
