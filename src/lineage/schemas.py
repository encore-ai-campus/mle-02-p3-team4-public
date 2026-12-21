"""LLM 응답의 형식 (Pydantic). 형식이 틀린 응답은 통과로 치지 않는다.

모델에는 JSON 응답(json_object)을 요청하고 받은 뒤 여기서 검사한다. 검사에 실패하면 ValueError 라서
호출한 곳의 대체 경로(기본 검색, 계획 없음, 보류)를 그대로 탄다.
"""
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool


class Claim(BaseModel):
    text: str
    evidence_ids: list[Any] = []        # 모르는 번호는 answer.generate 가 INVALID 로 표시한다


class Draft(BaseModel):
    answerable: StrictBool
    answer: str = ""
    claims: list[Claim] = []
    gaps: str | None = None


class ClaimVerdict(BaseModel):
    i: int
    verdict: str                        # supported 가 아니면 모두 뒷받침 안 됨으로 본다
    reason: str | None = None


class Verdict(BaseModel):
    results: list[ClaimVerdict]
    answers_question: StrictBool
    question_reason: str | None = None
    conflicting: StrictBool = False           # 질문의 답에 필요한 근거끼리 모순되는데 답이 알리지 않음
    conflict_reason: str | None = None


class Queries(BaseModel):
    queries: list[Any]


class Grade(BaseModel):
    relevant: list[Any]


class Translation(BaseModel):
    query: str


class Plan(BaseModel):
    model_config = ConfigDict(extra="allow")
    bridge: list[Any]
    followup: str | None = None


# ==============================================================
# 응답이 형식에 맞는지 검사 (API 없음)
# 입력: 형식, 응답 dict / 반환: 받은 dict 그대로. 결정에 쓰는 bool은 변환을 허용하지 않는다.
# ==============================================================
def check(schema: type[BaseModel], data: dict) -> dict:
    schema.model_validate(data)
    return data
