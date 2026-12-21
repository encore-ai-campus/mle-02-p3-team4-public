"""감독(Supervisor) 에이전트: 다음에 일할 노드를 고르고 판단을 기록한다.

실행 순서와 종료 조건은 코드가 정한다(LLM 호출 없음). 분기와 종료 조건 (위에서부터 먼저 맞는 것)
  1. 근거가 없음                          → 검색
  2. 범위 밖 또는 쓸 근거 없음(CRAG)      → 종료 (out_of_scope | held)
  3. 연결된 논문·저자가 있고 계획 전  → 계획 (중간 논문을 거치면 한 번 더 검색)
  4. 초안이 없음                          → 추론
  5. 답할 수 없음 + 결합 경로가 아님 + 첫 시도 → 검색 (결합 경로로 넓혀 한 번 더)
  6. 답할 수 없음                         → 종료 (held)
  7. 검증 전                              → 검증
  8. 검증 통과                            → 종료 (answered)
  9. 추론 횟수가 남음                     → 추론 (검증 지적을 반영)
  10. 그 밖                                → 종료 (held)
"""
import logging                                                      # 감독 판단 기록

from langgraph.graph import END                                     # 종료 노드

from . import config                                                # 추론 횟수·계획 사용 여부
from .query_log import current_request, set_stage                   # 요청 로그의 처리 흐름과 현재 단계

logger = logging.getLogger(__name__)                                # 이 모듈의 판단을 기록하는 로거

MAX_SUPERVISOR_STEPS = 12                                           # 한 요청에서 감독이 일할 수 있는 최대 횟수 (정상 경로는 8회 이하)


class SupervisorStepLimit(RuntimeError):
    pass


# ==============================================================
# 처리 흐름 한 줄을 상태와 요청 로그에 남김
# 입력: State, 문장 / 반환: 새 trace 목록
# ==============================================================
def step(state: dict, text: str) -> list:
    item = current_request.get()                                    # 현재 요청 (요청 밖이면 None)
    if item is not None:
        item["steps"].append(text)
    return state.get("trace", []) + [text]


# ==============================================================
# 다음에 해야 할 작업
# 입력: State / 반환: 노드 이름, "escalate" 또는 END (모듈 설명의 분기 표를 그대로 따른다)
# ==============================================================
def next_action(state: dict) -> str:
    if state.get("evidence") is None:
        return "retriever"
    if state.get("status") == "out_of_scope" or state.get("insufficient"):
        return END
    draft = state.get("draft")                                      # 추론 결과
    if (draft is None and state.get("linked") and not state.get("planned")
            and config.setting("LINEAGE_PLANNER", config.PLANNER) == "on"):
        return "planner"
    if not draft:
        return "reasoner"
    if not draft.get("answerable"):
        if state.get("route") != "hybrid" and state.get("attempts", 0) == 1:
            return "escalate"
        return END                                                  # 같은 근거로 다시 추론시키면 판정이 뒤집힐 수 있어 보류한다
    if not state.get("check"):
        return "verifier"
    if state["check"]["ok"]:
        return END
    if state.get("attempts", 0) < config.MAX_REASON_ATTEMPTS:
        return "reasoner"
    return END


# ==============================================================
# 감독 노드: 다음 작업을 State 에 기록
# 입력: State / 반환: {next, trace, decisions[, escalate]}
# 방문 횟수가 상한을 넘으면 예외로 종료한다 (무한 반복 방지).
# ==============================================================
def supervisor_node(state: dict) -> dict:
    set_stage("supervisor")
    decisions = state.get("decisions", [])                          # 지금까지의 판단 (요청별)
    if len(decisions) >= MAX_SUPERVISOR_STEPS:
        raise SupervisorStepLimit(f"실행 횟수 상한 {MAX_SUPERVISOR_STEPS}회 초과")
    action, reason, update = next_action(state), None, {}
    if action == "escalate":                                        # 결합 경로로 넓혀 다시 검색
        action, reason = "retriever", "escalate"
        update = {"escalate": True, "draft": None, "evidence": None, "planned": False}
    name = "end" if action == END else action                       # 화면·로그에 쓰는 이름
    set_stage("output_guard" if action == END else action)
    decision = {"step": len(decisions) + 1, "action": name, "source": "rule", "reason": reason}
    logger.info("Supervisor: step=%d action=%s", decision["step"], name)
    return {**update, "next": action, "trace": step(state, f"supervisor→{name}"), "decisions": [*decisions, decision]}
