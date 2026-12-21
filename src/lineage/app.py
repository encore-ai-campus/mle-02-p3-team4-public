"""질문 한 건의 진입점. 입력·근거·출력 검사는 workflow 안에서 항상 실행한다.

공개 함수는 run_lineage(question, search_only, technique) 이며 참고의 요청 계약(상태·사유 이름)을 따른다.
run_question·run_search 는 화면과 평가 스크립트가 쓰는 안쪽 함수다 (State 와 기존 평가 결과 파일의 상태 이름 유지).
실행: python -m lineage.app "질문" [--search-only] [--technique rewrite]
"""
import argparse
import json

from . import config, graph, guardrails, query_log, search, tracing, workflow
from .advanced import TECHNIQUES, advanced_search


# ==============================================================
# 질문 한 건에 답한다. 화면과 평가 스크립트가 쓴다.
# 입력: Neo4j 읽기 세션, 질문, 기법 / 반환: 마지막 State (+request_id, trace_id)
# ==============================================================
def run_question(session, question: str, technique: str | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("질문을 입력하세요.")
    with tracing.span(tracing.TRACE_NAME, as_type="chain", input=tracing.text(question)) as root:
        with query_log.request(question) as log:
            state = workflow.run(session, question, technique)
            log["status"] = state.get("status")
            state |= {"request_id": log["id"], "trace_id": tracing.trace_id()}   # trace_id 는 추적이 꺼지면 None
        if root is not None:
            root.update(output=tracing.text((state.get("draft") or {}).get("answer", "")),
                        metadata={"request_id": state["request_id"], "status": state.get("status"),   # 쿼리 파일 로그와 연결
                                  "technique": technique})
    tracing.flush()
    return state


# ==============================================================
# 검색만 실행한 결과를 보여도 되는지 판단: 범위 밖이면 검사 호출 없이 숨기고, 아니면 근거를 검사 (LLM 1회)
# 입력: 질문, search 결과 / 반환: searched | out_of_scope | blocked_document
# ==============================================================
def search_status(question: str, result: dict) -> str:
    if workflow.retrieval_state({"trace": []}, result).get("status") == "out_of_scope":
        return "out_of_scope"
    if result["evidence"] and not workflow.documents_pass(question, result["evidence"]):
        return "blocked_document"
    return "searched"


# ==============================================================
# 답을 만들지 않고 검색만 실행 (질문 검사, 범위 판단, 근거 검사는 답변과 같다)
# 입력: session, 질문, 기법 / 반환: {status: searched | out_of_scope | blocked_input | blocked_document, result, request_id}
# 보여 주면 안 되는 결과는 담지 않는다 (result=None).
# ==============================================================
def run_search(session, question: str, technique: str | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("질문을 입력하세요.")
    with tracing.span(tracing.TRACE_NAME, as_type="chain", input=tracing.text(question)):
        with query_log.request(question) as log:
            query_log.set_stage("input_guard")
            if not guardrails.check_input(question)[0]:
                log["status"], result = "blocked_input", None
            else:
                query_log.set_stage("search")
                result = advanced_search(session, question, technique) if technique else search.search(session, question)
                query_log.set_stage("document_guard")
                log["status"] = search_status(question, result)
                if log["status"] != "searched":
                    result = None
            out = {"status": log["status"], "result": result, "request_id": log["id"]}
            if log["status"] == "out_of_scope":
                out["withheld_reason"] = "out_of_scope"
    tracing.flush()
    return out


# 안쪽 상태 → 요청 계약의 상태. 범위 밖 질문은 보류(withheld_reason=out_of_scope)다
PUBLIC_STATUS = {"answered": "ANSWERED", "held": "WITHHELD", "out_of_scope": "WITHHELD", "searched": "SEARCH_ONLY",
                 "blocked_input": "BLOCKED", "blocked_document": "BLOCKED", "blocked_output": "BLOCKED"}
WITHHELD_ANSWER = "검색된 근거로 확인할 수 있는 답변을 만들지 못해 답변을 보류합니다."
BLOCKED_ANSWER = "논문 계보 질문-답변 범위를 벗어나거나 금지된 유형이라 답하지 않습니다."


# ==============================================================
# 안쪽 실행 결과를 요청 계약의 dict 로 바꿈 (API·DB 없음)
# 입력: run_question 의 State 또는 run_search 의 결과, search_only / 반환: {status, ...}
# 검증을 통과하지 못한 답은 담지 않는다. 오류는 상태가 아니라 예외다.
# ==============================================================
def to_contract(state: dict, search_only: bool) -> dict:
    found = (state.get("result") or {}) if search_only else state
    status = state["status"]
    result = {"status": PUBLIC_STATUS[status], "ranked_evidence": [e["id"] for e in found.get("evidence") or []],
              "route": found.get("route"), "advanced": found.get("advanced"), "request_id": state["request_id"],
              "trace_id": state.get("trace_id"), "withheld_reason": None,
              "blocked_reason": workflow.blocked_reason(state)}
    if result["status"] == "SEARCH_ONLY":
        result["reranking_skipped"] = "재순위화 미수행" in found.get("ranking", "")
        return result
    if result["status"] == "ANSWERED":
        result["answer"] = state["draft"]["answer"]
    elif result["status"] == "BLOCKED":
        result["answer"] = BLOCKED_ANSWER
    else:
        result["answer"], result["withheld_reason"] = WITHHELD_ANSWER, state.get("withheld_reason")
    if not search_only:
        result |= {"supervisor": state.get("decisions", []), "verification": state.get("check")}
    return result


# ==============================================================
# 질문 한 건의 공개 진입점. 연결을 열고 실행한 뒤 닫는다.
# 입력: question, search_only, technique / 반환: {status: ANSWERED|WITHHELD|BLOCKED|SEARCH_ONLY, ...}
# 빈 질문·모르는 technique 은 ValueError, 실행 실패는 예외로 전달한다.
# ==============================================================
def run_lineage(question: str, search_only: bool = False, technique: str | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("질문을 입력하세요.")
    if technique and technique not in TECHNIQUES:
        raise ValueError("지원하지 않는 고급 RAG 기법입니다.")
    config.load_env()
    driver, session = graph.connect()
    try:
        state = (run_search if search_only else run_question)(session, question, technique)
    finally:
        session.close()
        driver.close()
    return to_contract(state, search_only)


# ==============================================================
# 명령행 실행.
# 입력: 명령행 인자 / 반환: 없음 (결과 JSON 출력)
# ==============================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--technique", choices=list(TECHNIQUES))
    parser.add_argument("--search-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run_lineage(args.question, args.search_only, args.technique), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
