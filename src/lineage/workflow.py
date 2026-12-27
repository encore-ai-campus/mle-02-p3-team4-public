"""질문 한 건의 실행 순서를 LangGraph StateGraph 로 정의한다.

    START → input_guard ─(차단)→ END
                 │
                 ▼
            supervisor ─┬→ retriever ─┐
                 ▲      ├→ planner ───┤
                 │      ├→ reasoner ──┤
                 │      ├→ verifier ──┘  작업이 끝나면 supervisor 로 돌아온다
                 └──────┘      └→ output_guard → END
다음 작업은 agents.py 가 정하고, 검증은 verify.py 가 한다.
DB 세션은 State 에 넣지 않고 요청마다 context 로 전달한다 (컴파일된 workflow 는 모든 요청이 공유).
"""
import re
from typing import Any, TypedDict                                   # State·Context 정의

from langgraph.graph import END, StateGraph                         # LangGraph 공식 API
from langgraph.runtime import Runtime                               # 요청별 자원(context) 접근

from . import answer, config, guardrails, planner, search, tracing  # 검색·계획·답변·안전 검사·추적
from .advanced import advanced_search                               # 선택한 고급 RAG 기법
from .agents import step, supervisor_node                           # 감독 에이전트
from .evidence import describe, select                              # 근거 검사에 넘길 글
from .verify import verification_node                               # 검증 에이전트


class State(TypedDict, total=False):
    question: str
    evidence: list | None
    linked: list
    route: str
    escalate: bool       # 결합 경로로 다시 검색해야 하는가
    draft: dict | None
    check: dict | None
    attempts: int
    papers: list         # 질문에 이름이 나온 논문 id
    authors: list        # 질문에 이름이 나온 저자
    planned: bool        # 계획 에이전트를 거쳤는가
    insufficient: bool   # 고급 RAG 채점에서 쓸 근거가 하나도 없는가 (답을 만들지 않고 보류)
    status: str          # answered | held | out_of_scope | blocked_input | blocked_document | blocked_output
    technique: str | None  # 고급 RAG 기법 (없으면 기본 검색)
    advanced: dict       # 기법 실행 기록
    documents_ok: bool   # 지금 근거가 검사를 통과했는가
    withheld_reason: str | None
    blocked_reason: str | None
    trace_id: str | None
    trace: list
    next: str
    decisions: list       # 감독 판단 기록 (step, action, source, reason)


class Context(TypedDict):
    session: Any                                                    # 요청의 Neo4j 읽기 세션


# ==============================================================
# 검색 노드: 경로 판단과 근거 수집. 그래프에 없는 대상이면 보류
# 입력: State / 반환: {evidence, linked, route, ..., trace}
# ==============================================================
def retriever_node(s: State, runtime: Runtime[Context]) -> dict:
    forced = "hybrid" if s.get("escalate") else None
    if s.get("technique"):
        res = advanced_search(runtime.context["session"], s["question"], s["technique"], forced_route=forced)
    else:
        res = search.search(runtime.context["session"], s["question"], forced_route=forced)
    return retrieval_state(s, res)


POINTING = re.compile(r"^\s*(그|이|저|해당) ?(논문|연구)")    # 질문 맨 앞의 지시어


# ==============================================================
# 검색 결과를 State 변경분으로 바꿈: 범위 밖·쓸 근거 없음 판단 (DB·API 없음)
# 입력: State, search 결과 / 반환: {evidence, linked, route, ..., trace[, status, draft, insufficient]}
# ==============================================================
def retrieval_state(s: State, res: dict) -> dict:
    top = max([e.get("score", 0) for e in res["evidence"] if e["source"] == "vector"] or [0])
    line = (f"retriever: 경로 {res['route']}({res['route_reason']}), 순위 {res['ranking']}, "
            f"근거 {len(res['evidence'])}개, 이름연결 {res['linked'] + res['authors']}, 벡터최고 {top:.2f}")
    st = {"evidence": res["evidence"], "linked": res["linked"] + res["authors"], "route": res["route"],
          "papers": res["linked"], "authors": res["authors"], "escalate": False, "insufficient": False,
          "documents_ok": False, "trace": step(s, line)}
    if res.get("advanced"):
        st["advanced"] = res["advanced"]
    if not res["linked"] and not res["authors"] and top < config.MIN_VECTOR_SCORE:
        st["status"] = "out_of_scope"
    if not res["linked"] and not res["authors"] and POINTING.match(s.get("question") or ""):
        # 가리키는 대상이 없는 질문("그 논문은…")은 추측하지 않고 되묻는다
        st |= {"insufficient": True, "status": "held",
               "draft": {"answerable": False, "answer": "", "claims": [],
                         "gaps": "어느 논문을 말씀하시는지 알 수 없습니다. 논문 제목을 알려 주세요."},
               "trace": step({"trace": st["trace"]}, "retriever: 가리키는 논문이 없음 → 되묻기")}
    elif res.get("unknown"):
        # 그래프에 없는 대상(예: Mamba)을 묻는다 → LLM에 넘기지 않고 보류
        st["status"] = "out_of_scope"
        st["trace"] = step({"trace": st["trace"]}, f"retriever: 그래프에 없는 이름 {res['unknown']} → 보류")
        st["draft"] = {"answerable": False, "answer": "", "claims": [],
                       "gaps": f"수집한 논문 그래프에 없는 이름: {', '.join(res['unknown'])}"}
    elif res.get("no_citation") and st.get("status") != "out_of_scope":
        # 없는 인용을 전제한 질문은 다른 논문으로 바꿔 답하지 않는다
        citer, cited = res["no_citation"]
        gaps = f"수집한 자료에는 {citer}가 {cited}를 인용한 기록이 없습니다."
        st |= {"insufficient": True, "status": "held",
               "draft": {"answerable": False, "answer": "", "claims": [], "gaps": gaps},
               "trace": step({"trace": st["trace"]}, f"retriever: {citer}→{cited} 인용 없음 → 보류")}
    elif res.get("insufficient") and st.get("status") != "out_of_scope":
        # 무관하다고 채점한 근거로는 답을 만들지 않는다
        st |= {"insufficient": True, "status": "held",
               "draft": {"answerable": False, "answer": "", "claims": [], "gaps": "질문에 답하는 데 쓸 수 있는 근거가 없음"},
               "trace": step({"trace": st["trace"]}, "retriever: 채점 결과 쓸 근거 없음 → 보류")}
    return st


# ==============================================================
# 계획 노드: 중간 논문을 거치면 근거를 더 찾음
# 입력: State / 반환: {evidence, planned, trace}
# ==============================================================
def planner_node(s: State, runtime: Runtime[Context]) -> dict:
    if any(e.get("chain") for e in s["evidence"]):              # 정확한 경로가 있으면 중간 논문을 추측하지 않는다
        return {"planned": True, "trace": step(s, "planner: 두 논문 사이 경로를 이미 찾아 생략")}
    evidence, line = planner.expand(runtime.context["session"], s["question"], s["evidence"], s.get("papers") or [], s.get("authors") or [])
    return {"evidence": evidence, "planned": True, "documents_ok": False, "trace": step(s, line)}


# ==============================================================
# 근거에 AI 를 조종하는 지시문이 없는지 검사 (LLM 1회)
# 입력: 질문, 근거 / 반환: 통과 여부
# ==============================================================
def documents_pass(question: str, evidence: list) -> bool:
    return guardrails.check_documents(question, "\n".join(describe(e) for e in select(evidence)))[0]


# ==============================================================
# 추론 노드: 근거 목록으로 초안 작성
# 입력: State / 반환: {draft, attempts, check, trace}
# ==============================================================
def reasoner_node(s: State) -> dict:
    checked = {}
    if not s.get("documents_ok"):                # 답변을 만들기 전에 근거를 검사
        if not documents_pass(s["question"], s["evidence"]):
            return {"status": "blocked_document", "draft": {"answerable": False, "answer": "", "claims": []},
                    "trace": step(s, "guardrails: 근거에서 AI 지시문 감지 → 차단")}
        checked = {"documents_ok": True}
    problems = s["check"]["problems"] if s.get("check") and not s["check"]["ok"] else None
    draft = answer.generate(s["question"], s["evidence"], problems)
    n = s.get("attempts", 0) + 1
    return {**checked, "draft": draft, "attempts": n, "check": None,
            "trace": step(s, f"reasoner#{n}: answerable={draft.get('answerable')}")}


# ==============================================================
# Node 등록과 Edge 연결
# ==============================================================
builder = StateGraph(State, context_schema=Context)                 # 요청마다 새 State 를 쓰는 그래프 정의
builder.add_node("supervisor", tracing.traced("supervisor", "agent")(supervisor_node))
builder.add_node("retriever", tracing.traced("retriever", "retriever")(retriever_node))
builder.add_node("planner", tracing.traced("planner", "agent")(planner_node))
builder.add_node("reasoner", tracing.traced("reasoner", "agent")(reasoner_node))
builder.add_node("verifier", tracing.traced("verification", "agent")(verification_node))
builder.add_node("input_guard", guardrails.input_guard_node)          # 검사 구간 추적은 check_* 가 남긴다
builder.add_node("output_guard", guardrails.output_guard_node)
builder.set_entry_point("input_guard")
builder.add_conditional_edges("input_guard", lambda s: END if s.get("status") else "supervisor", ["supervisor", END])
builder.add_conditional_edges("supervisor", lambda s: s["next"],
                              {"retriever": "retriever", "planner": "planner", "reasoner": "reasoner",
                               "verifier": "verifier", END: "output_guard"})
builder.add_edge("output_guard", END)
for worker in ("retriever", "planner", "reasoner", "verifier"):
    builder.add_edge(worker, "supervisor")
workflow = builder.compile()                                        # 컴파일된 그래프는 요청 사이에서 공유


# ==============================================================
# 보류·차단 사유 코드
# 입력: 마지막 State / 반환: 사유 문자열, 답한 경우 None
# ==============================================================
def withheld_reason(s: State) -> str | None:
    status = s.get("status")
    if status == "out_of_scope":
        return "out_of_scope"
    if status != "held":
        return None
    check = s.get("check") or {}
    if check.get("unavailable"):
        return "verification_unavailable"
    if check.get("conflicting"):
        return "conflicting_evidence"
    if check and not check.get("ok"):
        # 이전 검증 상태에는 구조화된 플래그가 없으므로 기존 사유도 읽는다.
        if any(str(p).startswith(("검증을 실행하지 못함", "남은 답의 검증을 실행하지 못함"))
               for p in check.get("problems", [])):
            return "verification_unavailable"
        return "unsupported_claims"
    return "insufficient_evidence"


# ==============================================================
# 차단 사유 코드
# 입력: 마지막 State / 반환: unsafe_input · unsafe_document · unsafe_output, 차단이 아니면 None
# ==============================================================
def blocked_reason(s: State) -> str | None:
    return {"blocked_input": "unsafe_input", "blocked_document": "unsafe_document",
            "blocked_output": "unsafe_output"}.get(s.get("status"))


# ==============================================================
# 질문 한 건 실행
# 입력: Neo4j 읽기 세션, 질문 / 반환: 마지막 State
# ==============================================================
def run(session, question: str, technique: str | None = None) -> State:
    with tracing.span("paper_lineage_qa", as_type="chain") as obs:
        s = workflow.invoke({"question": question, "trace": [], "technique": technique},
                            {"recursion_limit": config.RECURSION_LIMIT}, context={"session": session})   # 연결은 State 밖에서 전달
        if s.get("status") != "out_of_scope" and not str(s.get("status")).startswith("blocked"):
            if s.get("draft") and not s["draft"].get("answerable"):
                s["status"] = "held"
            if s.get("check") and not s["check"]["ok"]:
                s["status"] = "held"
        s["withheld_reason"], s["blocked_reason"] = withheld_reason(s), blocked_reason(s)
        if obs is not None:
            obs.update(metadata={"status": s.get("status"), "withheld_reason": s["withheld_reason"], "blocked_reason": s["blocked_reason"],
                                 "trajectory": [d["action"] for d in s.get("decisions", [])]})
    return s
