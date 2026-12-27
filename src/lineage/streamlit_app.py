"""논문 계보 GraphRAG 데모 화면.
실행: uv run --locked streamlit run src/lineage/streamlit_app.py --server.address=127.0.0.1
탭 1 질문하기: LangGraph(감독→검색→추론→검증) 결과, 상태 배지, 주장별 근거 문장, 처리 흐름
탭 2 논문 계보: 논문 하나를 골라 '후속 연구가 어떻게 평가했나'(들어오는 인용)와 '이 논문이 무엇에 기대나'(나가는 인용)
"""
import os
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))                      # streamlit run은 스크립트 폴더만 경로에 넣는다
sys.path.append(str(ROOT))                                  # 기본 모드의 합성 데모(demo.py)는 저장소 맨 위에 있다
from lineage import config, graph, query_log, resilience, web_view  # noqa: E402
from lineage.advanced import TECHNIQUES  # noqa: E402
from lineage.app import run_question, run_search  # noqa: E402
from lineage.llm import USAGE  # noqa: E402
from lineage.result_view import LABEL_KO, answer_urls, attach_citation_korean, labels_ko, render_result, show_search  # noqa: E402
from lineage.user_questions import load_user_questions  # noqa: E402

st.set_page_config(page_title="논문 계보 GraphRAG", layout="wide")


# ==============================================================
# driver 를 한 번만 만든다.
# 입력: 없음 / 반환: Neo4j driver
# ==============================================================
@st.cache_resource
def resources():
    config.load_env()
    driver, session = graph.connect()
    session.close()                                 # 세션은 스레드 사이에 공유하지 않고 요청마다 연다
    return driver


# ==============================================================
# 발표용 화면 (LINEAGE_SIMPLE_VIEW=on). 검색 첫 화면과 답·인용 관계·근거를 한 장에 보여 준다.
# 입력: 없음 / 반환: 없음 (화면 표시)
# ==============================================================
@st.cache_data(show_spinner=False)
def paper_graph() -> dict:
    with graph.open_session(resources()) as sess:
        return web_view.read_graph(sess)


def tab_web():
    try:
        papers = paper_graph()
    except Exception as exc:
        print(f"배경 그래프를 읽지 못했습니다: {type(exc).__name__}", flush=True)
        papers = {"nodes": [], "edges": []}            # 배경 그래프를 못 읽어도 질문은 할 수 있다
    result = st.session_state.get("result")
    out = web_view.page(papers, result, st.session_state.get("asked", ""), st.session_state.get("turn", 0))
    if out.ask:
        st.session_state["asked"] = out.ask.strip()
        st.session_state["result"] = execute(out.ask.strip(), None, search_only=False)
        st.session_state["turn"] = st.session_state.get("turn", 0) + 1
        st.rerun()                                     # 결과를 넣어 화면을 다시 그린다
    if out.home:
        st.session_state.pop("result", None)
        st.session_state.pop("asked", None)
        st.rerun()
    if result and "state" not in result:               # 실행 오류는 기존 표시를 쓴다
        show_result(result)


# ==============================================================
# '질문하기' 탭.
# 입력: 없음 / 반환: 없음 (화면 표시)
# ==============================================================
def tab_ask():
    examples = load_user_questions()
    with st.sidebar:
        st.subheader("연구자가 실제로 찾는 인용 관계")
        for q in examples:
            if st.button(q["question"], key=q["id"], use_container_width=True):
                st.session_state["q"] = q["question"]
        st.caption("예시를 누르면 질문만 채워집니다. 검색 또는 질문하기는 별도로 누르세요.")
        st.caption(f"이번 실행 LLM 호출 {USAGE['calls']}회")
        st.caption("NeMo Guardrails 입력·근거·출력 검사는 항상 실행합니다.")
    technique = st.selectbox("고급 RAG 기법", [None, *TECHNIQUES], format_func=lambda k: TECHNIQUES.get(k, "사용 안 함"))
    q = st.text_input("질문", key="q", placeholder="예: 이 논문이 인용한 연구는 어떤 선행 연구를 다시 인용하나요?")
    left, right = st.columns([1, 6])
    search_clicked = left.button("검색만")
    clicked = right.button("질문하기", type="primary", disabled=not q.strip())
    if (search_clicked or clicked) and q.strip():
        st.session_state["result"] = execute(q.strip(), technique, search_only=search_clicked)
    show_result(st.session_state.get("result"))


# ==============================================================
# 버튼을 눌렀을 때만 실행
# 입력: 질문, 기법, 검색만 여부 / 반환: 화면에 남길 결과. 실패하면 오류 종류만 담는다.
# ==============================================================
def execute(question: str, technique: str | None, search_only: bool) -> dict:
    try:
        with st.spinner("검색하고 근거를 확인하는 중..."), graph.open_session(resources()) as sess:
            if search_only:
                found = resilience.with_retries(lambda: run_search(sess, question, technique))
                return {"question": question, "search": found}
            before, started = dict(USAGE), time.perf_counter()
            state = resilience.with_retries(lambda: run_question(sess, question, technique))
            elapsed = time.perf_counter() - started
            try:
                urls = answer_urls(sess, state)
            except Exception:
                # 주소가 없어도 검증이 끝난 답과 근거 문장은 그대로 보여 준다.
                urls = {}
            try:
                attach_citation_korean(sess, state)
            except Exception:
                pass                                # 번역을 못 읽어도 영어 원문으로 보인다
    except Exception as error:
        result = {"question": question, "error": type(error).__name__, "guard_unavailable": str(error) == "guard_unavailable"}
        saved = None if search_only else resilience.find_fallback(question)
        if saved:                                   # 시연 질문이면 저장된 실행 결과를 보여 준다 (그렇다고 화면에 밝힌다)
            result["fallback"] = saved
        return result
    used = {k: USAGE[k] - before[k] for k in USAGE}          # Guardrails 호출은 세지 않는다
    return {"question": question, "state": state, "elapsed": elapsed, "used": used, "urls": urls}


# ==============================================================
# 마지막 결과 표시. 다른 조작으로 화면을 다시 그려도 남는다.
# 입력: execute 의 반환값(없으면 None) / 반환: 없음
# ==============================================================
def show_result(result: dict | None) -> None:
    if not result:
        return
    st.caption(f"실행한 질문: {result['question']}")
    if "error" in result:
        st.error(f"실행 중 {result['error']} 오류가 발생했습니다.")
        if result["guard_unavailable"]:
            st.caption("안전성 검사를 실행하지 못했습니다. OPENAI_API_KEY 와 네트워크를 확인하세요.")
        if result.get("fallback"):
            show_fallback(result["fallback"])
        else:
            st.caption("시연 질문이라면 사이드바의 예시 질문을 누르면 저장된 결과를 볼 수 있는 질문이 있습니다.")
    elif "search" in result:
        show_search(result["search"])
    else:
        render_result(result["state"], result["elapsed"], result["used"], result.get("urls") or {})



def show_fallback(item: dict) -> None:
    # No historical snapshot is distributed by this public source edition.
    st.warning("Offline fallback answers are not distributed in this edition.")


def tab_lineage(sess):
    with query_log.request("논문 계보 탐색: 논문 목록") as log:
        log["status"] = "browsed"
        papers = graph.fetch(sess, "lineage_papers", graph.LINEAGE_PAPERS)
    pick = st.selectbox("논문", papers, format_func=lambda p: f"{p['title']} ({p['year']}) · 내부 피인용 {p['n']} · {p['pid']}")
    if not pick:
        return
    labels = st.multiselect("관계 종류", list(LABEL_KO), default=["CRITIQUES", "CONTRASTS", "OUTPERFORMS", "EXTENDS"],
                            format_func=lambda x: LABEL_KO[x])
    with query_log.request(f"논문 계보 탐색: {pick['pid']}") as log:
        log["status"] = "browsed"
        incoming = graph.fetch(sess, "lineage_incoming", graph.LINEAGE_INCOMING, pid=pick["pid"], labels=labels)
        outgoing = graph.fetch(sess, "lineage_outgoing", graph.LINEAGE_OUTGOING, pid=pick["pid"], labels=labels)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("후속 연구의 평가 (이 논문을 인용한 쪽)")
        for r in incoming:
            with st.container(border=True):
                st.markdown(f"**{r['citing']}** ({r['citing_year']}) · {labels_ko(r['labels'])} · 라벨 출처 {r['src']}")
                for t in r["texts"]:
                    st.caption(t[:400])
    with col2:
        st.subheader("이 논문이 기댄 선행 연구 (이 논문이 인용한 쪽)")
        for r in outgoing:
            with st.container(border=True):
                st.markdown(f"**{r['cited']}** ({r['cited_year']}) · {labels_ko(r['labels'])} · 라벨 출처 {r['src']}")
                for t in r["texts"]:
                    st.caption(t[:400])


# ==============================================================
# 저장된 시연 자료만 표시한다. 실시간 질문·계보 탐색은 실행하지 않는다.
# 입력: 없음 / 반환: 없음 (로컬 JSON을 화면에 표시)
# ==============================================================
def main():
    if os.environ.get("LINEAGE_ENABLE_LIVE") != "1":
        from demo import main as synthetic_demo
        synthetic_demo()
        return
    if web_view.enabled():
        tab_web()
        return
    st.warning("Live mode requires your own licensed corpus, database, and provider credentials.")
    st.title("논문 계보 GraphRAG")
    st.caption("RAG·LLM 논문의 인용 관계와 인용 문장을 근거로 답하고, 근거로 확인되지 않으면 답하지 않습니다. "
               "데이터: OpenAlex(CC0), Semantic Scholar(https://www.semanticscholar.org).")
    view = st.radio("화면", ("질문하기", "논문 계보 탐색"), horizontal=True)
    if view == "질문하기":
        tab_ask()
    else:
        with graph.open_session(resources()) as sess:
            tab_lineage(sess)


if __name__ == "__main__":                       # streamlit 은 스크립트를 __main__ 으로 실행한다. 가져오기만 할 때(테스트)는 화면을 그리지 않는다
    main()
