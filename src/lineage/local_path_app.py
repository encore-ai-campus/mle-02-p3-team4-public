"""루프백에서만 여는 모델 없는 인용 경로 시연. 기본 Streamlit 앱과 분리됨."""
import os
from pathlib import Path
import sys

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lineage.local_body_guidance import body_guidance  # noqa: E402
from lineage.local_path_demo import DEMO_QUESTION, load_paths  # noqa: E402
from lineage.local_path_supplement import load_supplement  # noqa: E402
from lineage.user_questions import load_user_questions  # noqa: E402
from lineage.local_path_view import render_paths  # noqa: E402


def _path_signature(path):
    return tuple((hop["id"], hop.get("traversed_with_citation")) for hop in path["hops"])


def main():
    st.set_page_config(page_title="로컬 논문 인용 경로")
    st.title("로컬 논문 인용 경로")
    st.info("격리 DB에서 읽은 경로 후보입니다. 모델 답변, 의미 검증 또는 전체 검색 평가가 아닙니다.")
    if st.get_option("server.address") != "127.0.0.1":
        st.error("인용 문장을 표시하려면 서버 주소를 127.0.0.1로 지정해야 합니다.")
        return
    st.caption("특정 탐색 순서를 확인하려면 [논문 A → 논문 B → 논문 C]를 입력하세요.")
    catalog = load_user_questions()
    if catalog:
        with st.sidebar:
            st.subheader("연구자가 실제로 찾는 인용 관계")
            for item in catalog:
                if st.button(item["question"], key="research_" + item["id"]):
                    st.session_state["local_path_query"] = item["question"]
                    st.session_state["local_path_show_supplement"] = True
    st.session_state.setdefault("local_path_query", DEMO_QUESTION)
    question = st.text_input("질문", key="local_path_query", max_chars=400)
    supplemental = st.checkbox("원문 연결 2단계 후보 추가 표시", key="local_path_show_supplement")
    if not st.button("로컬 경로 찾기"):
        return
    if message := body_guidance(question):
        st.info(message)
        return
    filename = os.environ.get("LINEAGE_LOCAL_PATH_CONNECTION")
    if not filename:
        st.error("격리 로컬 DB의 연결 파일을 LINEAGE_LOCAL_PATH_CONNECTION으로 지정하세요.")
        return
    try:
        paths, titles = load_paths(Path(filename), question)
    except Exception as error:
        # 드라이버 메시지에는 접속 상세가 포함될 수 있으므로 출력하지 않는다.
        st.error(f"격리 로컬 DB를 조회하지 못했습니다 ({type(error).__name__}).")
        return
    if not paths:
        st.warning("이 질문으로 연결된 인용 경로를 찾지 못했습니다. 근거 없음 판정은 아닙니다.")
    else:
        render_paths(paths, titles)
    if not supplemental:
        return
    st.subheader("추가 탐색 · 원문 연결 2단계 후보")
    st.caption("기본 후보는 그대로입니다. 저장된 인용 구절이 두 단계 모두 연결된 별도 후보이며, 실제 PDF 판본·쪽과 답변 검증을 뜻하지 않습니다.")
    try:
        extra_paths, extra_titles = load_supplement(Path(filename), question)
    except Exception as error:
        st.warning(f"추가 후보만 조회하지 못했습니다 ({type(error).__name__}).")
        return
    if not extra_paths:
        st.info("추가 탐색에서 두 단계 후보를 찾지 못했습니다. 근거가 없다는 판정은 아닙니다.")
        return
    seen = {_path_signature(path) for path in paths}
    novel = []
    for path in extra_paths:
        signature = _path_signature(path)
        if signature not in seen:
            seen.add(signature)
            novel.append(path)
    if not novel:
        st.info("추가 탐색의 후보는 모두 기본 결과에 이미 표시됐습니다.")
        return
    render_paths(novel, extra_titles, key_prefix="supplemental_path")

if __name__ == "__main__":
    main()
