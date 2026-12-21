"""Present scoped local citation paths without claiming semantic validation."""
import re

import streamlit as st

ARXIV = re.compile(r"\d{4}\.\d{4,5}(?:v\d+)?")


def linked_originals(hop):
    a, b = hop["citing"], hop["cited"]
    if hop.get("context_status") != "linked":
        return []
    return [s for s in hop.get("sentences", ())
            if s.get("cid", "").startswith(f"{a}>{b}#") and s.get("text", "").strip()]


def path_evidence_status(hops):
    """Separate traversal direction from the availability of pair-specific quotes."""
    if not hops or any(not linked_originals(hop) for hop in hops):
        return "missing_context"
    if any(hop.get("traversed_with_citation") is False for hop in hops):
        return "reverse_step"
    if all(hop.get("traversed_with_citation") is True for hop in hops):
        return "linked_in_direction"
    return "direction_unknown"


def render_paths(paths, titles=None, *, key_prefix="path"):
    titles = titles or {}
    for index, path in enumerate(paths, 1):
        hops = path["hops"]
        with st.expander(f"경로 후보 {index} · {len(hops)}단계", expanded=True):
            st.caption("탐색 순서와 인용 방향은 다를 수 있습니다. 화살표는 실제 인용 방향입니다.")
            state = path_evidence_status(hops)
            if state == "missing_context":
                st.caption("부분 경로: 한 단계 이상에서 해당 인용 쌍의 구절을 확인하지 못했습니다.")
            elif state == "reverse_step":
                st.caption("역방향 탐색 포함: 저장 구절은 연결됐지만 동일 방향으로 이어진 인용 경로가 아닙니다.")
            elif state == "linked_in_direction":
                st.caption("정방향 경로: 모든 단계에 저장된 인용 구절이 연결돼 있습니다.")
            else:
                st.caption("저장 구절은 연결됐으나 탐색 방향 기록이 불완전합니다.")
            for step, hop in enumerate(hops, 1):
                a, b = hop["citing"], hop["cited"]
                st.text(f"{step}단계 · {titles.get(a, a)} → {titles.get(b, b)}")
                if ARXIV.fullmatch(a):
                    st.link_button("인용한 논문 출처", f"https://arxiv.org/abs/{a}", key=f"{key_prefix}_{index}_{step}")
                else:
                    st.caption("원문 링크 미확인")
                originals = linked_originals(hop)
                if not originals:
                    st.warning("이 인용 관계의 저장된 원문 구절은 확인되지 않았습니다.")
                    continue
                for sentence in originals:
                    st.text(f"{sentence["cid"]} · {sentence["text"][:600]}")
