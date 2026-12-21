"""Offline public demonstration on fictional data, without external services."""
import json
from pathlib import Path
import re
import streamlit as st

from lineage.citation_paths import bounded_paths
from lineage.local_path_view import path_evidence_status

FIXTURE = Path(__file__).with_name("fixtures") / "synthetic_graph.json"

def find_paths(anchor, target, payload):
    papers = payload["papers"]
    records = []
    for edge in payload["edges"]:
        a, b = edge["citing"], edge["cited"]
        for start, neighbor in ((a,b),(b,a)):
            records.append({**edge, "anchor":start, "neighbor":neighbor, "title":papers[neighbor]})
    def fetch(ids):
        return [row for row in records if row["anchor"] in ids]
    found=bounded_paths([anchor],set(),lambda txt: set(re.findall(r"[a-z]+",txt.lower())),fetch)
    return [path for path in found if len(path["hops"])==2 and path["paper_ids"][-1]==target and
            path_evidence_status(path["hops"])=="linked_in_direction"]

def main():
    st.title("Paper Lineage GraphRAG")
    st.caption("합성 데이터로 실제 경로 탐색 코드를 실행합니다. 실재 논문·모델 답변·성능 검증이 아닙니다.")
    payload=json.loads(FIXTURE.read_text())
    papers=payload["papers"]
    a=st.selectbox("출발 논문",list(papers),format_func=papers.get,index=0)
    b=st.selectbox("도착 논문",list(papers),format_func=papers.get,index=2)
    if not st.button("2단계 인용 경로 검색"):
        return
    found=find_paths(a,b,payload)
    if not found:
        st.warning("합성 데이터에서 두 구절이 모두 연결된 정방향 경로를 찾지 못했습니다.")
        return
    for path in found:
        st.subheader(" → ".join(papers[k] for k in path["paper_ids"]))
        for hop in path["hops"]:
            st.write(hop["sentences"][0]["text"])

if __name__=="__main__":
    main()
