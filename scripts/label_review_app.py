"""인용 라벨 사람 검수 화면 (Streamlit).

실행:
    .venv/bin/streamlit run scripts/label_review_app.py --server.port 8511 --server.address 127.0.0.1

- 한 번에 엣지 하나: 인용하는 논문 → 인용된 논문, 인용 문장, LLM 라벨과 이유.
- 단축키  Y: LLM 라벨이 맞음 / A: Claude 1차 검수 판정 채택 / S: 수정한 라벨로 저장 / N: 건너뛰기 / B: 이전.
- 저장은 바로 CSV(human_label, human_ok)에 반영된다. 끄고 다시 켜면 안 본 행부터 이어서.
- 처음 저장하기 전에 원본을 citation_labels_review.orig.csv로 한 번 백업한다.

CSV는 data_private/ 아래에 있어 저장소에 커밋되지 않는다 (S2 재배포 금지).
"""
from __future__ import annotations

import csv
import os
import shutil
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = Path(os.environ.get("REVIEW_CSV", ROOT / "data_private/expanded/citation_labels_review.csv"))
BACKUP = CSV_PATH.with_name(CSV_PATH.stem + ".orig.csv")

LABELS = {
    "CRITIQUES": "한계 지적",
    "CONTRASTS": "차별화",
    "OUTPERFORMS": "성능 우위",
    "COMPARES": "비교 대상",
    "EXTENDS": "확장",
    "USES": "사용",
    "CITES_FINDING": "발견 인용",
    "BACKGROUND": "일반 언급",
    "UNCLEAR_TARGET": "대상 불명확(매칭 오류)",
    "NO_CONTEXT": "문장 없음",
}
IMPORTANT = {"CRITIQUES", "CONTRASTS", "OUTPERFORMS", "EXTENDS"}  # 답변에 직접 쓰이는 라벨


# ==============================================================
# CSV 를 읽는다.
# 입력: 검수 CSV / 반환: (열 이름, 행)
# ==============================================================
def load() -> tuple[list[str], list[dict]]:
    with CSV_PATH.open(encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        return list(rd.fieldnames or []), list(rd)


# ==============================================================
# CSV 를 저장한다.
# 입력: 열 이름, 행 / 반환: 없음
# ==============================================================
def save(fields: list[str], rows: list[dict]) -> None:
    if not BACKUP.exists():
        shutil.copy2(CSV_PATH, BACKUP)
    tmp = CSV_PATH.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, CSV_PATH)  # 중간에 끊겨도 파일이 깨지지 않게


# ==============================================================
# 먼저 볼 행의 순서.
# 입력: 행 / 반환: 정렬 키
# ==============================================================
def priority(r: dict) -> tuple:
    labs = set(filter(None, r["llm_labels"].split("|")))
    ev = r["evidence_sentence"].strip()
    return (
        {"N": 0, "IMP": 1}.get(r.get("claude_agree", ""), 2),  # Claude 1차 검수와 의견이 다른 행 먼저
        0 if "UNCLEAR_TARGET" in labs else 1,
        0 if len(ev) < 80 else 1,              # 짧은 근거 문장은 의심
        0 if labs & IMPORTANT else 1,         # 답변에 쓰이는 라벨 먼저
        -len(labs),                           # 라벨 여러 개 = 애매할 가능성
    )


# ==============================================================
# 보여 줄 순서.
# 입력: 행, 정렬 방식, 안 본 것만 / 반환: 행 번호 목록
# ==============================================================
def order(rows: list[dict], mode: str, only_todo: bool) -> list[int]:
    idx = list(range(len(rows)))
    if mode == "의심·중요한 행 먼저":
        idx.sort(key=lambda i: priority(rows[i]))
    elif mode == "답변에 쓰이는 라벨만":
        idx = [i for i in idx if set(rows[i]["llm_labels"].split("|")) & (IMPORTANT | {"UNCLEAR_TARGET"})]
        idx.sort(key=lambda i: priority(rows[i]))
    if only_todo:
        idx = [i for i in idx if not rows[i]["human_ok"]]
    return idx


st.set_page_config(page_title="인용 라벨 검수", layout="wide")
fields, rows = load()

with st.sidebar:
    st.header("검수 설정")
    mode = st.radio("순서", ["의심·중요한 행 먼저", "답변에 쓰이는 라벨만", "CSV 순서"])
    only_todo = st.checkbox("안 본 행만", value=True)
    done = sum(1 for r in rows if r["human_ok"])
    ok = sum(1 for r in rows if r["human_ok"] == "Y")
    st.metric("검수 완료", f"{done} / {len(rows)}")
    st.progress(done / len(rows) if rows else 0.0)
    if done:
        st.caption(f"LLM 라벨 그대로 맞음 {ok}건 · 수정 {done - ok}건 (일치율 {ok / done:.0%})")
    st.caption("단축키  Y LLM 맞음 · A Claude 판정 채택 · S 수정 저장 · N 건너뛰기 · B 이전")
    st.caption(f"파일: {CSV_PATH.relative_to(ROOT) if CSV_PATH.is_relative_to(ROOT) else CSV_PATH}")
    with st.expander("라벨 기준"):
        for k, v in LABELS.items():
            st.markdown(f"- **{k}** {v}")
        st.caption("자세한 기준: LABELING_GUIDE.md")

queue = order(rows, mode, only_todo)
key = (mode, only_todo)
if st.session_state.get("qkey") != key:
    st.session_state.qkey = key
    st.session_state.pos = 0
    st.session_state.history = []
    st.session_state.forced = None

if not queue:
    st.success("이 조건에서 검수할 행이 없습니다. 모두 끝났습니다.")
    st.stop()

pos = min(st.session_state.pos, len(queue) - 1)
forced = st.session_state.get("forced")  # '이전'으로 돌아간 행 (이미 저장돼 목록에서 빠졌을 수 있음)
i = forced if forced is not None else queue[pos]
r = rows[i]
llm = [x for x in r["llm_labels"].split("|") if x]

st.caption(f"{'이전 행' if forced is not None else f'{pos + 1} / {len(queue)}'} · edge {r['edge']} · CSV {i + 2}행")
st.markdown(f"### {r['citing_title']}")
st.markdown(f"↳ 인용 → **{r['cited_title']}**")
st.caption(f"{r['citing_pid']} → {r['cited_pid']} · S2 의도: {r['s2_intents'] or '없음'}")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("**근거 문장**")
    st.info(r["evidence_sentence"] or "(없음)")
    others = [c for c in r["all_contexts"].split(" || ") if c.strip() and c.strip() != r["evidence_sentence"].strip()]
    if others:
        with st.expander(f"다른 인용 문장 {len(others)}개", expanded=len(r["evidence_sentence"]) < 80):
            for c in others:
                st.markdown(f"- {c}")
with c2:
    st.markdown("**LLM 판정**")
    st.markdown(" ".join(f"`{x}` {LABELS.get(x, '')}" for x in llm) or "(없음)")
    st.caption(r["llm_reason"])
    if r.get("claude_label"):
        agree = {"Y": "LLM과 같음", "IMP": "핵심 라벨은 같음", "N": "LLM과 다름"}.get(r.get("claude_agree", ""), "")
        st.markdown("**Claude 1차 검수** (" + agree + ")")
        st.markdown(" ".join(f"`{x}` {LABELS.get(x, '')}" for x in r["claude_label"].split("|")))
    if r["human_ok"]:
        st.warning(f"이미 검수됨: {r['human_ok']} / {r['human_label']}")

default = [x for x in (r["human_label"].split("|") if r["human_label"] else llm) if x in LABELS]
picked = st.multiselect("라벨 (고쳐야 하면 여기서 바꾸고 '수정 저장')", list(LABELS), default=default,
                        format_func=lambda k: f"{k} · {LABELS[k]}", key=f"pick{i}")


# ==============================================================
# 다음·이전 행으로 옮긴다.
# 입력: 이동 칸 수 / 반환: 없음
# ==============================================================
def go(step: int) -> None:
    st.session_state.history.append(i)
    if st.session_state.get("forced") is not None:  # 이전 행을 고친 뒤엔 원래 위치로 복귀
        st.session_state.forced = None
        return
    # '안 본 행만'이면 저장한 행이 목록에서 빠지므로 같은 위치가 곧 다음 행
    st.session_state.pos = max(0, st.session_state.pos + step)


# ==============================================================
# 현재 행의 검수 결과를 저장한다.
# 입력: 라벨, 확인 값 / 반환: 없음
# ==============================================================
def mark(labels: list[str], ok_flag: str) -> None:
    rows[i]["human_label"] = "|".join(labels)
    rows[i]["human_ok"] = ok_flag
    save(fields, rows)
    go(0 if only_todo else 1)


claude = [x for x in r.get("claude_label", "").split("|") if x in LABELS]
b1, b5, b2, b3, b4 = st.columns(5)
if b5.button("Claude 판정 채택 (A)", shortcut="a", use_container_width=True, disabled=not claude):
    mark(claude, "Y" if sorted(claude) == sorted(llm) else "N")
    st.rerun()
if b1.button("맞음 (Y)", type="primary", shortcut="y", use_container_width=True):
    mark(llm, "Y")
    st.rerun()
if b2.button("수정 저장 (S)", shortcut="s", use_container_width=True, disabled=not picked):
    mark(picked, "Y" if sorted(picked) == sorted(llm) else "N")
    st.rerun()
if b3.button("건너뛰기 (N)", shortcut="n", use_container_width=True):
    go(1)
    st.rerun()
if b4.button("이전 (B)", shortcut="b", use_container_width=True, disabled=not st.session_state.history):
    st.session_state.forced = st.session_state.history.pop()
    st.rerun()
