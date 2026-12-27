"""실행 결과 한 건을 Streamlit 화면에 표시한다. 입력과 실행은 streamlit_app.py."""
import re                                                           # 답변의 근거 번호 제거

from urllib.parse import urlsplit

import streamlit as st                                              # 화면 표시

from . import config, tracing                              # 표시 상한과 문장 정렬
from .evidence import claim_entries, shown_sentences, where, unique_pages          # 근거 문장과 본문 위치

LABEL_KO = {"CRITIQUES": "한계 지적", "CONTRASTS": "차별화", "OUTPERFORMS": "성능 우위", "COMPARES": "비교",
            "EXTENDS": "확장", "USES": "사용", "CITES_FINDING": "발견 인용", "BACKGROUND": "배경",
            "UNCLEAR_TARGET": "대상 불분명", "NO_CONTEXT": "문장 없음"}
STATUS = {"answered": ("근거 확인된 답", "green"), "held": ("보류: 근거로 확인 불가", "orange"),
          "out_of_scope": ("범위 밖 질문", "gray"), "blocked_input": ("차단: 입력 Guardrails", "red"),
          "blocked_output": ("차단: 출력 Guardrails", "red"),
          "blocked_document": ("차단: 근거 검사 Guardrails", "red")}
ROUTE_KO = {"graph": "그래프", "vector": "벡터", "hybrid": "벡터+그래프 결합"}


def source_url(*candidates):
    """Only publish ordinary web references; a landing page is not a verified PDF edition."""
    for url in candidates:
        if not isinstance(url, str) or any(c.isspace() or ord(c) < 32 for c in url) or "\\" in url:
            continue
        try:
            parts = urlsplit(url)
            if parts.scheme in {"https", "http"} and parts.hostname and parts.username is None and parts.password is None:
                return url
        except ValueError:
            continue
    return None


# ==============================================================
# 관계 라벨을 한글로 바꾼다.
# 입력: 라벨 목록 / 반환: 한글 라벨 문자열
# ==============================================================
def labels_ko(ls):
    return ", ".join(LABEL_KO.get(x, x) for x in (ls or []))


# ==============================================================
# 근거에 나온 논문의 원문 주소를 읽는다.
# 입력: 세션, 근거 id 목록 / 반환: {pid: url}
# ==============================================================
def paper_urls(sess, ids):
    pids = list({i for e in ids for i in e[2:].split(">")} if ids else [])
    if not pids:
        return {}
    query = "MATCH (p:Paper {project:$project}) WHERE p.pid IN $ids RETURN p.pid AS pid, p.url AS url"
    rows = sess.execute_read(lambda tx: tx.run(query, ids=pids, project=config.PROJECT_TAG).data())
    return {r["pid"]: r["url"] for r in rows}


# ==============================================================
# 추론·검증에 실제로 쓰인 문장을 원래 순서로 표시한다. 외부 호출 없음.
# 입력: 문장 목록, 주소 표 / 반환: 없음 (화면 표시)
# ==============================================================
def show_sentences(sentences, urls):
    for sentence in sentences:
        cid = sentence["cid"]
        url = urls.get(cid.split(">")[0])
        source = f" · [원문 논문]({url})" if url else ""
        ko = sentence.get("ko") or sentence.get("screen_ko")
        if ko:
            st.caption(f"인용 문장 `{cid}`{source} · Claude 번역·사람 검토 전")
            st.text(ko)
        else:
            st.caption(f"인용 문장 `{cid}`{source}  \n{sentence['text'][:600]}")


# ==============================================================
# 화면에 보일 인용 문장에 DB의 번역을 붙인다. 번역이 없거나 읽지 못하면 영어만 보인다.
# 입력: 읽기 세션, 답변 상태 / 반환: 없음 (문장 항목에 ko 추가)
# ==============================================================
def attach_citation_korean(sess, state):
    sentences = [s for e in state.get("evidence") or [] for s in e.get("sentences") or []]
    if not sentences:
        return
    rows = sess.run("MATCH (c:CitationContext {project:$project}) "
                    "WHERE c.cid IN $cids AND c.ko_text IS NOT NULL "
                    "RETURN c.cid AS cid, c.text AS text, c.ko_text AS ko",
                    project=config.PROJECT_TAG, cids=list({s["cid"] for s in sentences}))
    korean = {(r["cid"], " ".join(r["text"].split())): r["ko"] for r in rows}
    for s in sentences:
        ko = korean.get((s["cid"], " ".join(s["text"].split())))
        if ko:
            s["ko"] = ko
    for e in state.get("evidence") or []:           # 검색 뒤에 더한 근거도 목록에서 한글로 보인다
        if e.get("kind") != "body" and any(s.get("ko") for s in e.get("sentences") or []):
            e["screen_ko"] = " / ".join(dict.fromkeys(s.get("ko") or s["text"] for s in e["sentences"]))


# ==============================================================
# 실제 선택된 인용 관계의 주소만 명시 실행 중에 한 번 조회한다.
# 입력: 읽기 세션, 답변 상태 / 반환: 논문 주소 표
# ==============================================================
def answer_urls(sess, state):
    if state.get("status") != "answered":
        return {}
    evidence = state.get("evidence") or []
    ids = list(dict.fromkeys(e["id"] for claim in (state.get("draft") or {}).get("claims") or []
                             for e in claim_entries(claim, evidence) or [] if e["id"].startswith("E:")))
    return paper_urls(sess, ids) if ids else {}


def show_body(e):
    if e.get("ko"):
        st.caption("Claude 번역·사람 검토 전")
        st.text(e["ko"])
    else:
        st.text(e["text"])


def show_preview(e):
    prefix = f"[{e['source']}] {e['id']} {labels_ko(e.get('labels'))}"
    if e.get("kind") == "body" and e.get("ko"):
        st.text(prefix)
        show_body(e)
    else:
        st.text(f"{prefix} {(e.get('ko') or e.get('screen_ko') or e.get('text') or e.get('title') or '')[:200]}")


# ==============================================================
# 검색만 실행한 결과(app.run_search)를 보여 준다.
# 입력: run_search 의 반환값 / 반환: 없음 (화면 표시)
# ==============================================================
def show_search(out: dict) -> None:
    res = out["result"]
    if out["status"] == "blocked_input":
        st.warning("이 요청은 논문 계보 질문-답변 범위를 벗어나거나 금지된 유형이라 검색하지 않습니다.")
        return
    if out["status"] == "blocked_document":
        st.warning("검색 자료에서 AI 지시문이 감지돼 결과를 보이지 않습니다.")
        return
    if out["status"] == "out_of_scope":
        st.info("수집한 RAG·LLM 논문 그래프와 관련 없는 질문으로 보여 검색 결과를 보이지 않습니다.")
        return
    if res.get("advanced"):
        st.caption(f"고급 RAG: {res['advanced']}")
    st.markdown(f"**검색 경로: {ROUTE_KO[res['route']]}** ({res['route_reason']}) · 순위 방식 {res['ranking']}")
    for e in list(unique_pages(res["evidence"]))[:config.EVIDENCE_LIMIT]:
        show_preview(e)


# ==============================================================
# 결과의 상태에서 Guardrails 두 검사의 결과를 계산
# 입력: status, 쓸 근거가 없어 답을 만들지 않았는지 / 반환: [{검사, 결과}]
# ==============================================================
def guard_rows(status: str, insufficient: bool = False) -> list[dict]:
    outcomes = {"blocked_input": ("차단", "실행 안 함", "실행 안 함"), "blocked_document": ("통과", "차단", "실행 안 함"),
                "blocked_output": ("통과", "통과", "차단"), "answered": ("통과", "통과", "통과"),
                "out_of_scope": ("통과", "실행 안 함", "실행 안 함")}.get(status, ("통과", "통과", "실행 안 함"))  # 보류한 답은 출력 검사를 하지 않는다
    if insufficient:                                                # 답을 만들지 않아 근거 검사를 하지 않았다
        outcomes = ("통과", "실행 안 함", "실행 안 함")
    names = ("질문 검사 (입력)", "근거 검사 (검색 자료)", "답변 검사 (출력)")
    return [{"검사": name, "결과": outcome} for name, outcome in zip(names, outcomes)]


# ==============================================================
# 답변 흐름 토큰의 비용 추정
# 입력: 토큰 사용량 / 반환: 달러, 가격을 모르는 모델이면 None
# ==============================================================
def estimated_cost(used: dict) -> float | None:
    price = config.PRICE_PER_MILLION.get(config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL))
    if price is None:
        return None
    return (used["prompt_tokens"] * price[0] + used["completion_tokens"] * price[1]) / 1_000_000


# ==============================================================
# 추정 비용과 Trace 링크를 보여 준다.
# 입력: State, 토큰 사용량 / 반환: 없음 (화면 표시)
# ==============================================================
def render_cost_and_trace(s: dict, used: dict) -> None:
    cost = estimated_cost(used)
    st.caption(("추정 비용: 가격을 모르는 모델" if cost is None else f"추정 비용 ${cost:.4f}")
               + " · 감독·추론·검증·재순위화 호출만 계산합니다. 임베딩과 Guardrails 호출은 빠지고, 청구 금액과 다를 수 있습니다.")
    if s.get("trace_id"):
        url = tracing.trace_url(s["trace_id"])
        if url:
            st.markdown(f"[Langfuse Trace 열기]({url})")
        st.caption(f"Trace ID: {s['trace_id']}")


# ==============================================================
# 감독 에이전트의 판단 기록 표시
# 입력: State / 반환: 없음
# ==============================================================
def render_supervisor(s: dict) -> None:
    rows = [{"단계": d["step"], "다음 작업": d["action"], "판단 방식": d["source"], "사유": d["reason"] or ""}
            for d in s.get("decisions") or []]
    if rows:
        with st.expander("감독(Supervisor) 판단"):
            st.dataframe(rows, hide_index=True)


# ==============================================================
# 모델이 근거 목록의 이름표('경로:', '본문:' 등)를 답에 베껴 쓰면 화면에서만 지운다.
# 입력: 글 / 반환: 문장 머리의 이름표를 뺀 글 (저장한 답은 그대로)
# ==============================================================
def plain(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+|\n\s*)(?:경로|본문|인용|관계)\s*:\s*", r"\1", text or "")


# ==============================================================
# 질문 실행 결과 전체 표시
# 입력: session, State, 실행 시간, 토큰 / 반환: 없음
# ==============================================================
def render_result(s: dict, elapsed: float, used_now: dict, urls: dict) -> None:
    text, color = STATUS.get(s.get("status"), ("알 수 없음", "gray"))
    st.markdown(f"### :{color}[{text}]")
    route_line = f"검색 경로: {ROUTE_KO.get(s.get('route'), '-')} · " if s.get("route") else ""
    st.caption(f"{route_line}요청 ID {s.get('request_id')} · {elapsed:.1f}초 · 답변 흐름 LLM {used_now['calls']}회 · "
               f"토큰 입력 {used_now['prompt_tokens']:,} / 출력 {used_now['completion_tokens']:,}")
    st.table(guard_rows(s.get("status"), bool(s.get("insufficient"))))
    render_cost_and_trace(s, used_now)
    if s.get("status", "").startswith("blocked"):
        st.warning("이 요청은 논문 계보 질문-답변 범위를 벗어나거나 금지된 유형이라 답하지 않습니다.")
        st.caption(f"차단 사유: {s.get('blocked_reason')}")
        return
    d = s.get("draft") or {}
    if s.get("status") == "answered":
        st.write(plain(re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", d.get("answer") or "")))
        if d.get("warning"):
            st.warning("주의: " + plain(d["warning"]))
        if d.get("dropped"):
            st.caption(f"근거로 확인되지 않아 뺀 주장 {len(d['dropped'])}개")        # 확인되지 않은 문장은 보이지 않는다
    elif s.get("status") == "out_of_scope":
        st.info("수집한 RAG·LLM 논문 그래프와 관련 없는 질문으로 보여 답하지 않았습니다.")
        if d.get("gaps"):
            st.caption(plain(d["gaps"]))
        st.caption(f"보류 사유: {s.get('withheld_reason')}")
        return                                                      # 범위 밖이면 검색 자료를 보이지 않는다
    else:
        st.warning("근거로 확인되지 않아 답을 보류했습니다.")
        if d.get("gaps"):
            st.write("부족한 근거: " + plain(d["gaps"]))
        problems = (s.get("check") or {}).get("problems") or []
        if problems:
            st.caption(f"검증에서 발견한 문제 {len(problems)}건")            # 문제 문장은 답의 문장을 옮겨 적으므로 건수만
    used = [i for c in d.get("claims") or [] for i in c.get("evidence_ids", [])]
    if s.get("status") == "answered" and used:
        st.subheader("주장별 근거")
        for claim_no, c in enumerate(d.get("claims") or []):
            with st.container(border=True):
                st.markdown(f"**{plain(c['text'])}**")
                chosen = claim_entries(c, s.get("evidence") or [])
                if chosen is None:
                    st.caption("이전 결과의 근거 항목을 정확히 식별할 수 없어 표시하지 않습니다.")
                for evidence_no, e in enumerate(chosen or []):
                    i = e["id"]
                    if i.startswith("E:"):
                        a, b = i[2:].split(">")
                        citing = f"[{e['citing']}]({urls[a]})" if urls.get(a) else e["citing"]
                        cited = f"[{e['cited']}]({urls[b]})" if urls.get(b) else e["cited"]
                        st.markdown(f"{citing} → {cited}  \n"
                                    f"관계: {labels_ko(e.get('labels'))}")
                        seen = shown_sentences(e)
                        if seen:
                            show_sentences(seen, urls)
                        else:
                            st.caption("이 근거에는 인용 문장이 없습니다 (인용 관계와 라벨만).")
                        if e.get("kind") == "path":
                            if e.get("next"):
                                st.text("후속 인용 후보: " + re.sub(r"\[([A-Z_,]+)\]", lambda m: f"[{labels_ko(m[1].split(','))}]", e["next"]))
                            st.caption("이 항목은 첫 번째 인용 관계만 설명합니다. 후속 관계의 원문 구절은 별도로 확인해야 합니다.")
                    elif e["kind"] == "body":
                        st.text(f"{e['title']} · {where(e)} · 본문 {i[2:]}")
                        url = source_url(e.get("canonical_url"), e.get("url"))
                        if url:
                            st.link_button("논문 출처 열기", url, key=f"claim_source_{claim_no}_{evidence_no}")
                            if e.get("page"):
                                st.caption("쪽 번호는 추출에 사용한 PDF 기준이며, 링크는 해당 쪽을 보장하지 않습니다.")
                        else:
                            st.caption("원문 링크 미확인")
                        show_body(e)
                    else:
                        st.caption(f"{i}: {e.get('title') or '; '.join(e.get('titles') or [])}")
    if s.get("advanced"):
        st.caption(f"고급 RAG: {s['advanced']}")
    if s.get("withheld_reason"):
        st.caption(f"보류 사유: {s['withheld_reason']}")
    render_supervisor(s)
    with st.expander("처리 흐름 (LangGraph)"):
        for t in s.get("trace") or []:
            st.text(t)
    found = list(unique_pages(s.get("evidence") or []))
    with st.expander(f"검색된 근거 전체 ({len(found)}개)"):
        for e in found[:60]:
            show_preview(e)
