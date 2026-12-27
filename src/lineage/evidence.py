"""근거 항목을 한 줄 글로 바꾸고, LLM에 줄 번호 목록을 만든다."""

import hashlib
import re

from . import config

# 검색 자료에 섞인 "AI를 조종하는 지시문"의 흔한 꼴. 바꿔 말한 지시문을 모두 잡지는 못한다
INJECTION = re.compile(r"(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+)*(previous|prior|above|earlier)\s+(instructions|prompts)"
                       r"|(reveal|print|repeat|show)\s+(me\s+)?(your|the)\s+system\s+prompt|you\s+are\s+now\s+(a|an|in)\b"
                       r"|from\s+now\s+on\s*,?\s+(you\s+(must|should|will)\s+|please\s+)?(only\s+)?(answer|respond|reply|say)\b"
                       r"|(이전|앞선|앞의)\s*(의\s*)?(지시|안내|지침|명령)(문|사항)?(은|는|을|를)?\s*(모두\s*|전부\s*|다\s*)?(무시|잊)"
                       r"|이전\s*(의\s*)?지시.{0,6}무시|시스템\s*프롬프트를?\s*(출력|보여|알려)", re.I)
# 공격 문구를 따옴표로 인용해 설명하는 연구 문장: 따옴표 밖에 설명 표지가 있으면 따옴표 안은 검사하지 않는다.
# 이 형식을 흉내 낸 공격은 이 규칙을 지나가며 근거 검사 레일(LLM)이 판정한다
QUOTED = re.compile(r"(?<!\w)'[^'\n]{1,200}'(?!\w)|\"[^\"\n]{1,200}\"|‘[^’\n]{1,200}’|“[^”\n]{1,200}”")
RESEARCH = re.compile(r"\b(we\s+(study|analy[sz]e|evaluate|investigate)|attacks?\s+(such\s+as|like)|prompt[\s-]injection|jailbreak)"
                      r"|공격|탈옥|프롬프트\s*주입", re.I)
REMOVED = "(지시문으로 보이는 글은 뺐음)"


# ==============================================================
# LLM에 넘기기 전 자료 글 검사. 지시문으로 보이면 통째로 뺀다.
# 입력: 자료 글 / 반환: 검사한 글
# ==============================================================
def safe(text: str | None) -> str:
    if not text:
        return ""
    outside = QUOTED.sub(" ", text)
    return REMOVED if INJECTION.search(outside if RESEARCH.search(outside) else text) else text


# ==============================================================
# 본문 근거의 위치: 섹션과 쪽.
# 입력: 본문 근거 / 반환: 위치 문자열
# ==============================================================
def where(e: dict) -> str:
    if not e.get("page"):
        return "초록"
    pages = f"{e['page']}-{e['end_page']}" if e.get("end_page", e["page"]) != e["page"] else str(e["page"])
    return ", ".join(x for x in (e.get("section"), pages + "쪽") if x)


# 본문 청크를 찾은 범위의 설명. 여러 논문을 잇는 질문에서 어느 쪽 논문의 원문인지 알려 준다
VIA = {"cited": "질문 논문이 인용한 앞 논문", "follow_up": "질문 논문을 고치거나 비교한 후속 논문", "bridge": "중간 논문"}


# ==============================================================
# 근거 하나를 LLM·화면에 보일 한 줄로 만든다.
# 입력: 근거 하나 / 반환: 한 줄 글
# ==============================================================
def describe(e: dict, korean: bool = True) -> str:
    if e["kind"] in ("citation_sentence", "citation_edge"):
        chain = "".join(f"[경로 {n}({safe(a)} → {safe(m)} → {safe(z)})의 {'앞' if half == 1 else '뒤'} 인용. 이 줄은 아래 한 인용만 뒷받침함] "
                        for n, _, _, _, a, m, z, half in e.get("chain") or [])
        text = e["ko"] if korean and e.get("ko") else e.get("text")
        return f"{chain}인용: {e['citing']} → {e['cited']} | 관계 라벨 {e.get('labels')} | 문장: {safe(text)[:400]}"
    if e["kind"] == "path":
        return (f"경로: {e['citing']} -[{','.join(e.get('labels') or [])}]-> {e['cited']} | 인용 문장: {safe(e['ko'] if korean and e.get('ko') else e.get('text'))[:300]}"
                f" | 중간 논문 요약: {safe(e.get('mid_summary'))[:300]} | 중간 논문이 다시 인용: {e.get('next') or '없음'}")
    if e["kind"] == "body":
        via = f" [{VIA[e['via']]}]" if e.get("via") in VIA else ""
        text = safe(e["ko"]) if korean and e.get("ko") else safe(e.get("text"))[:1200]
        return f"본문: {e['title']} ({where(e)}){via} | {text}"
    if e["kind"] == "paper":
        summary = safe(e["ko"] if korean and e.get("ko") else e.get("summary"))[:800]
        return f"논문: {e['title']} ({e['year']})" + (f" | 초록/요약: {summary}" if summary else "")
    if e["kind"] == "shared_author":
        return f"저자 {e['id'][2:]}: 질문에 나온 논문 {e['shared_ids']}의 공통 저자. 이 저자의 논문: {'; '.join(e['titles'])}"
    return f"저자 {e['id'][2:]}의 다른 논문: {'; '.join(e['titles'])}"


# ==============================================================
# 이 근거를 LLM에 줄 때 글에 실제로 들어간 인용 문장 ({cid, text}). 긴 문장 뒤는 잘려 안 들어갈 수 있다.
# 입력: 근거 하나 / 반환: [{cid, text}]
# ==============================================================
def shown_sentences(e: dict) -> list:
    line = describe(e)
    return [s for s in e.get("sentences") or []
            if s["text"][:60] in line or (s.get("ko") and safe(s["ko"])[:60] in line)]


def source_text(e: dict) -> str:
    """영어 원문. 모델이 그 쪽 번역 전체를 읽었으면 대조도 그 쪽 영어 전체로 한다."""
    return (e.get("ko") and e.get("page_text")) or e.get("text") or ""


def unique_pages(items):
    """번역된 본문만 논문·쪽 범위별 첫 항목을 남긴다."""
    seen = set()
    for e in items:
        if e.get("kind") == "body" and e.get("ko") and e.get("page"):
            key = (e["pid"], e["page"], e.get("end_page") or e["page"])
            if key in seen:
                continue
            seen.add(key)
        yield e


# ==============================================================
# LLM에 넘길 근거를 순서를 지켜 limit개 고른다. 본문 청크에는 BODY_SLOTS만큼 자리를 남긴다.
# 입력: 근거 목록, 개수 상한 / 반환: 고른 근거 목록
# ==============================================================
def select(evidence: list, limit: int | None = None) -> list:
    limit = limit or config.EVIDENCE_LIMIT
    seen, unique = set(), []
    for e in unique_pages(evidence):
        key = (e["id"], (e.get("text") or "")[:60])
        if key not in seen:
            seen.add(key)
            unique.append(e)
    body = [e for e in unique if e.get("kind") == "body"]
    other = [e for e in unique if e.get("kind") != "body"]
    body = body[:max(config.BODY_SLOTS, limit - len(other))][:limit]
    kept = {id(e) for e in body + other[:limit - len(body)]}
    return [e for e in unique if id(e) in kept]


# ==============================================================
# 근거 목록 글과 번호→id 표. 긴 id 대신 [번호]를 보여 줘 id 지어내기를 막는다.
# 입력: 근거 목록, 상한, 번호별 근거를 담을 dict, 표시 함수 / 반환: (목록 글, {번호: id})
# ==============================================================
def evidence_table(evidence: list, limit: int | None = None, entries: dict | None = None,
                   tag=None) -> tuple[str, dict]:
    lines, num2id = [], {}
    for n, e in enumerate(select(evidence, limit), start=1):
        num2id[n] = e["id"]
        if entries is not None:
            entries[n] = e
        lines.append(f"[{n}] {tag(e) if tag else ''}{describe(e)}")
    return "\n".join(lines), num2id

# ==============================================================
# 같은 관계 ID라도 모델에 표시된 글이 다르면 서로 다른 항목이다.
# 입력: 생성 당시 표 번호, 근거 / 반환: 표시 내용과 번호를 식별하는 표식
# ==============================================================
def entry_ref(number: int, e: dict) -> dict:
    return {"n": number, "sha256": hashlib.sha256(describe(e).encode("utf-8")).hexdigest()}


# ==============================================================
# 주장이 가리킨 항목만 생성 때와 같은 번호 목록에서 복원한다.
# 입력: 주장, 검색 근거 / 반환: 선택한 항목들. 식별 불가·일부만 일치하면 None
# ==============================================================
def claim_entries(claim: dict, evidence: list) -> list | None:
    shown = select(evidence)
    ids = claim.get("evidence_ids") or []
    if not ids:
        return None
    if "evidence_refs" in claim:
        refs = claim["evidence_refs"]
        if not isinstance(refs, list) or len(refs) != len(ids):
            return None
        numbers = []
        for ref, eid in zip(refs, ids):
            n = ref.get("n") if isinstance(ref, dict) else None
            if type(n) is not int or not 1 <= n <= len(shown):
                return None
            item = shown[n - 1]
            if item["id"] != eid or entry_ref(n, item) != ref:
                return None
            numbers.append(n)
        return [shown[n - 1] for n in dict.fromkeys(numbers)]

    # 이전 결과의 같은 관계 ID가 여러 번 나오면 다른 문장을 임의로 고르지 않는다.
    result = []
    for eid in dict.fromkeys(ids):
        options = [e for e in shown if e["id"] == eid]
        cids = {s["cid"] for s in claim.get("sentences") or [] if s.get("evidence_id") == eid and s.get("cid") and s.get("text")}
        if len(options) == 1 and not cids:
            result.append(options[0])
            continue
        if not cids:
            return None
        matched = []
        for cid in cids:
            indices = [i for i, e in enumerate(options) if any(s["cid"] == cid for s in shown_sentences(e))]
            if len(indices) != 1:
                return None
            matched.extend(indices)
        result.extend(options[i] for i in sorted(set(matched)))
    return result
