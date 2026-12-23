"""추론기에 주는 근거마다 '누가 쓴 글이고 누구에 대한 것인지' 표시를 만든다.

검색·재순위화·검증이 쓰는 describe()는 바꾸지 않는다. 표시는 추론기의 근거 목록에만 붙는다.
"""
import re

from .evidence import source_text

from .search import ALIASES

# 논문 이름이지만 방법 일반명으로도 쓰는 말 (본문에 있어도 그 논문을 가리킨다고 보지 않는다)
GENERIC = {"RAG", "GraphRAG", "Graph RAG", "Transformer", "Chain-of-Thought"}
CITATION_MARK = re.compile(r"et al\b|\[\d+(?:,\s*\d+)*\]")
FIRST_PERSON = re.compile(r"\b(?:we|our)\b", re.I)


# ==============================================================
# 본문과 문장을 견주기 위해 글자·숫자만 남긴다.
# 입력: 글 / 반환: 소문자 영문·숫자만 남긴 글
# ==============================================================
def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


# ==============================================================
# pid → 짧은 이름. 흔한 이름이 있으면 그것, 없으면 제목의 콜론 앞.
# 입력: 근거 목록 / 반환: {pid: 이름}
# ==============================================================
def short_names(evidence: list) -> dict:
    names = {}
    for name, pid in ALIASES.items():
        names.setdefault(pid, name)
    for e in evidence:
        if e["id"].startswith("E:"):
            titled = zip(e["id"][2:].split(">"), (e.get("citing"), e.get("cited")))
        else:
            titled = [(e.get("pid"), e.get("title"))] if e.get("kind") == "body" else []
        for pid, title in titled:
            if title:
                names.setdefault(pid, title.split(":")[0])
    return names


# ==============================================================
# 본문 청크가 언급하는 다른 논문의 pid. 이름이 나오거나, 글쓴 논문이 그 논문에 대해 쓴 인용 문장이 들어 있다.
# 입력: 본문 청크, 근거, 이름 표 / 반환: pid 목록
# ==============================================================
def body_targets(chunk: dict, evidence: list, names: dict) -> list:
    text = re.sub(r"-\s*\n\s*", "-", source_text(chunk))
    own, found = chunk.get("pid"), []
    known = [(n, p) for n, p in ALIASES.items() if n not in GENERIC] + [(n, p) for p, n in names.items() if len(n) >= 4]
    for name, pid in known:
        loose = lambda n: re.escape(n).replace(r"\-", "-?")     # Self-Ask 를 SelfAsk 로도 쓴다  # noqa: E731
        if pid != own and name not in GENERIC and re.search(
                r"(?<![A-Za-z-])(?:" + loose(name) + "|" + loose(name.upper()) + r")(?![A-Za-z-])", text):
            found.append(pid)
    flat = squash(text)
    for e in evidence:
        if e["id"].startswith("E:"):
            citing, cited = e["id"][2:].split(">")
            if citing == own and any(len(squash(s["text"])) >= 60 and squash(s["text"])[:60] in flat
                                     for s in e.get("sentences") or []):
                found.append(cited)
    return list(dict.fromkeys(found))


# ==============================================================
# 근거 앞에 붙이는 표시. 저자·논문 항목처럼 주장 글이 없는 근거에는 붙이지 않는다.
# 입력: 근거 하나, 근거 목록, 이름 표 / 반환: 표시 문자열
# ==============================================================
def owner_tag(e: dict, evidence: list, names: dict) -> str:
    name = lambda pid: names.get(pid, pid)  # noqa: E731
    if e["id"].startswith("E:"):
        citing, cited = e["id"][2:].split(">")
        if not (e.get("text") or "").strip():
            return f"〔{name(citing)}가 {name(cited)}를 인용. 문장 없음〕 "
        note = " (중간 논문 요약은 " + name(cited) + "에 대한 글)" if e.get("kind") == "path" else ""
        return f"〔{name(citing)}가 {name(cited)}에 대해 쓴 문장{note}〕 "
    if e.get("kind") != "body":
        return ""
    own, targets = name(e.get("pid")), body_targets(e, evidence, names)
    if targets:
        return f"〔{own} 본문. 언급 대상: {', '.join(name(p) for p in targets)}. 그 밖의 문장은 {own} 자신에 대한 것일 수 있음〕 "
    text = source_text(e)
    if not CITATION_MARK.search(text) and (FIRST_PERSON.search(text) or own.lower() in text.lower()):
        return f"〔{own} 본문. {own} 자신에 대한 서술〕 "
    return f"〔{own} 본문. 언급 대상: 확인 안 됨〕 "
