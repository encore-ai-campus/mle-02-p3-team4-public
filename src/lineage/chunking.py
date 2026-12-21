"""본문 정제, 섹션 나누기, 청킹 규칙 (논문 → 페이지 → 청크).

- 쪽마다 뽑은 글에서 줄 끝 하이픈을 잇고 공백을 하나로 줄인다. 전체 본문은 쪽 글을 줄바꿈으로 이은 것이다.
- 섹션 제목 줄(Abstract, Introduction, Method, Experiments, Limitations, References 등)로 구간을 나눈다.
  알아보지 못한 제목의 글은 앞 섹션에 속한다.
- 청크는 한 쪽 안, 한 섹션 안에서 CHUNK_SIZE자씩, CHUNK_OVERLAP자 겹쳐 자른다 (문서 → 페이지 → 청크).
  쪽을 넘지 않고, 청크 번호는 쪽마다 0부터 센다.
- References와 Appendix는 청크를 만들지 않아 검색에서 빠진다. 둘 중 하나가 시작되면 뒤의 제목은 보지 않는다
  (부록 안의 'Datasets' 같은 소제목이 본문으로 되살아나지 않게).
- MIN_CHUNK자보다 짧은 조각은 버린다.
"""
import json                                                                                                     # 제외 목록 읽기
import re                                                                                                       # 섹션 제목·하이픈 처리

from .config import CHUNK_OVERLAP, CHUNK_SIZE, EXCLUDED_CHUNKS_PATH, MIN_CHUNK                                   # 청크 기준

EXCLUDED = ("References", "Appendix")                                                                          # 청크를 만들지 않는 섹션
SECTIONS = (("Abstract", r"abstract"), ("Introduction", r"introduction"),                                       # 섹션 이름과 제목 모양
            ("Related Work", r"related works?|background( and related works?)?|preliminaries"),
            ("Method", r"(our )?(methods?|methodology|approach|model|framework|architecture)"),
            ("Experiments", r"experiments?( and results| setup| settings?)?|experimental (setup|settings?|results)"
                            r"|evaluation|results( and (discussion|analysis))?|datasets?"),
            ("Discussion", r"discussions?|(error )?analysis"),
            ("Limitations", r"limitations?( and (future work|broader impact|discussion))?|(discussion and )?limitations?"),
            ("Conclusion", r"conclusions?( and (future work|limitations?|discussion))?"),
            ("References", r"r\s?eferences|bibliography"),
            ("Appendix", r"(a\.? )?appendi(x|ces)( [a-z])?|supplementary materials?"))
HEADINGS = [(name, re.compile(rf"^\s*(\d+(\.\d+)*\.?\s+|[IVX]+\.\s+)?({pattern})\s*[.:]?\s*$", re.I))           # 번호가 붙은 제목까지 인식
            for name, pattern in SECTIONS]


# ==============================================================
# 줄 끝 하이픈을 잇고 공백을 하나로 정리
# 입력: 뽑은 글 / 반환: 정리한 글
# ==============================================================
def tidy(text: str) -> str:
    text = (text or "").encode("utf-8", "ignore").decode().replace("\x00", "")                                  # 저장할 수 없는 문자 제거
    text = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", text)                                                       # 줄 끝에서 나뉜 낱말 잇기
    return " ".join(text.split())


# ==============================================================
# 섹션 제목 줄인지 확인
# 입력: 한 줄 / 반환: 섹션 이름, 제목이 아니면 None
# ==============================================================
def heading(line: str) -> str | None:
    if len(line) > 60:                                                                                          # 긴 줄은 제목이 아님
        return None
    found = next((name for name, pattern in HEADINGS if pattern.match(line)), None)                             # 처음 맞는 섹션
    if found == "Appendix" and line.rstrip().endswith("."):                                                     # 줄바꿈된 문장 끝 'Appendix C.'는 제목이 아님
        return None
    return found


# ==============================================================
# 쪽 글 목록을 전체 본문으로 잇고 쪽과 섹션의 위치를 기록
# 입력: pages / 반환: (본문, 쪽 목록, 섹션 구간)
# ==============================================================
def document(pages: list[str]) -> tuple[str, list, list]:
    """(전체 본문, 쪽 [(번호, 시작, 끝)], 섹션 구간 [(이름, 시작, 끝)])."""
    body, spans, sections = "", [], [["Front", 0, 0]]                                                           # 전체 본문, 쪽 위치, 섹션 구간
    for n, raw in enumerate(pages, 1):                                                                          # 1쪽부터 처리
        parts, lines = [], []                       # parts: (이 앞에서 시작하는 섹션, 글)
        name = None
        for line in (raw or "").split("\n"):
            found = None if (name or sections[-1][0]) in EXCLUDED else heading(line)                            # 제외 구간이 시작되면 제목을 더 보지 않음
            # 앞 20% 쪽의 'References'·'Appendix' 줄은 목차로 본다
            if found in EXCLUDED and n <= len(pages) * 0.2:
                found = None
            if found:
                parts.append((name, tidy("\n".join(lines))))                                                    # 제목 앞까지의 글을 이전 섹션으로
                name, lines = found, []
            lines.append(line)
        parts.append((name, tidy("\n".join(lines))))
        page_start = len(body) + (1 if body else 0)                                                             # 이 쪽의 본문 시작 위치
        for name, text in parts:
            if not text:
                continue
            start = len(body) + (1 if body else 0)                                                              # 이 글의 본문 시작 위치
            body += ("\n" if body else "") + text
            if name and name != sections[-1][0]:                                                                # 섹션이 바뀌면 구간을 닫고 새로 연다
                sections[-1][2] = start
                sections.append([name, start, start])
        if len(body) >= page_start:
            spans.append((n, page_start, len(body)))                                                            # 글이 있는 쪽만 기록
    sections[-1][2] = len(body)
    return body, spans, [(name, a, b) for name, a, b in sections if b > a]


# ==============================================================
# 글을 겹치게 자를 위치를 계산
# 입력: 글, 크기, 겹침 / 반환: [(시작, 끝)]
# ==============================================================
def split(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[tuple[int, int]]:
    """(시작, 끝) 위치 목록. 가능하면 문장 끝에서 끊고, 낱말 중간에서 시작하지 않는다."""
    spans, start = [], 0                                                                                        # 결과 위치와 현재 시작
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            stop = text.rfind(". ", start + size // 2, end)                                                     # 청크 뒷절반의 마지막 문장 끝
            if stop > 0:
                end = stop + 1
        spans.append((start, end))
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)                                                                   # 겹침만큼 뒤로, 최소 한 글자 전진
        space = text.find(" ", start, end)                                                                      # 낱말 중간에서 시작하지 않게
        start = space + 1 if space > 0 else start
    return spans


# ==============================================================
# 논문 한 편의 청크를 생성 (References·Appendix 제외)
# 입력: pages / 반환: (본문, 쪽 목록, 청크 목록)
# ==============================================================
def chunk(pages: list[str]) -> tuple[str, list, list]:
    """(전체 본문, 쪽 목록, 청크 목록). 청크는 page, chunk_no, section, start, end, text. 위치는 전체 본문 기준."""
    body, spans, sections = document(pages)                                                                     # 본문을 잇고 위치 계산
    chunks = []
    for page, page_start, page_end in spans:
        number = 0                                                                                              # 쪽 안 청크 번호
        for name, a, b in sections:
            low, high = max(a, page_start), min(b, page_end)                                                    # 이 쪽에 있는 섹션 구간
            if name in EXCLUDED or high <= low:                                                                 # 참고문헌·부록은 검색에서 제외
                continue
            for start, end in split(body[low:high]):
                text = body[low + start:low + end].strip()
                if len(text) >= MIN_CHUNK:                                                                      # 너무 짧은 조각은 버림
                    chunks.append({"page": page, "chunk_no": number, "section": name,
                                   "start": low + start, "end": low + end, "text": text})
                    number += 1
    return body, spans, chunks


# ==============================================================
# 확정 제외 청크 ID와 이유를 읽는다 (data/excluded_chunks.json)
# 입력: 파일 경로 / 반환: {청크 ID: 이유}. 파일이 없으면 빈 dict
# ==============================================================
def listed_exclusions(path=EXCLUDED_CHUNKS_PATH) -> dict[str, str]:
    if not path.exists():
        return {}
    return {c["chunk_id"]: c["reason"] for c in json.loads(path.read_text(encoding="utf-8"))["chunks"]}


# ==============================================================
# 청킹 결과에서 제외 목록의 청크를 뺀다. 남은 청크의 번호는 그대로 둔다
# 입력: pid, chunk() 결과의 청크 목록, 제외 {ID: 이유} / 반환: 남은 청크 목록
# ==============================================================
def drop_listed(pid: str, found: list, skip: dict) -> list:
    return [c for c in found if f"{pid}#p{c['page']}#c{c['chunk_no']}" not in skip]
