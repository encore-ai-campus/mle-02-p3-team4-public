"""인용 문장 → 관계 라벨 규칙 초벌 (어떤 논문 집합에도 쓰도록 일반화한 버전).
정밀도가 낮아(시드 검증에서 한계·차별화 후보 53개 중 17개만 맞음) 기준선·후보 추리기 용도로만 쓴다."""
import re

CUE = [("CRITIQUES", r"costly|expensive|limitation|suffer|fail|drawback|shortcoming|not designed|requires? (task-specific|manual|access)|cannot|struggle|less effective|inaccurate|non-essential|unnecessary|inappropriate|spurious"),
       ("CONTRASTS", r"unlike|in contrast|instead of|main difference|while (recent|prior) work|different from|differs"),
       ("OUTPERFORMS", r"outperform|better than|exceed|surpass"),
       ("COMPARES", r"compar|baseline|competitive with|underperform|\bvs\.?|SOTA|state of the art|state-of-the-art"),
       ("USES", r"\bwe use\b|we follow|following|based on|initiali[sz]e|we adopt|provided by|implemented|we rely|we employ|follows previous|follow (prior|previous)")]


# ==============================================================
# 논문의 별칭을 만든다.
# 입력: 제목, 저자 / 반환: 본문에서 이 논문을 부르는 표현 목록
# ==============================================================
def aliases(title, authors):
    out = []
    if authors:
        last = authors[0][0].split()[-1]
        if len(last) > 2:
            out.append(last)
    if title and ":" in title:
        head = title.split(":")[0].strip()
        if 2 <= len(head) <= 30:
            out.append(head)
    return out


# ==============================================================
# 규칙 단계. 기본은 R0(지금 규칙 그대로)이고, 켜야만 R1~R3을 쓴다.
#   R0  첫 저자 성(3글자 이상)·제목의 콜론 앞 부분·[12] 번호 (지금 규칙)
#   R1  R0 + 첫 저자의 2글자 성(Ke, Ho 등). 낱말 경계로만 찾는다
#   R2  R1 + 앞 세 저자 중 누구든 "성 (et al.|and|&) 연도" 표기. 연도는 논문 연도와 그 다음 해
#   R3  R2 + 제목 속 고유 이름(GPT-4, ColBERT, BM25 등). RAG·LLM 같은 흔한 약어는 뺀다
# 효과와 한계: docs/unclear_target_check_20261219.md (표본 60행 모의 계산, 사람 검수 전)
# ==============================================================
LEVELS = ("R0", "R1", "R2", "R3")
DEFAULT_LEVEL = "R0"
GENERIC_NAMES = frozenset({"RAG", "LLM", "LLMs", "QA", "NLP", "AI", "GPT", "BERT"})
NUMBER_CITE = re.compile(r"\[\d+(,\s*\d+)*\]")
TITLE_NAME = re.compile(r"\b[A-Za-z]*[A-Z][A-Za-z]*[A-Z0-9][A-Za-z0-9\-]*\b")                       # 대문자 둘 이상 또는 대문자+숫자


# ==============================================================
# 피인용 논문 정보를 규칙 입력 형태로 만든다.
# 입력: 제목, 저자([[이름, ID], ...] 또는 이름 목록), 연도 / 반환: {title, surnames, year}
# ==============================================================
def target_info(title, authors, year=None):
    names = [a[0] if isinstance(a, (list, tuple)) else a for a in (authors or [])]
    surnames = [n.split()[-1] for n in names if n and n.split()]
    try:
        year = int(year) if year else None
    except (TypeError, ValueError):
        year = None
    return {"title": title or "", "surnames": surnames, "year": year}


# ==============================================================
# 문장이 피인용 논문을 가리키는지 본다.
# 입력: 인용 문장, 별칭(aliases 결과), 피인용 정보(R1 이상에서 필요), 규칙 단계 / 반환: True/False
# ==============================================================
def mentions(context, alias_list, target=None, level=DEFAULT_LEVEL):
    if level not in LEVELS:
        raise ValueError(f"알 수 없는 규칙 단계 {level!r}. {', '.join(LEVELS)} 중 하나")
    if any(a in context for a in alias_list) or NUMBER_CITE.search(context):        # R0 (지금 규칙)
        return True
    if level == "R0":
        return False
    if target is None:
        raise ValueError(f"규칙 단계 {level} 에는 피인용 논문 정보(target_info)가 필요합니다")
    names = target["surnames"]
    if names and len(names[0]) == 2 and re.search(r"(?<![A-Za-z])" + re.escape(names[0]) + r"(?![A-Za-z])", context):   # R1
        return True
    if level == "R1":
        return False
    year = target["year"]
    if year:                                                                                            # R2
        years = f"{year}|{year + 1}"
        for s in names[:3]:
            if re.search(r"(?<![A-Za-z])" + re.escape(s) + r"(?: et al\.?| and [A-Z][\w\-]+| & [A-Z][\w\-]+)?,?\s*\(?(?:" + years + r")\b", context):
                return True
    if level == "R2":
        return False
    for w in TITLE_NAME.findall(target["title"]):                                                       # R3
        if w not in GENERIC_NAMES and len(w) >= 3 and re.search(r"(?<![A-Za-z0-9\-])" + re.escape(w) + r"(?![A-Za-z0-9\-])", context):
            return True
    return False


# ==============================================================
# 규칙으로 인용 라벨을 붙인다.
# 입력: 인용 문장, 별칭, 규칙 단계(기본 R0), 피인용 정보(R1 이상) / 반환: 라벨 목록
# ==============================================================
def label_edge(contexts, alias_list, level=DEFAULT_LEVEL, target=None):
    labs = []
    for c in contexts:
        if not mentions(c, alias_list, target, level):
            labs.append("UNCLEAR_TARGET")
            continue
        hit = [k for k, rx in CUE if re.search(rx, c, re.I)]
        labs += hit or ["BACKGROUND"]
    if not contexts:
        return ["NO_CONTEXT"]
    order = ["CRITIQUES", "CONTRASTS", "OUTPERFORMS", "COMPARES", "EXTENDS", "USES", "CITES_FINDING", "BACKGROUND", "UNCLEAR_TARGET"]
    return [k for k in order if k in labs]
