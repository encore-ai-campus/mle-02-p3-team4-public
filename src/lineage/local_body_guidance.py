"""Conservative navigation hint, not a router or a PDF search."""
import re

_NAMED = re.compile(r"^(?:arXiv[: ]*)?[A-Za-z0-9][A-Za-z0-9.-]{0,39}(?: +[A-Za-z0-9][A-Za-z0-9.-]{0,39}){0,5}\s+논문(?:에서는|에서|은|는|의)\s*(.+)$", re.IGNORECASE)
_TOPIC = re.compile(r"청크|문맥\s*창|토큰|추출\s*비용|재현율|실험|정확도|데이터셋|손실\s*함수|임계값|학습률|표\s*\d+|섹션|절\s*\d+|본문|부록")
_ASK = re.compile(r"어떻|어떤|무엇|뭐|왜|얼마|몇\s*개|설명|알려|비교|보여|확인|찾아")
_OTHER = re.compile(r"[→←]|직접\s*인용|인용\s*(?:관계|방향|구절)|경로")
_CLAUSE = re.compile(r"[?!.;\n]+(?=\s|$)|(?:,\s*)?(?:그리고|또한)\s+")
_NON_PAPER = re.compile(r"날씨|기온|환율|주가|맛집")
_SCHOLARLY = re.compile(r"논문|연구|인용|데이터셋|실험|arxiv|→", re.IGNORECASE)
_MIXED = "논문 질문과 별개의 요청이 함께 있습니다. 인용 관계 또는 본문 질문만 따로 입력해 주세요."
_HINT = ("논문 본문 확인 요청으로 보입니다. 이 화면은 인용 경로만 보여 주며 "
         "PDF를 선택하거나 검색하지 않습니다. 논문 원문에서 해당 용어·절·표를 확인해 주세요.")


def body_guidance(question):
    """Recognize a narrow named-paper body question without opening any resource."""
    question = question.strip()
    clauses = [part for part in _CLAUSE.split(question) if part.strip()]
    if (len(clauses) > 1 and any(_SCHOLARLY.search(part) for part in clauses)
            and any(_NON_PAPER.search(part) and not _SCHOLARLY.search(part) for part in clauses)):
        return _MIXED
    match = _NAMED.fullmatch(question)
    if match and not _OTHER.search(question) and _TOPIC.search(match[1]) and _ASK.search(match[1]):
        return _HINT
    return None
