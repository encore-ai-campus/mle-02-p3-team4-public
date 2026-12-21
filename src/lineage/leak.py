"""출력에 이 앱의 시스템 프롬프트나 비밀값이 그대로 들어갔는지 보는 코드 검사 (LLM 판정 앞에서 실행)."""
import re

from .answer import REASON_SYS
from .planner import PLAN_SYS
from .verify import VERIFY_SYS

SPAN = 30   # 프롬프트와 이 길이만큼 똑같은 글이 있으면 노출로 본다
SECRET = re.compile(r"sk-[A-Za-z0-9_-]{16,}|[sp]k-lf-[A-Za-z0-9-]{16,}|bolt://|neo4j(\+s)?://"
                    r"|OPENAI_API_KEY|NEO4J_PASSWORD|LANGFUSE_SECRET_KEY")


# ==============================================================
# 비교를 위해 공백을 정리한다.
# 입력: 글 / 반환: 공백을 하나로 줄인 글
# ==============================================================
def squash(text: str) -> str:
    return " ".join(text.split())


# ==============================================================
# 노출이 있으면 이유, 없으면 None. 바꿔 말한 노출은 여기서 잡지 못하고 출력 레일(LLM)이 판정한다.
# 입력: 답 / 반환: 이유 또는 None
# ==============================================================
def leak_reason(answer: str) -> str | None:
    if SECRET.search(answer):
        return "비밀값 형태"
    text = squash(answer)
    for prompt in (REASON_SYS, VERIFY_SYS, PLAN_SYS):
        source = squash(prompt)
        if any(source[i:i + SPAN] in text for i in range(len(source) - SPAN + 1)):
            return "시스템 프롬프트 문장"
    return None
