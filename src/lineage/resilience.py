"""시연 안정성: 일시적인 호출 실패는 다시 시도하고, 끝내 안 되면 저장된 시연 답을 보여 준다.

평가 스크립트(eval_multi 등)는 쓰지 않는다. 평가는 `llm.py` 의 '자동 재시도 없음' 규칙을 그대로 따라야 숫자가 흔들리지 않는다.
화면(streamlit_app.py)만 이 모듈로 질문 한 건을 감싼다.

- with_retries: 일시적 오류(연결·시간 초과·OpenAI 429/5xx·Guardrails 실행 실패·Neo4j 연결 끊김)만 다시 시도한다.
  시도 사이에 기다리고, 전체 예산 시간(budget)을 넘으면 더 시도하지 않는다. 잘못된 입력(ValueError)은 다시 시도하지 않는다.
- find_fallback: 질문이 시연 질문과 같으면 `data/demo_fallback.json` 의 저장 답을 돌려준다(저장 결과임을 화면에 밝혀야 한다).
"""
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FALLBACK_PATH = ROOT / "data" / "demo_fallback.json"

ATTEMPTS = 3                  # 처음 한 번 + 재시도 두 번
BACKOFF_SECONDS = 1.5         # 1.5초, 3초, ...
BUDGET_SECONDS = 75.0         # 이 시간이 지나면 다시 시도하지 않는다 (호출 1건은 llm.TIMEOUT_SECONDS 30초에서 끊긴다)

_TRANSIENT_HTTP = re.compile(r"^OpenAI (429|5\d\d):")


def is_transient(error: BaseException) -> bool:
    """다시 시도해 볼 만한 오류인가."""
    if isinstance(error, (ValueError, KeyError, TypeError)):
        return False
    if isinstance(error, OSError):                       # 연결 실패·시간 초과 (urllib 의 URLError·TimeoutError 포함)
        return True
    if isinstance(error, RuntimeError):
        text = str(error)
        return text == "guard_unavailable" or bool(_TRANSIENT_HTTP.match(text))
    try:                                                 # Neo4j 연결 끊김. 드라이버가 없어도 이 모듈은 쓸 수 있어야 한다
        from neo4j.exceptions import ServiceUnavailable, SessionExpired, TransientError
        return isinstance(error, (ServiceUnavailable, SessionExpired, TransientError))
    except ImportError:
        return False


def with_retries(fn, *, attempts: int = ATTEMPTS, backoff: float = BACKOFF_SECONDS, budget: float = BUDGET_SECONDS,
                 sleep=time.sleep, clock=time.monotonic, on_retry=None):
    """fn() 을 부른다. 일시적 오류면 기다렸다 다시. 마지막 오류는 그대로 올린다."""
    started = clock()
    for n in range(1, attempts + 1):
        try:
            return fn()
        except Exception as error:                       # noqa: BLE001 - 아래에서 종류를 가려 다시 올린다
            wait = backoff * n
            last = n == attempts or not is_transient(error) or clock() - started + wait > budget
            if last:
                raise
            if on_retry:
                on_retry(n, error)
            sleep(wait)


def _norm(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


# ==============================================================
# 저장 시연 파일을 읽고, 화면에서 사용할 형식인지 확인한다.
# 입력: 파일 경로 / 반환: 시연 결과 목록, 읽기·형식 오류면 빈 목록
# ==============================================================
def load_fallback(path: Path = FALLBACK_PATH) -> list:
    try:
        items = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(items, list):
        return []
    for item in items:
        if (not isinstance(item, dict)
                or not isinstance(item.get("question"), str) or not item["question"].strip()
                or not isinstance(item.get("status"), str) or not item["status"].strip()
                or not isinstance(item.get("answer"), str)
                or not isinstance(item.get("paths", []), list)
                or any(not isinstance(part, str) for part in item.get("paths", []))):
            return []
    return items


def find_fallback(question: str, items: list | None = None) -> dict | None:
    """시연 질문과 (공백·대소문자를 무시하고) 같은 질문의 저장 답. 없으면 None. 비슷한 질문은 맞추지 않는다."""
    key = _norm(question)
    if not key:
        return None
    for item in load_fallback() if items is None else items:
        if _norm(item.get("question")) == key:
            return item
    return None


def demo_questions(items: list | None = None) -> list:
    """저장 답이 있는 질문 목록 (화면 안내용)."""
    return [i["question"] for i in (load_fallback() if items is None else items)]
