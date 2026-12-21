"""바인드 값을 결합한 Cypher 와 실행 결과를 파일에 남긴다 (lite 의 쿼리 로그 형식).

요청마다 REQUEST START ~ REQUEST END 블록, 쿼리마다 QUERY / RESULT(실패는 FAILED) 줄을 쓴다.
결합한 Cypher 는 로그 전용이며 실제 실행은 항상 파라미터 바인딩이다.
파일에는 질문 벡터와 검색어가 그대로 남으므로 공유하지 않는다 (logs/ 는 Git 제외).
"""
import logging                                                      # 파일 handler 와 기록 실패 경고
import re                                                           # 파라미터 위치와 민감 정보 모양
import uuid                                                         # 요청 식별자
from contextlib import contextmanager                               # 요청·쿼리 구간
from contextvars import ContextVar                                  # 실행 흐름별 현재 요청
from datetime import datetime                                       # 실행 일시
from logging.handlers import RotatingFileHandler                    # 크기 기준 회전
from time import perf_counter                                       # 실행 시간

from .config import QUERY_LOG_PATH                                  # 로그 파일 경로

MARK = "//"                                                         # Cypher 주석 기호
RULE = "=" * 72                                                     # 블록 구분선
SENSITIVE = ("password", "secret", "api_key", "authorization", "private_key", "bearer ")
current_request: ContextVar = ContextVar("lineage_request", default=None)  # 현재 요청 {id, count, started, status, steps}
logger = logging.getLogger(__name__)                                # 기록 실패를 알리는 로거
file_logger = logging.getLogger(f"{__name__}.file")                 # 파일 전용 로거
file_logger.setLevel(logging.INFO)
file_logger.propagate = False                                       # 긴 벡터가 터미널에 나오지 않게 차단


# ==============================================================
# 파일에 이어 씀
# 입력: 줄 목록 / 반환: 없음. 기록에 실패해도 검색은 계속한다.
# ==============================================================
def write(lines: list) -> None:
    try:
        if not file_logger.handlers:
            QUERY_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            file_logger.addHandler(RotatingFileHandler(QUERY_LOG_PATH, maxBytes=10 * 1024 * 1024,
                                                       backupCount=5, encoding="utf-8"))
        file_logger.info("%s", "\n".join(lines) + "\n")
    except Exception as error:
        logger.warning("쿼리 파일 로그 기록 실패: %s", type(error).__name__)


# ==============================================================
# 값을 Cypher 리터럴로 바꿈 (로그 전용)
# 입력: None·bool·숫자·문자열·list·dict / 반환: 리터럴 문자열
# ==============================================================
def cypher_literal(value) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(cypher_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"`{key}`: {cypher_literal(item)}" for key, item in value.items()) + "}"
    escapes = {"\\": "\\\\", "'": "\\'", "\n": "\\n", "\r": "\\r", "\t": "\\t"}
    return "'" + "".join(escapes.get(char, char) for char in str(value)) + "'"


# ==============================================================
# $name 자리에 값을 넣은 로그용 Cypher
# 입력: 원문, 바인드 dict / 반환: 로그 본문. 문자열·주석 안의 $ 는 그대로 둔다.
# ==============================================================
def render_cypher(query: str, params: dict) -> str:
    pattern = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:``|[^`])*`|//[^\n]*|\$(\w+)""")
    return pattern.sub(lambda m: cypher_literal(params[m[1]]) if m[1] and m[1] in params else m[0], query.strip())


# ==============================================================
# 파일 로그의 한 블록을 만든다.
# 입력: 제목, 항목 / 반환: 로그 줄 목록
# ==============================================================
def block(title: str, fields: dict) -> list:
    return [f"{MARK} {RULE}", f"{MARK} {title}", f"{MARK} TIME : {datetime.now():%Y-%m-%d %H:%M:%S}",
            *[f"{MARK} {key} : {value}" for key, value in fields.items()], f"{MARK} {RULE}"]


# ==============================================================
# 요청 한 건의 REQUEST START/END 를 기록
# 입력: 질문 / 반환: 요청 dict. 예외 메시지는 비밀값이 섞일 수 있어 종류만 적는다.
# ==============================================================
@contextmanager
def request(question: str):
    item = {"id": uuid.uuid4().hex[:12], "count": 0, "started": perf_counter(), "status": None, "steps": [], "stage": "start"}
    token = current_request.set(item)
    shown = " ".join(question.split())[:200]
    if any(word in shown.lower() for word in SENSITIVE) or re.search(r"sk-[A-Za-z0-9_-]{16,}", shown):
        shown = "<OMITTED: possible sensitive content>"
    write(block("REQUEST START", {"REQUEST_ID": item["id"], "QUESTION": shown}))
    error_type = None
    try:
        yield item
    except Exception as error:
        error_type = type(error).__name__
        logger.error("실행 실패: stage=%s type=%s request_id=%s", item["stage"], error_type, item["id"])   # 예외 문장은 남기지 않는다
        raise
    finally:
        write(block("REQUEST END", {"REQUEST_ID": item["id"], "STATUS": error_type or item["status"],
                                    **({"FAILED_STAGE": item["stage"]} if error_type else {}),
                                    "QUERY_COUNT": item["count"],
                                    "TOTAL_ELAPSED": f"{perf_counter() - item['started']:.3f}s",
                                    "TRAJECTORY": " | ".join(item["steps"])}))
        current_request.reset(token)


# ==============================================================
# 실패 로그에 남길 현재 단계를 기록
# 입력: 단계 이름 / 반환: 없음. 요청 밖이면 아무것도 하지 않는다.
# ==============================================================
def set_stage(name: str) -> None:
    item = current_request.get()
    if item is not None:
        item["stage"] = name


# ==============================================================
# 쿼리 실행 구간을 감싸 성공·실패와 소요 시간을 기록
# 입력: 단계 이름, 원문, 바인드 dict / 반환: 결과 건수를 담을 dict. 요청 밖의 쿼리는 기록하지 않는다.
# ==============================================================
@contextmanager
def record_query(stage: str, query: str, params: dict):
    entry, started, error_type = {"rows": None}, perf_counter(), None
    try:
        yield entry
    except Exception as error:
        error_type = type(error).__name__
        raise
    finally:
        item = current_request.get()
        if item is not None:
            item["count"] += 1
            suffix = f"SEQ={item['count']} REQUEST_ID={item['id']}"
            result = f"FAILED [{stage}]: {error_type}" if error_type else f"RESULT [{stage}] rows={entry['rows']}"
            write([f"{MARK} {datetime.now():%Y-%m-%d %H:%M:%S} QUERY [{stage}] {suffix}", render_cypher(query, params), ";",
                   f"{MARK} {result} elapsed_ms={(perf_counter() - started) * 1000:.1f} {suffix}"])
