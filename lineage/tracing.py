"""Langfuse 실행 추적: 요청 한 건을 하나의 Trace 로 남기고 원문 전송을 제한한다 (lite 의 tracing.py 방식).

    paper-lineage-graphrag (요청)
    ├ input_check                    guardrails.py
    ├ paper_lineage_qa               workflow.run
    │ ├ supervisor                   감독 판단
    │ ├ retriever ─ entity_linking, embedding, vector_context, body_evidence(chunk_search·RRF), rerank
    │ ├ planner / reasoner / verification
    │ └ (LLM 호출은 generation 으로 모델·토큰 기록)
    └ output_check

.env 에 LANGFUSE_PUBLIC_KEY·LANGFUSE_SECRET_KEY 가 없으면 아무 일도 하지 않는다.
단계에는 건수·ID·판정만 metadata 로 남긴다. 질문·답변 원문은 TRACE_CAPTURE_TEXT 를 켠 경우 요청 span 에만 남기며,
프롬프트·인용 문장·본문·벡터는 항상 제거한다 (Semantic Scholar 문장은 재배포할 수 없다).
"""
import functools                                                    # 원래 함수 서명 유지
import inspect                                                      # 인자 이름
import logging                                                      # 추적 설정 문제 기록
import os                                                           # 접속 설정
import re                                                           # 민감 정보 모양 확인
from contextlib import contextmanager                               # span 구간

logger = logging.getLogger(__name__)                                # 추적 문제를 알리는 로거
TRACE_NAME = "paper-lineage-graphrag"                               # 요청 Trace 이름
_client = None                                                      # 한 번 만든 Langfuse client


# ==============================================================
# Langfuse 키가 있고 끄지 않았는가.
# 입력: 없음 / 반환: bool
# ==============================================================
def enabled() -> bool:
    return (bool(os.environ.get("LANGFUSE_PUBLIC_KEY")) and bool(os.environ.get("LANGFUSE_SECRET_KEY"))
            and os.environ.get("LANGFUSE_TRACING_ENABLED", "true").lower() not in ("0", "false", "no", "off"))


# ==============================================================
# 평가·시연에서만 원문을 보낸다 (.env 의 TRACE_CAPTURE_TEXT).
# 입력: 없음 / 반환: bool
# ==============================================================
def capture_text() -> bool:
    return os.environ.get("TRACE_CAPTURE_TEXT", "").lower() in ("1", "true", "yes", "on")


# ==============================================================
# 전송 직전에 모든 span 에서 입력·출력 원문과 예외 문장을 제거
# 입력: params.spans / 반환: span 별 수정 내용. 이 함수가 실패하면 SDK 는 묶음을 보내지 않는다.
# ==============================================================
def mask_spans(*, params):
    from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
    patches = {}
    for identifier, span in params.spans.items():
        keep_text = capture_text() and span.name == TRACE_NAME      # 원문을 남길 수 있는 span
        drop = [key for key in span.attributes if key.endswith((".input", ".output")) and not keep_text]
        change = {}
        message = span.attributes.get("langfuse.observation.status_message")
        if isinstance(message, str) and message and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]{0,79}", message):
            change["langfuse.observation.status_message"] = "error"  # 예외 종류가 아닌 문장은 버림
        if drop or change:
            patches[identifier] = OtelSpanPatch(delete_attributes=drop, set_attributes=change)
    return MaskOtelSpansResult(span_patches=patches)


# ==============================================================
# client 를 한 번만 만든다.
# 입력: 없음 / 반환: Langfuse client 또는 None
# ==============================================================
def _get_client():
    global _client
    if _client is None and enabled():
        try:
            from langfuse import Langfuse, get_client
            Langfuse(mask_otel_spans=mask_spans, timeout=10)
            _client = get_client()
        except Exception as error:
            logger.warning("Langfuse 초기화 실패, 추적 없이 실행: %s", type(error).__name__)
            _client = False
    return _client or None


# ==============================================================
# 단계 하나를 Observation 으로 기록
# 입력: 이름, 종류, update 에 넘길 값(model, metadata 등) / 반환: observation (추적이 꺼지면 None)
# SDK 는 예외 문장 전체를 보내므로 종류만 기록하고 예외는 밖에서 다시 던진다.
# ==============================================================
@contextmanager
def span(name, as_type="span", **attrs):
    client = _get_client()
    if not client:
        yield None
        return
    failure = None
    with client.start_as_current_observation(name=name, as_type=as_type, **attrs) as obs:
        try:
            yield obs
        except Exception as error:
            failure = error
            obs.update(level="ERROR", status_message=type(error).__name__)
    if failure is not None:
        raise failure


# ==============================================================
# 결과에서 Trace 에 남길 요약 (건수·ID·판정만, 글은 남기지 않음)
# 입력: 함수 반환값 / 반환: metadata dict
# ==============================================================
def summarize(result) -> dict:
    if isinstance(result, list) and result and all(isinstance(item, dict) for item in result):
        ids = [item.get("id") or item.get("chunk_id") or item.get("pid") or item.get("cited_id") for item in result]
        return {"result_count": len(result), "ids": [i for i in ids if i][:50]}
    if isinstance(result, list):
        return {"result_count": len(result)}
    if isinstance(result, tuple) and result and isinstance(result[0], bool):
        return {"passed": result[0]}                               # Guardrails 판정
    if isinstance(result, dict):
        info = {key: result[key] for key in ("status", "next", "attempts", "route", "ranking") if result.get(key)}
        if result.get("check"):
            info["check_ok"] = result["check"].get("ok")
        if result.get("decisions"):
            info["decision"] = result["decisions"][-1]
        if isinstance(result.get("evidence"), list):
            info["evidence_count"] = len(result["evidence"])
        return info
    return {}


# ==============================================================
# 함수 실행을 Observation 으로 기록하는 decorator
# 입력: 이름, 종류 / 반환: 원래 함수와 같은 입력·반환을 가진 함수
# ==============================================================
def traced(name: str, as_type: str = "span"):
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def run(*args, **kwargs):
            with span(name, as_type=as_type) as obs:
                result = function(*args, **kwargs)
                if obs is not None:
                    info = {key: value for key, value in signature.bind(*args, **kwargs).arguments.items()
                            if type(value) is int}                  # 정수 인자만 기록
                    obs.update(metadata={**info, **summarize(result)})
            return result
        return run
    return decorate


# ==============================================================
# 요청 span 에 넣을 글. 설정을 켜지 않았거나 비밀값처럼 보이면 남기지 않는다.
# 입력: 원문 / 반환: 보낼 글
# ==============================================================
def text(value: str) -> str:
    if not capture_text():
        return f"<{len(value or '')}자 생략>"
    if re.search(r"sk-[A-Za-z0-9_-]{16,}|[A-Za-z0-9+/=_-]{32,}|password|secret|bearer ", value or "", re.IGNORECASE):
        return "<OMITTED: possible sensitive content>"
    return value


# ==============================================================
# 현재 Trace ID. 추적이 꺼져 있으면 None.
# 입력: 없음 / 반환: Trace ID 또는 None
# ==============================================================
def trace_id() -> str | None:
    client = _get_client()
    return client.get_current_trace_id() if client else None


# ==============================================================
# Trace 화면 주소. 추적이 꺼졌거나 주소를 만들지 못하면 None (화면은 계속 보여 준다).
# 입력: Trace ID / 반환: URL 또는 None
# ==============================================================
def trace_url(value: str) -> str | None:
    client = _get_client()
    try:
        return client.get_trace_url(trace_id=value) if client else None
    except Exception:
        return None


# ==============================================================
# 쌓인 추적 자료를 보낸다.
# 입력: 없음 / 반환: 없음
# ==============================================================
def flush() -> None:
    client = _get_client()
    if client:
        client.flush()
