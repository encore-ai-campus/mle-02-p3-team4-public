"""OpenAI 호출 (표준 라이브러리). 호출 수 제한은 두지 않고 사용량만 센다.
Langfuse 키가 .env에 있으면 호출마다 generation으로 추적한다(tracing.py, 없으면 꺼짐)."""
import json
import os
import urllib.error
import urllib.request

from . import config, tracing

USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
EMBED_USAGE = {"calls": 0, "tokens": 0}        # 평가 결과의 호출 수와 섞지 않는다
BASE_URL = "https://api.openai.com/v1"
TIMEOUT_SECONDS = 30            # 자동 재시도 없이 30초에 끊는다 (가이드 2.9)
FAILURES = 0                    # 실패한 요청 수. 평가 스크립트가 흔들린 결과를 저장하지 않는 데 쓴다


class ChatResponseError(ValueError):
    """채팅 응답이 요청한 JSON 객체 형식이 아니다."""


def _usage_count(usage, key):
    value = usage.get(key) if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else 0


# ==============================================================
# OpenAI API 요청 1회.
# 입력: API 경로, 요청 dict / 반환: 응답 dict. HTTP 오류는 RuntimeError, 연결 오류·시간 초과는 OSError
# ==============================================================
def _post(path: str, body: dict) -> dict:
    global FAILURES
    req = urllib.request.Request(f"{BASE_URL}/{path}", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}",
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        FAILURES += 1
        raise RuntimeError(f"OpenAI {e.code}: {e.read()[:300]!r}")
    except OSError:                                         # 연결 실패, 시간 초과
        FAILURES += 1
        raise


# ==============================================================
# 채팅 모델에 JSON 응답을 한 번 요청하고 사용량을 센다.
# 입력: 지시, 내용, 추적 이름, 모델 / 반환: 응답 JSON dict
# ==============================================================
def chat_json(system, user, _trace_name="chat_json", model=None):
    model = model or config.setting("OPENAI_CHAT_MODEL", config.CHAT_MODEL)
    body = {"model": model,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if os.environ.get("OPENAI_TEMPERATURE"):  # 평가 흔들림을 줄일 때만 설정 (기본은 모델 기본값)
        body["temperature"] = float(os.environ["OPENAI_TEMPERATURE"])
    if os.environ.get("OPENAI_REASONING_EFFORT"):            # 비용을 줄일 때만 설정
        body["reasoning_effort"] = os.environ["OPENAI_REASONING_EFFORT"]
    if os.environ.get("OPENAI_MAX_OUTPUT_TOKENS"):           # 호출 1회의 출력 상한
        body["max_completion_tokens"] = int(os.environ["OPENAI_MAX_OUTPUT_TOKENS"])
    global FAILURES
    with tracing.span(_trace_name, as_type="generation", model=model) as obs:
        try:
            d = _post("chat/completions", body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            USAGE["calls"] += 1
            FAILURES += 1
            raise ChatResponseError("채팅 응답이 JSON 객체 형식이 아닙니다.") from None
        USAGE["calls"] += 1
        used = d.get("usage") if isinstance(d, dict) else None
        prompt = _usage_count(used, "prompt_tokens")
        completion = _usage_count(used, "completion_tokens")
        USAGE["prompt_tokens"] += prompt
        USAGE["completion_tokens"] += completion
        if obs is not None:  # 응답 내용은 추적에 넣지 않는다.
            obs.update(usage_details={"input": prompt, "output": completion})
        try:
            choices = d.get("choices") if isinstance(d, dict) else None
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError
            message = choices[0].get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, str) or not content.strip():
                raise ValueError
            out = json.loads(content)
            if not isinstance(out, dict):
                raise ValueError
        except (ValueError, RecursionError):
            FAILURES += 1
            raise ChatResponseError("채팅 응답이 JSON 객체 형식이 아닙니다.") from None
        return out


# ==============================================================
# 텍스트 목록의 임베딩 (저장 벡터와 같은 모델).
# 입력: 글 목록 / 반환: 벡터 목록
# ==============================================================
def embed(texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), 500):
        model = config.setting("OPENAI_EMBED_MODEL", config.EMBEDDING_MODEL)
        with tracing.span("embedding", as_type="embedding", model=model) as obs:
            data = _post("embeddings", {"model": model, "input": texts[i:i + 500]})
            EMBED_USAGE["calls"] += 1
            EMBED_USAGE["tokens"] += (data.get("usage") or {}).get("prompt_tokens", 0)
            if obs is not None:
                obs.update(usage_details={"input": (data.get("usage") or {}).get("prompt_tokens", 0)},
                           metadata={"texts": len(texts[i:i + 500])})
        vectors += [x["embedding"] for x in sorted(data["data"], key=lambda x: x["index"])]
    if len(vectors) != len(texts) or any(len(v) != config.EMBEDDING_DIMENSION for v in vectors):
        raise ValueError("임베딩 개수나 차원이 올바르지 않습니다.")          # 저장 벡터와 다른 벡터로 검색하지 않는다
    return vectors
