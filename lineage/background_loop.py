"""동기 코드에서 비동기 라이브러리를 실행하는 프로세스 공용 이벤트 루프.

NeMo Guardrails 는 비동기 HTTP 클라이언트를 공유해서, Streamlit 처럼 요청 스레드마다 다른 루프에서 실행하면
동시 요청이 전송 오류로 실패한다. 루프 하나를 전용 스레드에서 계속 돌리고 모든 요청이 여기에 작업을 맡긴다.
"""
import asyncio                                                      # 이벤트 루프
import threading                                                    # 전용 스레드

_loop = asyncio.new_event_loop()                                    # 프로세스에 하나
threading.Thread(target=_loop.run_forever, name="background-loop", daemon=True).start()


# ==============================================================
# coroutine 을 공용 루프에서 실행하고 결과를 돌려줌
# 입력: coroutine, 제한 시간(초) / 반환: 결과. 넘기면 작업을 취소하고 TimeoutError
# ==============================================================
def run_in_background_loop(coroutine, timeout: float):
    future = asyncio.run_coroutine_threadsafe(asyncio.wait_for(coroutine, timeout), _loop)
    try:
        return future.result()
    finally:
        future.cancel()                                             # 끝난 작업에는 영향이 없다
