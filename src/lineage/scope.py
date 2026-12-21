"""화면에서 고를 예시 질문과 본문 범위를 읽는다."""
import json                                                         # 평가 문항 JSON 해석

from . import config                                                # 문항 파일 위치와 본문 범위


# ==============================================================
# 화면에서 선택할 예시 질문을 조회
# 입력: 개수 / 반환: [{id, question}]
# ==============================================================
def load_questions(limit: int = 20) -> list[dict]:
    path = config.ROOT / "data" / "hybrid_eval_v1.json"
    if not path.is_file():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))
    return items[:limit]


# ==============================================================
# 본문을 받고 적재할 논문 범위
# 입력: 없음 / 반환: pid 목록 (정하기 전에는 빈 목록)
# ==============================================================
def load_body_scope() -> list[str]:
    return list(config.BODY_SCOPE)
