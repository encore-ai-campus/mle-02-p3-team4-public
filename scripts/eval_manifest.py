"""최종 평가와 이어하기의 평가 조건 식별자. 비밀값, DB 원문은 읽거나 저장하지 않는다."""
import hashlib
import json
import os
import re
from pathlib import Path

# 비밀값·URI·모든 환경변수의 덤프는 금지. 실행 동작에 영향을 주는 공개 설정만 기록.
PUBLIC_SETTINGS = (
    "OPENAI_CHAT_MODEL", "OPENAI_RERANK_MODEL", "OPENAI_EMBED_MODEL", "OPENAI_TEMPERATURE",
    "LINEAGE_RANKING", "LINEAGE_BODY", "LINEAGE_BODY_SEARCH", "LINEAGE_BODY_TRANSLATE", "LINEAGE_BODY_ANSWER_KO", "LINEAGE_HOP2_TRANSLATE",
    "LINEAGE_PLANNER", "LINEAGE_CONFLICT_CHECK", "LINEAGE_VERIFY_ALL",
)


CORPUS_REVISION_ENV = "LINEAGE_EVAL_CORPUS_REVISION"


def corpus_revision(env=None):
    """운영자가 확인하여 붙인 공개용 내부 버전 표기. DB 자체를 식별하지 않는다."""
    env = os.environ if env is None else env
    value = env.get(CORPUS_REVISION_ENV)
    if value is None or value == "":
        return None
    if not isinstance(value, str) or re.fullmatch(r"corpus-r[0-9]{1,8}(?:-[0-9]{1,4})?", value) is None:
        raise ValueError("LINEAGE_EVAL_CORPUS_REVISION은 corpus-r20261219-1 형식의 공개용 라벨만 허용합니다.")
    return value


def digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_manifest(root: Path, questions, runs: int, env=None) -> dict:
    env = os.environ if env is None else env
    revision = corpus_revision(env)
    # 코드·검색 및 평가 정책·의존성 변경 시 예전 결과와 섞지 않는다.
    files = [p for folder in ("lineage", "scripts", "guardrails_config")
             for p in (root / folder).rglob("*")
             if p.is_file() and p.suffix in (".py", ".yml", ".yaml", ".json", ".co")]
    files += [root / name for name in ("uv.lock", "pyproject.toml", "data/excluded_chunks.json")
              if (root / name).is_file()]
    codes = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    by_id = {q["id"]: digest(q) for q in questions}
    if len(by_id) != len(questions):
        raise ValueError("문항 ID 중복")
    manifest = {"schema": 1, "question_sha256": digest(questions), "questions": by_id,
            "source_sha256": digest(codes), "runs": runs,
            "settings": {key: env.get(key) or None for key in PUBLIC_SETTINGS}}
    if revision is not None:
        manifest["corpus_revision"] = revision
    return manifest


def require_comparable(main: dict, baseline: dict) -> None:
    """같은 코드, 설정, 반복수, 문항을 사용하는지 확인. DB 동일성은 별도 확인한다."""
    if not isinstance(main, dict) or not isinstance(baseline, dict):
        raise ValueError("평가 manifest가 없습니다. 최신 조건에서 새로 실행하세요.")
    a = corpus_revision({CORPUS_REVISION_ENV: main.get("corpus_revision")})
    b = corpus_revision({CORPUS_REVISION_ENV: baseline.get("corpus_revision")})
    if a != b:
        raise ValueError("하이브리드·벡터 비교 조건 불일치: corpus_revision")
    for key in ("schema", "source_sha256", "runs", "settings"):
        if main.get(key) != baseline.get(key):
            raise ValueError(f"하이브리드·벡터 비교 조건 불일치: {key}")
    if any(main.get("questions", {}).get(qid) != sha for qid, sha in baseline["questions"].items()):
        raise ValueError("하이브리드·벡터 비교 문항 또는 채점 기준 불일치")
