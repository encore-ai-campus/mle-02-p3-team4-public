"""저장된 최종 헤드라인 결과 36문항을 실행별로 집계한다. API·DB·파일 쓰기 없음."""
import json
from pathlib import Path

from eval_diagnostics import summarize_run
from eval_manifest import build_manifest, require_comparable

ROOT = Path(__file__).resolve().parents[1]
SETS = (("check2", "check_v2.json"), ("extra", "eval_extra_v1.json"), ("insufficient", "insufficient_v1.json"))


def report(root=ROOT):
    qs, by_run, base = [], None, None
    for name, question_file in SETS:
        questions = json.loads((root / "data" / question_file).read_text(encoding="utf-8"))
        result = json.loads((root / "data" / f"eval_final_{name}.json").read_text(encoding="utf-8"))
        manifest = result.get("manifest")
        if not isinstance(manifest, dict):
            raise ValueError(f"{name}: 최신 평가 manifest가 없습니다.")
        current = build_manifest(root, questions, manifest["runs"], manifest["settings"])
        if current != manifest:
            raise ValueError(f"{name}: 평가 후 문항·코드·설정 변경")
        if base is None:
            base = manifest
            by_run = [[] for _ in result["runs"]]
        else:
            require_comparable({**base, "questions": current["questions"]}, current)
        if len(result["runs"]) != 2 or len(by_run) != 2:
            raise ValueError("헤드라인은 각 세트 2회 결과가 필요합니다.")
        for i, run in enumerate(result["runs"]):
            summarize_run(questions, run["rows"])  # 세트별 일대일 검증
            by_run[i].extend(run["rows"])
        qs.extend(questions)
    if len(qs) != 36 or sum(q["expected_status"] == "WITHHELD" for q in qs) != 12:
        raise ValueError("고정 헤드라인 36문항(보류 12)과 일치하지 않습니다.")
    return {"n": len(qs), "runs": [summarize_run(qs, rows) for rows in by_run],
            "note": "키워드·상태 기반 자동 지표. 의미 정확성과 인용 라벨 정확성은 별도 사람 검수 필요."}


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
