"""필수 표현 5문항을 고치면 저장된 답의 채점이 어떻게 바뀌는지 비교한다. 문항 파일은 바꾸지 않는다(읽기 전용, API·DB 없음).

각 문항에 대해 세 가지 채점을 같은 저장 답에 적용한다.
  현재   : 수정 전 answer_must (data/backup_20261219/*.before_keyword_fix.json, 부분 문자열). 열 이름만 '현재'이고 뜻은 수정 전
  경계   : 같은 answer_must 에 word_boundary=true 만 켠 것 (grading.py 의 선택 옵션)
  표기   : answer_must 를 좁힌 안 (아래 PROPOSALS)
저장된 답 = data/eval_*.json 의 runs[*].rows 중 status 가 answered 인 행. 결과는 docs/eval_keyword_fix_comparison.md.

실행: uv run python scripts/compare_keyword_fix.py [--write]     (--write 가 없으면 화면에만 출력)
"""
import argparse
import copy
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from grading import answer_ok  # noqa: E402

QUESTION_FILES = ("hybrid_eval_v1", "hybrid_eval_v2_2hop_extra", "heldout_v1", "check_v2", "eval_extra_v1", "out_of_scope_v0")

# 문항 id -> 좁힌 answer_must 안 (제안일 뿐, 문항 파일에는 쓰지 않는다)
PROPOSALS = {
    "H1-14": [["RMSNorm"]],
    "H1-18": [["AmbigQA", "Sewon Min", "Min et al"]],
    "H2-H07": [["OPT"]],                                                  # 표기는 같고 경계 규칙으로만 좁힌다
    "H2-20": [["Retrieval Augmentation Reduces Hallucination", "Shuster"], ["RAG", "Retrieval-Augmented Generation"]],   # 표기는 같고 경계 규칙만
    "H2-25": [["ReAct"], ["Chain-of-Thought", "Chain of Thought", "CoT"]],                                            # 표기는 같고 경계 규칙만
}


BACKUP = ROOT / "data" / "backup_20261219"


def load_questions(ids, original: bool = True) -> dict:
    """수정 전 문항(백업이 있으면 백업, 없으면 현재 파일). 2026-12-19 에 5문항을 PROPOSALS 대로 고쳤으므로 '현재' 열은 수정 전이다."""
    out = {}
    for name in QUESTION_FILES:
        path = BACKUP / f"{name}.before_keyword_fix.json"
        if not (original and path.exists()):
            path = ROOT / "data" / f"{name}.json"
        for q in json.loads(path.read_text(encoding="utf-8")):
            if q["id"] in ids:
                out.setdefault(q["id"], q)
    return out


def stored_answers(ids, data_dir: Path = ROOT / "data") -> dict:
    """{문항 id: [(파일, 실행 번호, 답)...]} answered 인 저장 답만. 한 파일 안의 같은 답이 겹치지 않게 (파일, 실행)로 구분한다."""
    found = {i: [] for i in ids}
    for f in sorted(glob.glob(str(data_dir / "eval_*.json"))):
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except ValueError:
            continue
        for ri, run in enumerate(d.get("runs", []) if isinstance(d, dict) else []):
            for row in run.get("rows", []):
                if row.get("id") in found and row.get("status") == "answered" and row.get("answer"):
                    found[row["id"]].append((Path(f).name, ri, row["answer"]))
    return found


def variants(q: dict) -> dict:
    boundary = copy.deepcopy(q)
    boundary["word_boundary"] = True
    narrowed = copy.deepcopy(q)
    narrowed["answer_must"] = PROPOSALS[q["id"]]
    narrowed["word_boundary"] = True
    return {"현재": q, "경계만": boundary, "표기+경계": narrowed}


def compare(questions: dict, answers: dict) -> list:
    rows = []
    for qid, q in questions.items():
        vs = variants(q)
        recs = answers.get(qid, [])
        res = {name: [answer_ok(v, a) for _, _, a in recs] for name, v in vs.items()}
        flips = [(recs[i][0], recs[i][1], recs[i][2]) for i in range(len(recs)) if res["현재"][i] and not res["표기+경계"][i]]
        rows.append({"id": qid, "n": len(recs), "pass": {k: sum(v) for k, v in res.items()}, "flips": flips})
    return rows


def render(rows: list, questions: dict) -> str:
    out = ["# 필수 표현 5문항: 고치면 어떻게 되나 (비교표, 2026-12-19)", "",
           "**12-19에 이 5문항의 `answer_must`(와 `word_boundary`)를 이 표의 '표기+경계' 안대로 고쳤다. `gold`는 그대로.** 수정 전 문항은 `data/backup_20261219/*.before_keyword_fix.json`에 있다. 저장된 평가 결과의 answered 답에 세 가지 채점을 적용한 비교다"
           "(`scripts/compare_keyword_fix.py`, API·DB 호출 없음). 같은 문항이 여러 결과 파일에 있어 행 수는 *실행 횟수*다(서로 다른 질문 수가 아님).", "",
           "- **현재(=수정 전):** 12-19 수정 전 `answer_must`(백업 파일), 부분 문자열 비교",
           "- **경계만:** 같은 `answer_must` + `word_boundary: true` (코드에 있는 선택 옵션, 문항 수정 없음)",
           "- **표기+경계:** `answer_must`를 아래 안으로 좁히고 `word_boundary: true`", "",
           "| 문항 | 저장된 answered 답 | 현재 통과 | 경계만 통과 | 표기+경계 통과 | 현재→표기+경계에서 탈락 |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        out.append(f"| {r['id']} | {r['n']} | {r['pass']['현재']} | {r['pass']['경계만']} | {r['pass']['표기+경계']} | {len(r['flips'])} |")
    out += ["", "## 제안한 `answer_must`", "", "| 문항 | 수정 전 | 수정 후(지금 문항 파일) |", "|---|---|---|"]
    for qid, q in questions.items():
        out.append(f"| {qid} | `{json.dumps(q['answer_must'], ensure_ascii=False)}` | `{json.dumps(PROPOSALS[qid], ensure_ascii=False)}` + `word_boundary` |")
    out += ["", "## 탈락한 저장 답", ""]
    any_flip = False
    for r in rows:
        for fname, ri, ans in r["flips"]:
            any_flip = True
            out.append(f"- **{r['id']}** `{fname}` 실행 {ri + 1}: {ans[:160].replace(chr(10), ' ')}")
    if not any_flip:
        out.append("- 없음: 저장된 모든 answered 답이 세 채점에서 같은 결과였다.")
    out += ["", "## 읽는 법", "",
            "- 탈락이 0이면 저장된 답으로는 고쳐도 점수가 바뀌지 않는다. 고치는 목적은 **앞으로 틀린 답이 우연히 통과하는 길을 막는 것**이다.",
            "- 탈락이 있으면 그 답이 정말 틀렸는지(우연히 통과했는지) 위 목록을 읽고 판단한다. 맞는 답이 탈락한다면 제안한 표기가 너무 좁은 것이다.",
            "- 이 표는 예전 결과를 *새 규칙으로 다시 채점*한 것이라 옛 점수와 같은 비교 대상이 아니다. 실제로 고치면 `docs/eval_protocol.md`의 '실행 전 문항 수정'에 적고 재평가부터 새 규칙으로 센다."]
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="docs/eval_keyword_fix_comparison.md 에 쓴다")
    args = ap.parse_args(argv)
    qs = load_questions(set(PROPOSALS))
    missing = set(PROPOSALS) - set(qs)
    if missing:
        raise SystemExit(f"문항을 찾지 못했습니다: {sorted(missing)}")
    text = render(compare(qs, stored_answers(set(PROPOSALS))), qs)
    if args.write:
        (ROOT / "docs" / "eval_keyword_fix_comparison.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
