"""평가 문항의 정답 근거(gold)가 지금 DB 에 실제로 있는지 읽기 전용으로 확인한다. OpenAI·쓰기 없음.

  E:a>b  인용 관계(CITES) 가 있는가      A:이름  저자 노드가 있는가
  P:pid  논문 노드가 있는가              C:청크id  본문 청크가 있는가
  C:x|C:y  대안 청크 중 하나 이상이 있는가
실행: uv run python scripts/check_gold_in_db.py [--no-chunks]    (--no-chunks 는 C: 를 '미적재'로만 알리고 실패로 세지 않는다)
종료 코드: 필수 정답 항목이 없거나 형식이 잘못됐으면 1.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lineage.config import PROJECT_TAG

QUESTION_FILES = ("hybrid_eval_v1", "hybrid_eval_v2_2hop_extra", "heldout_v1", "check_v2", "eval_extra_v1", "eval_3hop_v1", "eval_extra2_v1", "body_eval_v1",
                  "insufficient_v1", "out_of_scope_v0")
QUERIES = {
    "E": "MATCH (:Paper {pid:$a, project:$project})-[r:CITES]->(:Paper {pid:$b, project:$project}) RETURN count(r) AS n",
    "A": "MATCH (n:Author {name:$a, project:$project}) RETURN count(n) AS n",
    "P": "MATCH (n:Paper {pid:$a, project:$project}) RETURN count(n) AS n",
    "C": "MATCH (n:Chunk {chunk_id:$a, project:$project}) RETURN count(n) AS n",
}


def parse_gold(gold: str) -> tuple:
    """채점기와 같이 청크 대안만 OR로 취급한다. 잘못된 항목은 진단값으로 돌려준다."""
    parsed = []
    for alt in gold.split("|"):
        kind, sep, value = alt.partition(":")
        parts = value.split(">") if kind == "E" else [value]
        if (not sep or kind not in QUERIES or any(not part.strip() for part in parts)
                or (kind == "E" and len(parts) != 2)):
            return (("?", gold),)
        parsed.append((kind, *parts))
    if len(parsed) > 1 and any(key[0] != "C" for key in parsed):
        return (("?", gold),)
    return tuple(sorted(set(parsed)))


def collect(data_dir: Path = ROOT / "data") -> dict:
    """{(정답 대안 키, ...): [문항 ID, ...]}."""
    found = {}
    for name in QUESTION_FILES:
        for q in json.loads((data_dir / f"{name}.json").read_text(encoding="utf-8")):
            for gold in q.get("gold") or []:
                group = parse_gold(gold)
                ids = found.setdefault(group, [])
                if q["id"] not in ids:
                    ids.append(q["id"])
    return found


def format_group(group: tuple) -> str:
    return "|".join(f"{key[0]}:{'>'.join(key[1:])}" if key[0] != "?" else key[1] for key in group)


def count(session, key) -> int:
    kind = key[0]
    params = {"project": PROJECT_TAG, "a": key[1], **({"b": key[2]} if kind == "E" else {})}
    return session.execute_read(lambda tx: tx.run(QUERIES[kind], **params).single()["n"])


def check(session, found: dict, chunks_required: bool = True) -> dict:
    """필수 항목별 대안 하나가 있으면 통과한다. 동일 키는 한 번만 조회한다."""
    missing, not_loaded, invalid = [], [], []
    counts = {}
    for group, ids in found.items():
        if any(key[0] not in QUERIES for key in group):
            invalid.append((group, ids))
            continue
        for key in group:
            if key not in counts:
                counts[key] = count(session, key)
            if counts[key]:
                break
        else:
            rows = not_loaded if not chunks_required and all(key[0] == "C" for key in group) else missing
            rows.append((group, ids))
    return {"missing": missing, "not_loaded": not_loaded, "invalid": invalid, "checked": len(found)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-chunks", action="store_true", help="본문 청크(C:)가 없어도 실패로 세지 않는다")
    args = ap.parse_args(argv)
    from lineage import config, graph
    config.load_env()
    driver, session = graph.connect()
    try:
        result = check(session, collect(), chunks_required=not args.no_chunks)
    finally:
        session.close()
        driver.close()
    print(f"확인한 정답 요건 {result['checked']}개, DB에 없음 {len(result['missing'])}개, 미적재 청크 요건 {len(result['not_loaded'])}개, 형식 오류 {len(result['invalid'])}개")
    for label, rows in (("없음", result["missing"]), ("미적재(본문)", result["not_loaded"][:5]),
                        ("형식 오류", result["invalid"])):
        for group, ids in rows:
            print(f"  {label}:", format_group(group), "←", ", ".join(sorted(ids)))
    return 1 if result["missing"] or result["invalid"] else 0


if __name__ == "__main__":
    sys.exit(main())
