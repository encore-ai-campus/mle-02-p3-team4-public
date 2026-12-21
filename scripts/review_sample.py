"""사람 검수 표본(라벨을 가린 시트)을 만들고, 채운 뒤 일치율을 계산한다. 읽기·쓰기는 로컬 CSV만(API·DB 없음).

라벨을 보여 주면 사람이 거기에 끌려가므로 시트에는 API·Claude 라벨을 넣지 않는다(blind).
  1) 만들기  uv run python scripts/review_sample.py make [--n 60] [--seed 20261219]
     -> data_private/expanded/human_review_sample_blind.csv (사람 판정 열 `human_label` 은 비어 있음)
  2) 사람이 `human_label` 에 라벨을 `|` 로 이어 적는다 (라벨 목록: LABELING_GUIDE.md)
  3) 비교    uv run python scripts/review_sample.py compare
     -> 사람 vs API · Claude 12-17 · Claude 12-19 의 비교 가능 수/사람 판정 수, 완전·핵심 집합·겹침 일치율
표본은 API 또는 Claude 12-19 판단에 핵심 라벨(CRITIQUES·CONTRASTS·OUTPERFORMS·EXTENDS)이 있는 행 중에서 무작위로 뽑는다. 전체 간선의 대표 표본이 아니다.
인용 문장은 재배포 금지라 이 시트도 data_private 에만 둔다(git 제외).
"""
import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data_private" / "expanded"
REVIEW = BASE / "citation_labels_review.csv"
CLAUDE_1217 = BASE / "citation_labels_claude_20261217.csv"
SAMPLE = BASE / "human_review_sample_blind.csv"
CORE = {"CRITIQUES", "CONTRASTS", "OUTPERFORMS", "EXTENDS"}
BLIND_COLS = ["edge", "citing_title", "cited_title", "evidence_sentence", "all_contexts", "human_label", "human_note"]


def labels(text: str) -> set:
    return {x.strip() for x in (text or "").split("|") if x.strip()}


def read(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows: list[dict], n: int, seed: int) -> list[dict]:
    pool = [r for r in rows if (labels(r["llm_labels"]) | labels(r.get("claude_판단_1219", ""))) & CORE]
    pool.sort(key=lambda r: int(r["edge"]))                         # 같은 입력이면 같은 표본
    return random.Random(seed).sample(pool, min(n, len(pool)))


def make(n: int, seed: int, out: Path = SAMPLE) -> int:
    chosen = pick(read(REVIEW), n, seed)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BLIND_COLS)
        w.writeheader()
        for r in chosen:
            w.writerow({"edge": r["edge"], "citing_title": r["citing_title"], "cited_title": r["cited_title"],
                        "evidence_sentence": r["evidence_sentence"], "all_contexts": r["all_contexts"],
                        "human_label": "", "human_note": ""})
    return len(chosen)


def agreement(human: dict, others: dict) -> dict:
    """human, others: {edge: set(labels)}. 사람이 채운 행만 비교한다."""
    human_keys = [k for k, value in human.items() if value]
    keys = [k for k in human_keys if others.get(k)]
    counts = {"human_n": len(human_keys), "n": len(keys)}
    if not keys:
        return counts
    exact = sum(human[k] == others[k] for k in keys)
    core = sum((human[k] & CORE) == (others[k] & CORE) for k in keys)
    overlap = sum(bool(human[k] & others[k]) for k in keys)
    return {**counts, "exact": exact / len(keys), "core_set": core / len(keys), "overlap": overlap / len(keys)}


def compare(sample_path: Path = SAMPLE) -> dict:
    human = {r["edge"]: labels(r["human_label"]) for r in read(sample_path)}
    review = {r["edge"]: r for r in read(REVIEW)}
    c1217 = {r["edge"]: r for r in read(CLAUDE_1217)} if CLAUDE_1217.exists() else {}
    return {
        "사람 vs API": agreement(human, {k: labels(v.get("llm_labels", "")) for k, v in review.items()}),
        "사람 vs Claude 12-17": agreement(human, {k: labels(v.get("claude_labels_20261217", "")) for k, v in c1217.items()}),
        "사람 vs Claude 12-19": agreement(human, {k: labels(v.get("claude_판단_1219", "")) for k, v in review.items()}),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--n", type=int, default=60)
    m.add_argument("--seed", type=int, default=20261219)
    m.add_argument("--out", type=Path, default=SAMPLE, help="저장할 파일(이미 있으면 거부)")
    c = sub.add_parser("compare")
    c.add_argument("--sample", type=Path, default=SAMPLE, help="사람이 채운 시트")
    args = p.parse_args(argv)
    if args.cmd == "make":
        if args.out.exists():
            print(f"이미 있습니다(덮어쓰지 않음): {args.out}", file=sys.stderr)
            return 1
        print(f"{make(args.n, args.seed, args.out)}행 저장: {args.out}")
        return 0
    result = compare(args.sample)
    for name, v in result.items():
        covered, human_n = v["n"], v["human_n"]
        if not human_n:
            print(f"{name}: 사람 판정 0건 (비교 불가)")
        elif not covered:
            print(f"{name}: 비교 가능 0/{human_n}건 · 대응하는 모델 판정 없음")
        else:
            exact = round(v["exact"] * covered)
            print(f"{name}: 비교 가능 {covered}/{human_n}건 · 완전일치 {exact}/{covered}건 ({v['exact']:.0%})"
                  f" · 핵심라벨 집합 일치 {v['core_set']:.0%} · 하나 이상 겹침 {v['overlap']:.0%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
