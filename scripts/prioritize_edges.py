"""확장 데이터(수백~수만 엣지)에서 사람 검수용으로 먼저 볼 엣지를 추린다.
rule_labels.py(규칙 초벌, 정밀도는 낮지만 "흥미로운 엣지" 후보를 거르는 용도로는 쓸만함)로 모든 엣지에
초벌 라벨을 매기고, CRITIQUES/CONTRASTS/OUTPERFORMS/COMPARES/EXTENDS 후보를 우선,
나머지(USES/BACKGROUND/UNCLEAR_TARGET)는 무작위로 채워 목표 개수를 만든다.

입력: data_private/expanded/s2_graph.json ({papers, edges})
출력: data_private/expanded/priority_edges.txt (edge index, 줄바꿈 구분) — classify_llm.py --sample-from에 바로 쓴다.

실행: python scripts/prioritize_edges.py [--input ...] [--target 400]
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rule_labels import aliases, label_edge  # noqa: E402

INTERESTING = {"CRITIQUES", "CONTRASTS", "OUTPERFORMS", "COMPARES", "EXTENDS", "CITES_FINDING"}


# ==============================================================
# 검수할 인용 관계의 순서를 정한다.
# 입력: data/ 의 라벨 자료 / 반환: 우선순위 파일
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "data_private" / "expanded" / "s2_graph.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--target", type=int, default=400, help="검수용으로 추릴 전체 엣지 수")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out_path = Path(args.out) if args.out else Path(args.input).parent / "priority_edges.txt"

    g = json.loads(Path(args.input).read_text(encoding="utf-8"))
    # 확장 데이터(collect_expand.py)는 "pid", 시드 데이터(collect_papers.py)는 "arxiv"를 키로 쓴다.
    papers = {(p.get("pid") or p.get("arxiv")): p for p in g["papers"]}

    interesting, rest = [], []
    label_counts = Counter()
    for i, e in enumerate(g["edges"]):
        cited = papers.get(e["cited"], {})
        al = aliases(cited.get("title", ""), cited.get("authors", []))
        labs = label_edge(e.get("contexts") or [], al)
        label_counts.update(labs)
        if not e.get("contexts"):
            continue  # NO_CONTEXT는 사람이 볼 근거가 없으니 검수 대상에서 뺀다
        if INTERESTING & set(labs):
            interesting.append(i)
        else:
            rest.append(i)

    print("규칙 초벌 라벨 분포:", dict(label_counts))
    print(f"흥미로운 후보(CRITIQUES/CONTRASTS/OUTPERFORMS/COMPARES/EXTENDS 등): {len(interesting)}개")
    print(f"나머지(USES/BACKGROUND/UNCLEAR_TARGET, 문맥 있음): {len(rest)}개")

    random.Random(args.seed).shuffle(interesting)
    random.Random(args.seed).shuffle(rest)
    picked = interesting[: args.target] + rest[: max(0, args.target - len(interesting))]
    Path(out_path).write_text("\n".join(str(i) for i in picked), encoding="utf-8")
    print(f"\n검수 우선순위 {len(picked)}개 저장: {out_path}")
    print("(흥미로운 후보가 target보다 많으면 무작위로 target개만 뽑힘 — 더 보려면 --target을 늘려서 재실행)")


if __name__ == "__main__":
    main()
