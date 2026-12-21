"""확장 데이터의 LLM 분류 결과(classify_llm.py --input data_private/expanded/s2_graph.json)를
사람이 검수할 수 있는 CSV로 합친다. 인용 문장이 들어가므로 저장소가 아니라 data_private/에만 둔다
(Semantic Scholar 재배포 금지).

열: edge, citing_pid, citing_title, cited_pid, cited_title, s2_intents, llm_labels, llm_reason,
    evidence_sentence, all_contexts, human_label, human_ok
human_label/human_ok은 비워 두고, 검수자가 채운다(human_ok: Y=llm_labels 그대로 승인, N=human_label에 고친 라벨 적음).

실행: python scripts/build_review_csv.py [--s2 data_private/expanded/s2_graph.json]
                                         [--llm data_private/expanded/s2_graph_labels_llm.jsonl]
                                         [--out data_private/expanded/citation_labels_review.csv]
"""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


# ==============================================================
# 라벨 검수용 CSV 를 만든다.
# 입력: data/ 의 라벨 자료 / 반환: 검수용 CSV 파일
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2", default=str(ROOT / "data_private" / "expanded" / "s2_graph.json"))
    ap.add_argument("--llm", default=str(ROOT / "data_private" / "expanded" / "s2_graph_labels_llm.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data_private" / "expanded" / "citation_labels_review.csv"))
    ap.add_argument("--overwrite", action="store_true", help="--out 파일이 이미 있어도 새로 만든다(사람이 채운 판정이 사라진다)")
    args = ap.parse_args()
    if Path(args.out).exists() and not args.overwrite:                                          # 사람 판정이 든 검수표를 실수로 덮어쓰지 않는다
        raise SystemExit(f"{Path(args.out).name} 이(가) 이미 있어 중단합니다. 검수 내용이 든 파일일 수 있습니다. "
                         "다른 이름은 --out, 정말 다시 만들려면 --overwrite 를 주세요.")

    g = json.loads(Path(args.s2).read_text(encoding="utf-8"))
    papers = {(p.get("pid") or p.get("arxiv")): p for p in g["papers"]}
    llm_by_edge = {}
    if Path(args.llm).exists():
        for line in Path(args.llm).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                llm_by_edge[r["edge"]] = r

    rows = []
    for i, e in enumerate(g["edges"]):
        if i not in llm_by_edge:
            continue  # 아직 분류 안 된 엣지는 검수표에 넣지 않음 (분류 더 돌리면 다시 실행해서 채우기)
        r = llm_by_edge[i]
        citing, cited = papers.get(e["citing"], {}), papers.get(e["cited"], {})
        contexts = e.get("contexts") or []
        ev_idx = r.get("evidence_index")
        ev = contexts[ev_idx] if isinstance(ev_idx, int) and 0 <= ev_idx < len(contexts) else (contexts[0] if contexts else "")
        rows.append({
            "edge": i, "citing_pid": e["citing"], "citing_title": citing.get("title", ""),
            "cited_pid": e["cited"], "cited_title": cited.get("title", ""),
            "s2_intents": "|".join(e.get("intents") or []), "llm_labels": "|".join(r.get("labels") or []),
            "llm_reason": r.get("reason_ko", ""), "evidence_sentence": ev,
            "all_contexts": " || ".join(contexts), "human_label": "", "human_ok": "",
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["edge", "citing_pid", "citing_title", "cited_pid", "cited_title",
                                          "s2_intents", "llm_labels", "llm_reason", "evidence_sentence",
                                          "all_contexts", "human_label", "human_ok"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}개 엣지 검수표 저장: {out_path} ({len(g['edges']) - len(rows)}개는 아직 LLM 분류 전이라 제외)")


if __name__ == "__main__":
    main()
