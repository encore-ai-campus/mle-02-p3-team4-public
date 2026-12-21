"""build_review_csv·prioritize_edges 를 임시 파일로 끝까지 돌린다 (실제 데이터·API 없이)."""
import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import build_review_csv as brc  # noqa: E402
import prioritize_edges as pe  # noqa: E402

PAPERS = [{"pid": "A", "title": "Citing Paper: X", "authors": [["Kim Lee", "1"]]},
          {"pid": "B", "title": "Alpha: Retrieval Model", "authors": [["Dan Smith", "2"]]}]
EDGES = [
    {"citing": "A", "cited": "B", "intents": ["background"], "contexts": ["Smith et al. is costly and cannot scale.", "We use Smith's setup."]},
    {"citing": "A", "cited": "B", "intents": [], "contexts": ["Alpha is a retrieval model."]},
    {"citing": "B", "cited": "A", "intents": [], "contexts": []},                               # 문장 없음: 우선순위에서 제외
]


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run(module, argv):
    with mock.patch.object(sys, "argv", ["x", *argv]), contextlib.redirect_stdout(io.StringIO()) as out:
        module.main()
    return out.getvalue()


class BuildReviewCsvTest(unittest.TestCase):
    def test_only_classified_edges_with_blank_human_columns(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "s2.json").write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
            (d / "llm.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
                {"edge": 0, "labels": ["CRITIQUES", "USES"], "evidence_index": 1, "reason_ko": "사유"},
                {"edge": 1, "labels": ["BACKGROUND"], "evidence_index": 9, "reason_ko": ""}]) + "\n\n", encoding="utf-8")
            out = d / "sub" / "review.csv"
            message = run(brc, ["--s2", str(d / "s2.json"), "--llm", str(d / "llm.jsonl"), "--out", str(out)])
            rows = read_csv(out)
        self.assertEqual([r["edge"] for r in rows], ["0", "1"])                       # 2번 엣지는 아직 분류 전
        self.assertEqual(rows[0]["llm_labels"], "CRITIQUES|USES")
        self.assertEqual(rows[0]["evidence_sentence"], "We use Smith's setup.")        # evidence_index 가 가리키는 문장
        self.assertEqual(rows[1]["evidence_sentence"], "Alpha is a retrieval model.")   # 범위 밖 번호면 첫 문장
        self.assertIn(" || ", rows[0]["all_contexts"])
        self.assertTrue(all(r["human_label"] == "" and r["human_ok"] == "" for r in rows))
        self.assertIn("1개는 아직 LLM 분류 전", message)

    def test_existing_sheet_is_not_overwritten_without_flag(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "s2.json").write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
            out = d / "review.csv"
            out.write_text("edge,human_ok\n0,Y\n", encoding="utf-8")                          # 사람이 채운 검수표
            with self.assertRaises(SystemExit) as stop:
                run(brc, ["--s2", str(d / "s2.json"), "--llm", str(d / "none.jsonl"), "--out", str(out)])
            self.assertIn("--overwrite", str(stop.exception.code))
            self.assertEqual(out.read_text(encoding="utf-8"), "edge,human_ok\n0,Y\n")
            run(brc, ["--s2", str(d / "s2.json"), "--llm", str(d / "none.jsonl"), "--out", str(out), "--overwrite"])
            self.assertEqual(read_csv(out), [])

    def test_missing_llm_file_gives_empty_sheet(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "s2.json").write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
            out = d / "r.csv"
            run(brc, ["--s2", str(d / "s2.json"), "--llm", str(d / "none.jsonl"), "--out", str(out)])
            self.assertEqual(read_csv(out), [])


class PrioritizeEdgesTest(unittest.TestCase):
    def test_interesting_first_no_context_dropped_and_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "s2_graph.json"
            src.write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
            out = d / "p.txt"
            message = run(pe, ["--input", str(src), "--out", str(out), "--target", "2", "--seed", "1"])
            first = out.read_text(encoding="utf-8").split()
            run(pe, ["--input", str(src), "--out", str(out), "--target", "2", "--seed", "1"])
            again = out.read_text(encoding="utf-8").split()
        self.assertEqual(first, again)
        self.assertEqual(set(first), {"0", "1"})                                        # 문장 없는 2번은 뺀다
        self.assertEqual(first[0], "0")                                                 # CRITIQUES 후보인 0번이 먼저
        self.assertIn("흥미로운 후보", message)

    def test_default_output_next_to_input(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "g.json"
            src.write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
            run(pe, ["--input", str(src), "--target", "5"])
            self.assertTrue((Path(d) / "priority_edges.txt").exists())


if __name__ == "__main__":
    unittest.main()
