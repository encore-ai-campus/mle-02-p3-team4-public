"""classify_llm: 분류 흐름과 결과 파일 보호 (모의 응답, 유료 호출 없음)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import classify_llm as cl  # noqa: E402

PAPERS = [{"pid": "A", "title": "Citing", "authors": [["Kim", "1"]], "year": 2023},
          {"arxiv": "B", "title": "Cited", "authors": [["Lee", "2"], ["Park", "3"], ["Choi", "4"]], "year": 2020}]
EDGES = [{"citing": "A", "cited": "B", "contexts": ["It is costly.", "We use it."]},
         {"citing": "A", "cited": "B", "contexts": []},
         {"citing": "B", "cited": "A", "contexts": ["See [1]."]}]


class ClassifyTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.input = Path(self.dir.name) / "graph.json"
        self.input.write_text(json.dumps({"papers": PAPERS, "edges": EDGES}), encoding="utf-8")
        self.out = Path(self.dir.name) / "labels.jsonl"

    def run_main(self, *argv, ask):
        args = ["classify_llm", "--input", str(self.input), "--out", str(self.out), *argv]
        with mock.patch.object(sys, "argv", args), mock.patch.object(cl, "load_env"), mock.patch.object(cl, "ask", ask), \
                contextlib.redirect_stdout(io.StringIO()):
            cl.main()

    def lines(self):
        return [json.loads(x) for x in self.out.read_text(encoding="utf-8").splitlines()]

    def test_labels_filtered_no_context_edges_cost_nothing_and_prompt_has_titles(self):
        ask = mock.Mock(return_value={"labels": ["CRITIQUES", "BOGUS"], "evidence_index": 0, "reason_ko": "r"})
        self.run_main(ask=ask)
        self.assertEqual(ask.call_count, 2)                                              # 문장 없는 edge 1 은 부르지 않음
        rows = self.lines()
        self.assertEqual(rows[0]["labels"], ["CRITIQUES"])                              # 정의에 없는 라벨은 버린다
        self.assertEqual(rows[1]["labels"], ["NO_CONTEXT"])
        prompt = ask.call_args_list[0].args[0]
        for text in ("CITING: Citing (Kim, 2023)", "CITED: Cited (Lee, Park, 2020)", "[0] It is costly.", "[1] We use it."):
            self.assertIn(text, prompt)                                                  # 저자는 앞 두 명까지, 키는 pid/arxiv 모두

    def test_empty_label_list_becomes_background(self):
        self.run_main(ask=mock.Mock(return_value={"labels": ["X"], "evidence_index": None, "reason_ko": ""}))
        self.assertEqual(self.lines()[0]["labels"], ["BACKGROUND"])

    def test_limit_stops_after_n_paid_calls(self):
        ask = mock.Mock(return_value={"labels": ["USES"]})
        self.run_main("--limit", "1", ask=ask)
        self.assertEqual(ask.call_count, 1)
        self.assertEqual([r["edge"] for r in self.lines()], [0, 1])                      # 상한에 닿기 전 처리한 것만

    def test_existing_output_is_not_overwritten_without_flag(self):
        self.out.write_text('{"edge": 0, "labels": ["USES"]}\n', encoding="utf-8")
        ask = mock.Mock()
        with self.assertRaises(SystemExit) as stop:
            self.run_main(ask=ask)
        self.assertIn("--skip-done", str(stop.exception.code))
        ask.assert_not_called()
        self.assertEqual(self.out.read_text(encoding="utf-8"), '{"edge": 0, "labels": ["USES"]}\n')

    def test_skip_done_resumes_without_rewriting_and_overwrite_restarts(self):
        self.out.write_text(json.dumps({"edge": 0, "citing": "A", "cited": "B", "labels": ["USES"]}) + "\n", encoding="utf-8")
        ask = mock.Mock(return_value={"labels": ["COMPARES"]})
        self.run_main("--skip-done", ask=ask)
        self.assertEqual(ask.call_count, 1)                                              # edge 2 만 (edge 0 은 완료, edge 1 은 문장 없음)
        self.assertEqual([r["edge"] for r in self.lines()], [0, 1, 2])
        self.assertEqual(self.lines()[0]["labels"], ["USES"])                            # 기존 결과 유지
        ask2 = mock.Mock(return_value={"labels": ["COMPARES"]})
        self.run_main("--overwrite", ask=ask2)
        self.assertEqual(ask2.call_count, 2)
        self.assertEqual(self.lines()[0]["labels"], ["COMPARES"])

    def test_empty_existing_file_is_fine(self):
        self.out.write_text("", encoding="utf-8")
        self.run_main(ask=mock.Mock(return_value={"labels": ["USES"]}))
        self.assertEqual(len(self.lines()), 3)


if __name__ == "__main__":
    unittest.main()
