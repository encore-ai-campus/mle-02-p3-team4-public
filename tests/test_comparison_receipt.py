from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_minimal
import vector_only_baseline as baseline
from lineage import search
from lineage.comparison_receipt import capture, mark


class ComparisonReceiptTest(unittest.TestCase):
    def test_body_translation_success_disabled_and_failure_are_separate(self):
        for enabled, result, error, expected in [
                ("on", {"query": "english"}, None, "translated"),
                ("on", None, RuntimeError("private"), "original_after_failure"),
                ("off", None, None, "original")]:
            with self.subTest(expected=expected), capture("hybrid") as receipt, \
                    patch.dict(search._TRANSLATED, {}, clear=True), \
                    patch.object(search.config, "setting", return_value=enabled), \
                    patch.object(search, "embed", return_value=[[2]]), \
                    patch.object(search, "chat_json", return_value=result, side_effect=error):
                search.body_query("한글 비공개 질문", [1])
                self.assertEqual(receipt["events"]["body_query"], [expected])
                self.assertNotIn("비공개", repr(receipt))
                self.assertNotIn("english", repr(receipt))
                self.assertNotIn("private", repr(receipt))

    def test_configured_lexical_is_not_same_as_a_query(self):
        for terms in ("", "term"):
            with capture("hybrid") as receipt, patch.object(search, "word_query", return_value=terms), \
                    patch.object(search.db, "fetch", return_value=[]) as fetch:
                search.chunk_search(None, "input", [1], [search.config.BODY_SCOPE[0]], 1, "word")
                self.assertEqual(fetch.call_count, int(bool(terms)))
                self.assertEqual(receipt["events"].get("step", []),
                                 ["body_lexical", "body_scoped"] if terms else [])

    def test_real_vector_wrapper_uses_original_for_body_and_keeps_arm(self):
        for enabled in (True, False):
            with capture("vector", "isolated-r1") as receipt, \
                    patch.object(baseline, "embed", return_value=[[1]]) as embed, \
                    patch.object(baseline.graph, "fetch", return_value=[]), \
                    patch.object(search, "body_ready", return_value=enabled):
                row = baseline.vector_search(None, "비공개 질문")
                self.assertEqual(row["route"], "hybrid")  # existing app schema is not the arm
                self.assertEqual(receipt["arm"], "vector")
                self.assertEqual(receipt["events"]["body_query"], ["original" if enabled else "not_used"])
                self.assertNotIn("비공개", repr(receipt))
                embed.assert_called_once_with(["비공개 질문"])

    def test_comparison_runner_checkpoints_receipt_per_arm(self):
        mod = SimpleNamespace(search=lambda: mark("step", "graph_lookup"))
        class Progress:
            done = {}
            def get(self, key, compute):
                self.done[key] = compute()
                return self.done[key]
        def answer(_, q):
            mod.search()
            mark("route", "trace text must not leak")
            return {"row": {"ok": True}}
        progress = Progress()
        with redirect_stdout(StringIO()):
            rows = run_minimal.run_batch(None, [{"id": "Q"}], progress, 2, answer, mod,
                                         lambda: mark("step", "vector_lookup"), "isolated-r1")
        self.assertEqual([r["comparison_receipt"]["arm"] for r in rows], ["hybrid","vector"])
        self.assertEqual([r["comparison_receipt"]["events"]["step"] for r in rows],
                         [["graph_lookup"],["vector_lookup"]])
        self.assertNotIn("trace text", repr(rows))
        self.assertEqual(progress.done["vector:Q"]["row"], rows[1])
