"""새 지표와 평가 조건 파일의 오프라인 회귀 테스트."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from eval_diagnostics import summarize_run  # noqa: E402
from eval_manifest import build_manifest, require_comparable  # noqa: E402
from headline_report import SETS, report  # noqa: E402


class DiagnosticsTest(unittest.TestCase):
    def test_disaggregates_status_gold_and_time(self):
        qs = [
            {"id": "a", "expected_status": "ANSWERED", "gold": ["E:a>b"]},
            {"id": "b", "expected_status": "ANSWERED", "gold": ["E:b>c"], "path_metric_excluded": True},
            {"id": "c", "expected_status": "WITHHELD"},
            {"id": "d", "expected_status": "WITHHELD"},
        ]
        rows = [
            {"id": "a", "status": "answered", "ok": True, "gold_cited": True, "seconds": 1, "calls": 3, "embedding_calls": 2},
            {"id": "b", "status": "held", "ok": False, "gold_cited": None, "seconds": 2},
            {"id": "c", "status": "answered", "ok": False, "seconds": 3},
            {"id": "d", "status": "blocked_input", "ok": True, "seconds": 10},
        ]
        s = summarize_run(qs, rows)
        self.assertEqual(s["answerable_keyword_status_pass"]["rate"], .5)
        self.assertEqual(s["answerable_withheld"]["rate"], .5)
        self.assertEqual(s["withhold_expected_pass"]["rate"], .5)
        self.assertEqual(s["withhold_expected_answered"]["rate"], .5)
        self.assertEqual(s["withhold_expected_blocked"]["rate"], .5)
        self.assertEqual(s["gold_cited_and_pass"], {"count": 1, "n": 1, "rate": 1.0})
        self.assertEqual(s["latency_seconds"], {"n": 4, "mean": 4.0, "p95": 10})
        self.assertEqual(s["embedding_calls_logged"], 2)

    def test_missing_gold_measurement_is_not_zero(self):
        summary = summarize_run(
            [{"id": "a", "expected_status": "ANSWERED", "gold": ["P:a"]}],
            [{"id": "a", "status": "answered", "ok": True}],
        )
        self.assertIsNone(summary["gold_cited_and_pass"])
        self.assertIsNone(summary["withhold_expected_pass"]["rate"])

    def test_rejects_duplicate_missing_and_unknown_status(self):
        qs = [{"id": "q", "expected_status": "ANSWERED"}]
        for rows in ([], [{"id": "a"}], [{"id": "q"}, {"id": "q"}]):
            with self.assertRaises(ValueError):
                summarize_run(qs, rows)
        with self.assertRaises(ValueError):
            summarize_run([{"id": "q"}], [{"id": "q"}])


class ManifestTest(unittest.TestCase):
    def test_changes_are_detected_and_keys_excluded(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            p = root / "lineage" / "a.py"
            p.parent.mkdir()
            p.write_text("x = 1", encoding="utf-8")
            q = {"id": "a", "question": "q", "answer_must": [["a"]]}
            env = {"OPENAI_API_KEY": "secret", "NEO4J_PASSWORD": "secret", "LINEAGE_PLANNER": "on"}
            original = build_manifest(root, [q], 2, env)
            self.assertNotIn("secret", str(original))
            changed_q = build_manifest(root, [{**q, "answer_must": [["b"]]}], 2, env)
            self.assertNotEqual(original["question_sha256"], changed_q["question_sha256"])
            with self.assertRaises(ValueError):
                require_comparable(original, changed_q)
            with self.assertRaises(ValueError):
                require_comparable(original, build_manifest(root, [q], 1, env))
            with self.assertRaises(ValueError):
                require_comparable(original, build_manifest(root, [q], 2, {**env, "LINEAGE_PLANNER": "off"}))
            p.write_text("x = 2", encoding="utf-8")
            with self.assertRaises(ValueError):
                require_comparable(original, build_manifest(root, [q], 2, env))

    def test_subset_comparison_and_duplicate_question_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            q = {"id": "a"}
            require_comparable(build_manifest(root, [q, {"id": "b"}], 2, {}), build_manifest(root, [q], 2, {}))
            with self.assertRaises(ValueError):
                build_manifest(root, [q, q], 2, {})


class HeadlineTest(unittest.TestCase):
    def test_frozen_sets_and_changed_question(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "data"
            data.mkdir()
            for (name, filename), n, held in zip(SETS, (20, 10, 6), (4, 2, 6)):
                qs = [{"id": f"{name}-{i}", "expected_status": "WITHHELD" if i < held else "ANSWERED"} for i in range(n)]
                rows = [{"id": q["id"], "ok": True, "status": "held" if q["expected_status"] == "WITHHELD" else "answered"} for q in qs]
                result = {"manifest": build_manifest(root, qs, 2, {}), "runs": [{"rows": rows}, {"rows": rows}]}
                (data / filename).write_text(json.dumps(qs), encoding="utf-8")
                (data / f"eval_final_{name}.json").write_text(json.dumps(result), encoding="utf-8")
            value = report(root)
            self.assertEqual(value["n"], 36)
            self.assertEqual(value["runs"][0]["withhold_expected_pass"]["n"], 12)
            p = data / SETS[0][1]
            qs = json.loads(p.read_text())
            qs[0]["question"] = "new"
            p.write_text(json.dumps(qs))
            with self.assertRaises(ValueError):
                report(root)


class CorpusRevisionTest(unittest.TestCase):
    def test_comparison_and_checkpoint_manifest_separate_revisions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            qs = [{"id": "synthetic"}]
            key = "LINEAGE_EVAL_CORPUS_REVISION"
            unlabelled = build_manifest(root, qs, 1, {})
            self.assertNotIn("corpus_revision", unlabelled)
            a = build_manifest(root, qs, 1, {key: "corpus-r20261219-1"})
            b = build_manifest(root, qs, 1, {key: "corpus-r20261219-2"})
            self.assertEqual(a["corpus_revision"], "corpus-r20261219-1")
            require_comparable(a, a)
            require_comparable(unlabelled, unlabelled)
            for other in (unlabelled, b):
                self.assertNotEqual(a, other)
                with self.assertRaisesRegex(ValueError, "corpus_revision"):
                    require_comparable(a, other)

    def test_uri_and_token_input_is_rejected_without_echo(self):
        with tempfile.TemporaryDirectory() as d:
            for raw in ("neo4j+s://user:secret@example.org", "sk-test-secret", "corpus-r" + "1" * 100):
                with self.assertRaises(ValueError) as stopped:
                    build_manifest(Path(d), [{"id": "synthetic"}], 1, {"LINEAGE_EVAL_CORPUS_REVISION": raw})
                self.assertNotIn(raw, str(stopped.exception))


if __name__ == "__main__":
    unittest.main()
