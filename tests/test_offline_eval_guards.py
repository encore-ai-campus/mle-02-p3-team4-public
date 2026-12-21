"""No providers, credentials, production checkpoints, or real answers needed."""
import asyncio
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import guardrails_eval as ge
import ragas_eval as reval
from run_modes import Progress


class EvalGuardTests(unittest.TestCase):
    def test_default_cli_and_help_never_load_provider_or_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            for n in ("guardrails_eval", "guardrails_output_eval", "guardrails_output_check2",
                      "guardrails_output_paraphrase"):
                (root / "data" / (n + ".json")).write_text('{"fixture": [1]}')
            with patch.object(ge, "ROOT", root), patch.object(ge, "Progress", side_effect=AssertionError), \
                    patch.dict(sys.modules, {"lineage.config": None, "lineage.guardrails": None, "openai": None, "ragas": None}), \
                    patch.object(reval, "Progress", side_effect=AssertionError), contextlib.redirect_stdout(io.StringIO()):
                ge.main([])
                asyncio.run(reval.main(["--input", str(root / "nonexistent")]))
                for fn in (lambda: ge.main(["--help"]), lambda: asyncio.run(reval.main(["--help"]))):
                    with self.assertRaises(SystemExit) as exc:
                        fn()
                    self.assertEqual(exc.exception.code, 0)
            self.assertFalse((root / "data_private").exists())

    def test_legacy_citations_are_not_ranked_retrieval(self):
        row = {"contexts": ["third"], "ranked_shown_contexts": ["first", "second", "third"]}
        self.assertEqual(reval.context_sets(row), (["third"], None, "legacy_export_unverified"))
        row["context_provenance"] = "final-citations-and-ranked-shown-v1"
        self.assertEqual(reval.context_sets(row), (["third"], ["first", "second", "third"], "exact_final_citations"))

    def test_ragas_content_model_and_metric_parameters_change_identity(self):
        args = [b"data", b"reference", "model", "embedding", 0, "1.0"]
        base = reval.score_manifest(*args)
        for i, v in enumerate([b"other", b"edited", "b", "e", 2, "2.0"]):
            changed = args.copy()
            changed[i] = v
            self.assertNotEqual(base, reval.score_manifest(*changed))
        self.assertNotEqual(base, reval.score_manifest(b"data", None, *args[2:]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.progress.jsonl"
            old = json.dumps({"key": "1", "value": 0.5, "settings": {"input": "same.json"}}) + "\n"
            path.write_text(old)
            with self.assertRaises(SystemExit):
                Progress(path, base)
            self.assertEqual(path.read_text(), old)

    def test_guardrails_prompt_case_code_and_model_content_change_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = ["guardrails_config/documents/config.yml", "guardrails_config/chat/config.yml",
                     "guardrails_config/chat/prompts.yml", "guardrails_config/chat/flows.co",
                     "src/lineage/guardrails.py", "src/lineage/leak.py"]
            for name in paths:
                f = root / name
                f.parent.mkdir(exist_ok=True, parents=True)
                f.write_text("fixture")
            cases = {"input": b"fixture"}
            baseline = ge.policy_manifest(root, cases, "1")
            for name in paths:
                f = root / name
                f.write_text("new fixture")
                self.assertNotEqual(baseline, ge.policy_manifest(root, cases, "1"))
                f.write_text("fixture")
            self.assertNotEqual(baseline, ge.policy_manifest(root, {"input": b"changed"}, "1"))
            self.assertNotEqual(baseline, ge.policy_manifest(root, cases, "2"))


if __name__ == "__main__":
    unittest.main()
