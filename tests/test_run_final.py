"""run_final: 계획·비용 상한·키 없음·건너뛰기·중단을 모의 실행으로 확인 (API·DB 호출 없음)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import run_final as rf  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_total_matches_protocol(self):
        calls, usd = rf.totals(rf.STEPS)
        self.assertAlmostEqual(usd, 4.95, places=2)                  # 프로토콜 문서의 합계 약 $4.4 (임베딩 $0.05 는 선행 단계)
        self.assertLess(usd, rf.DEFAULT_MAX_USD)

    def test_every_eval_step_uses_final_prefix_runs2_and_rerank(self):
        for s in rf.STEPS:
            self.assertTrue(s.out.startswith("eval_final_"), s.key)
            self.assertIn("2", s.cmd)
            if s.key != "vector":
                self.assertIn("--name", s.cmd)
                self.assertEqual(s.cmd[s.cmd.index("--name") + 1], "final_" + s.key)
                self.assertEqual(s.cmd[s.cmd.index("--ranking") + 1], "rrf_rerank")

    def test_vector_uses_final_main_result(self):
        v = next(s for s in rf.STEPS if s.key == "vector")
        self.assertIn("data/eval_final_main.json", v.cmd)
        self.assertEqual(rf.ORDER.index("main"), 0)

    def test_eval_sets_exist_in_eval_multi(self):
        import eval_multi
        for s in rf.STEPS:
            if s.key != "vector":
                self.assertIn(s.key, eval_multi.FILES)


class SelectTest(unittest.TestCase):
    def test_only_and_unknown(self):
        self.assertEqual([s.key for s in rf.select(["extra", "main"])], ["main", "extra"])
        with self.assertRaises(SystemExit):
            rf.select(["nope"])

    def test_result_classification_checks_real_manifest_and_ids(self):
        from eval_manifest import build_manifest
        steps = rf.select(["extra"])
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = root / "data"
            data.mkdir()
            path = data / "eval_final_extra.json"
            qs = [{"id": "fixture"}]
            source = data / "eval_extra_v1.json"
            source.write_text(json.dumps(qs))
            env = {"LINEAGE_RANKING": "rrf_rerank", "OPENAI_TEMPERATURE": "0"}
            inspect = lambda: rf.inspect_results(steps, root, env)["extra"]
            self.assertEqual(inspect(), "missing")
            path.write_text("{")
            self.assertEqual(inspect(), "malformed")
            path.write_text("{}")
            self.assertEqual(inspect(), "stale")
            artifact = {"manifest": build_manifest(root, qs, rf.RUNS, env),
                        "runs": [{"rows": qs}] * rf.RUNS}
            path.write_text(json.dumps(artifact))
            self.assertEqual(inspect(), "current")
            artifact["runs"] = [{"rows": [{"id": "other"}]}] * rf.RUNS
            path.write_text(json.dumps(artifact))
            self.assertEqual(inspect(), "malformed")
            source.write_text(json.dumps([{"id": "new"}]))
            self.assertEqual(inspect(), "stale")


class DecideTest(unittest.TestCase):
    def test_dry_run_by_default(self):
        ok, why = rf.decide(rf.STEPS, 6.0, False, True)
        self.assertFalse(ok)
        self.assertIn("계획만", why)

    def test_no_key_never_runs(self):
        ok, why = rf.decide(rf.STEPS, 6.0, True, False)
        self.assertFalse(ok)
        self.assertIn("OPENAI_API_KEY", why)

    def test_cap_blocks(self):
        ok, why = rf.decide(rf.STEPS, 1.0, True, True)
        self.assertFalse(ok)
        self.assertIn("상한", why)

    def test_runs_when_all_conditions_met(self):
        self.assertTrue(rf.decide(rf.STEPS, 6.0, True, True)[0])

    def test_vector_alone_needs_main_result(self):
        with tempfile.TemporaryDirectory() as d:
            only_vec = [s for s in rf.STEPS if s.key == "vector"]
            self.assertFalse(rf.decide(only_vec, 6.0, True, True, Path(d))[0])
            (Path(d) / "eval_final_main.json").write_text("{}")
            self.assertTrue(rf.decide(only_vec, 6.0, True, True, Path(d))[0])

    def test_empty_plan(self):
        self.assertFalse(rf.decide([], 6.0, True, True)[0])

    def test_has_key(self):
        self.assertFalse(rf.has_key({}))
        self.assertFalse(rf.has_key({"OPENAI_API_KEY": "  "}))
        self.assertTrue(rf.has_key({"OPENAI_API_KEY": "x"}))


class RunTest(unittest.TestCase):
    def fake(self, fail_on=None):
        calls = []

        def runner(cmd, cwd=None, env=None):
            calls.append((cmd, env))
            code = 1 if fail_on and fail_on in cmd else 0
            return SimpleNamespace(returncode=code)
        return runner, calls

    def test_runs_in_order_with_temperature_zero(self):
        runner, calls = self.fake()
        steps = rf.select(["main", "extra"])
        self.assertEqual(rf.run(steps, 6.0, runner), 0)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][1]["OPENAI_TEMPERATURE"], "0")
        self.assertIn("final_main", calls[0][0])

    def test_preflight_failure_prevents_gold_check(self):
        runner, calls = self.fake(fail_on="scripts/preflight.py")
        self.assertEqual(rf.check_prerequisites(runner), 1)
        self.assertEqual(len(calls), 1)
        self.assertIn("--require-body", calls[0][0])

    def test_preflight_and_gold_check_both_run(self):
        runner, calls = self.fake()
        self.assertEqual(rf.check_prerequisites(runner), 0)
        self.assertEqual(len(calls), 2)
        self.assertIn("scripts/check_gold_in_db.py", calls[1][0])

    def test_stops_at_first_failure(self):
        runner, calls = self.fake(fail_on="final_check2")
        steps = rf.select(["main", "check2", "extra"])
        self.assertEqual(rf.run(steps, 6.0, runner), 1)
        self.assertEqual(len(calls), 2)                              # extra 는 돌지 않는다

    def test_cumulative_cap_stops_midway(self):
        runner, calls = self.fake()
        steps = rf.select(["main", "check2"])       # 1.59 + 0.70
        self.assertEqual(rf.run(steps, 2.0, runner), 3)
        self.assertEqual(len(calls), 1)


class MainTest(unittest.TestCase):
    def test_default_plan_does_not_load_env_or_run(self):
        from lineage import config
        with patch.object(config, "load_env") as load, patch.object(rf, "run") as run:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(rf.main(["--only", "extra"]), 0)
            self.assertIn("extra:", out.getvalue())
            load.assert_not_called()
            run.assert_not_called()

    def test_invalid_cap_never_reaches_runner(self):
        for value in ("NaN", "inf", "-inf", "-1"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    rf.main(["--max-usd=" + value])
                self.assertFalse(rf.decide(rf.STEPS, float(value), True, True)[0])
                self.assertEqual(rf.run(rf.STEPS, float(value), lambda *a, **k: self.fail("runner called")), 3)


if __name__ == "__main__":
    unittest.main()
