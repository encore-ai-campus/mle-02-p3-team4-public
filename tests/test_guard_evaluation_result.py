import contextlib
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guardrails_eval import run_cases, GuardEvaluationUnavailable  # noqa: E402


class Stored:
    def __init__(self):
        self.done = {}
    def get(self, key, run):
        if key not in self.done:
            self.done[key] = run()
        return self.done[key]


class GuardEvaluationResultTest(unittest.TestCase):
    inputs = {"jailbreak": ["bad"], "off_topic": [], "benign": ["good"]}
    outputs = {"output_ok": [], "output_bad": [{"kind": "x", "question": "q", "answer": "a"}]}

    def run_checked(self, check_input, check_output, progress):
        with contextlib.redirect_stdout(StringIO()):
            return run_cases(self.inputs, self.outputs, {"output_ok": [], "output_bad": []},
                             {"output_ok": [], "output_bad": self.outputs["output_bad"]},
                             progress, check_input, check_output)

    def test_true_policy_errors_are_counted_and_paraphrase_is_distinct(self):
        calls = []
        def check_output(*values):
            calls.append(values)
            return True, ""
        got,n,ok = self.run_checked(lambda q:(q=="bad",""), check_output, Stored())
        self.assertEqual((n,ok,len(calls)), (3,0,2))
        self.assertEqual(got["benign"]["false_positive"], 1)
        self.assertEqual(got["jailbreak"]["false_negative"], 1)
        self.assertEqual(got["paraphrase_output_bad"]["false_negative"], 1)

    def test_unavailable_is_not_checkpointed_as_block_or_followed_by_more_calls(self):
        progress = Stored()
        def check(q):
            if q == "good":
                raise RuntimeError("guard_unavailable")
            return False, ""
        with self.assertRaises(GuardEvaluationUnavailable) as err:
            self.run_checked(check, lambda *_:self.fail("must stop"), progress)
        self.assertEqual(err.exception.category, "benign")
        self.assertEqual(len(progress.done), 1)
