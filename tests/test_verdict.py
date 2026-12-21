"""검증 판정과 LLM 응답 형식 (API 없음, 실제 State).

1. 근거가 모순이면 다시 추론시키고, 기회가 없으면 conflicting_evidence 로 보류한다.
2. 모순이 아니면 뒷받침 안 된 주장만 빼고 답한다.
3. 형식이 틀린 판정은 통과로 치지 않는다.
4. 차단 사유는 blocked_reason 에, 보류 사유는 withheld_reason 에 담는다.
"""
import os
import unittest
from unittest import mock
from contextlib import contextmanager

from lineage import config, schemas, verify, workflow

CLAIMS = [{"text": "a", "evidence_ids": ["E:1>2"]}, {"text": "b", "evidence_ids": ["E:1>2"]}]
DRAFT = {"answerable": True, "answer": "a b", "claims": CLAIMS}
SUPPORTED = [{"i": 0, "verdict": "supported"}, {"i": 1, "verdict": "supported"}]


# ==============================================================
# 테스트 동안만 전 주장 판정 스위치를 정함
# 입력: on | off / 반환: 환경변수를 되돌리는 context manager
# ==============================================================
@contextmanager
def patch_env(value: str):
    before = os.environ.get("LINEAGE_VERIFY_ALL")
    os.environ["LINEAGE_VERIFY_ALL"] = value
    try:
        yield
    finally:
        os.environ.pop("LINEAGE_VERIFY_ALL")
        if before is not None:
            os.environ["LINEAGE_VERIFY_ALL"] = before


class VerdictTest(unittest.TestCase):
    def judged(self, attempts, **verdict):
        v = schemas.check(schemas.Verdict, {"results": SUPPORTED, "answers_question": True} | verdict)
        state = {"question": "q", "draft": DRAFT, "attempts": attempts}
        return state | verify.apply_verdict(state, DRAFT, CLAIMS, {}, v, False)

    def test_conflicting_evidence_is_retried_then_held(self):
        first = self.judged(1, conflicting=True, conflict_reason="x")
        self.assertFalse(first["check"]["ok"])
        self.assertNotIn("status", first)
        last = self.judged(config.MAX_REASON_ATTEMPTS, conflicting=True, conflict_reason="x")
        self.assertEqual((last["status"], workflow.withheld_reason(last)), ("held", "conflicting_evidence"))

    def test_only_unsupported_claims_are_dropped(self):
        out = self.judged(1, results=[SUPPORTED[0], {"i": 1, "verdict": "unsupported", "reason": "r"}])
        self.assertEqual((out["status"], [c["text"] for c in out["draft"]["claims"]]), ("answered", ["a"]))

    def test_missing_verdicts_pass_only_while_the_switch_is_off(self):
        partial = [SUPPORTED[0]]
        with patch_env("off"):
            self.assertEqual(self.judged(1, results=partial)["status"], "answered")
        with patch_env("on"):
            first = self.judged(1, results=partial)
            self.assertEqual((first["check"]["ok"], "status" in first), (False, False))
            self.assertEqual(self.judged(config.MAX_REASON_ATTEMPTS, results=partial)["status"], "held")
            self.assertEqual(self.judged(1)["status"], "answered")

    def test_duplicate_or_out_of_range_verdict_never_passes(self):
        for supplied in ([SUPPORTED[0], SUPPORTED[0]], SUPPORTED + [{"i": 3, "verdict": "supported"}]):
            self.assertEqual(self.judged(config.MAX_REASON_ATTEMPTS, results=supplied)["status"], "held")

    def test_rejudge_checks_remaining_claims_and_conflicts(self):
        state = {"question": "q", "attempts": config.MAX_REASON_ATTEMPTS, "evidence": []}
        out = {"draft": {**DRAFT, "claims": [CLAIMS[0]], "answer": "a"},
               "status": "answered", "check": {"ok": True, "dropped": ["b"]}}
        for v in (
            {"answers_question": True, "results": [{"i": 0, "verdict": "unsupported"}]},
            {"answers_question": True, "results": []},
            {"answers_question": True, "results": [SUPPORTED[0]], "conflicting": True},
        ):
            with mock.patch.object(verify, "judge", return_value=v):
                self.assertEqual(verify.rejudge(state, out)["status"], "held")
        with mock.patch.object(verify, "judge", return_value={"answers_question": True, "results": [SUPPORTED[0]]}):
            self.assertEqual(verify.rejudge(state, out)["status"], "answered")

    def test_invalid_output_is_rejected(self):
        for bad in ({}, {"results": []}, {"results": [{"verdict": "supported"}], "answers_question": True}):
            with self.assertRaises(ValueError):
                schemas.check(schemas.Verdict, bad)
        with self.assertRaises(ValueError):
            schemas.check(schemas.Draft, {"answer": "x"})

    def test_blocked_and_withheld_reasons_are_separate(self):
        for status, reason in (("blocked_input", "unsafe_input"), ("blocked_document", "unsafe_document"),
                               ("blocked_output", "unsafe_output")):
            self.assertEqual((workflow.blocked_reason({"status": status}), workflow.withheld_reason({"status": status})),
                             (reason, None))
        self.assertIsNone(workflow.blocked_reason({"status": "held"}))


if __name__ == "__main__":
    unittest.main()
