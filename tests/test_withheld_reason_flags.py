"""검증 불가와 근거 충돌을 구별해 공개 사유에 전달하는지 확인한다."""
import unittest

from lineage.workflow import withheld_reason


class WithheldReasonFlagTest(unittest.TestCase):
    def test_structured_reasons(self):
        for check, expected in [
            ({"ok": False, "conflicting": True}, "conflicting_evidence"),
            ({"ok": False, "unavailable": True}, "verification_unavailable"),
            ({"ok": False, "unavailable": True, "conflicting": True}, "verification_unavailable"),
            ({"ok": False, "problems": ["근거가 없음"]}, "unsupported_claims"),
            ({}, "insufficient_evidence"),
        ]:
            with self.subTest(check=check):
                self.assertEqual(withheld_reason({"status": "held", "check": check}), expected)

    def test_legacy_and_non_held_statuses(self):
        for problem in ("검증을 실행하지 못함: TimeoutError", "남은 답의 검증을 실행하지 못함: TimeoutError"):
            with self.subTest(problem=problem):
                self.assertEqual(withheld_reason({"status": "held", "check": {"ok": False, "problems": [problem]}}),
                                 "verification_unavailable")
        self.assertIsNone(withheld_reason({"status": "answered"}))
        self.assertEqual(withheld_reason({"status": "out_of_scope"}), "out_of_scope")
