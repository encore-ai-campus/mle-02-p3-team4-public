"""요청 계약 (app.run_lineage). 실제 State 를 바꾸는 부분과 입력 검증만 확인한다 (DB·API 없음).

1. 안쪽 상태가 ANSWERED·WITHHELD·BLOCKED·SEARCH_ONLY 로 바뀐다.
2. 통과하지 못한 답의 글은 담지 않는다.
3. 빈 질문과 모르는 technique 은 ValueError 다.
"""
import unittest

from lineage import app

BASE = {"request_id": "r", "draft": {"answer": "비밀 초안"}, "evidence": [{"id": "E:1>2"}], "route": "hybrid"}


class ContractTest(unittest.TestCase):
    def test_statuses_and_reasons(self):
        answered = app.to_contract(BASE | {"status": "answered"}, False)
        self.assertEqual((answered["status"], answered["answer"], answered["ranked_evidence"]),
                         ("ANSWERED", "비밀 초안", ["E:1>2"]))
        for status, expected, reason, blocked in (("held", "WITHHELD", "unsupported_claims", None),
                                                  ("out_of_scope", "WITHHELD", "out_of_scope", None),
                                                  ("blocked_output", "BLOCKED", None, "unsafe_output")):
            out = app.to_contract(BASE | {"status": status, "withheld_reason": reason}, False)
            self.assertEqual((out["status"], out["withheld_reason"], out["blocked_reason"]), (expected, reason, blocked))
            self.assertNotIn("비밀", out["answer"])

    def test_search_only_has_no_answer(self):
        out = app.to_contract({"status": "searched", "request_id": "r",
                               "result": {"evidence": [{"id": "x"}], "ranking": "rrf (재순위화 미수행: URLError)"}}, True)
        self.assertEqual((out["status"], out["reranking_skipped"], "answer" in out), ("SEARCH_ONLY", True, False))

    def test_invalid_input_is_rejected_before_connecting(self):
        for args in (("  ",), ("q", False, "unknown")):
            with self.assertRaises(ValueError):
                app.run_lineage(*args)


if __name__ == "__main__":
    unittest.main()
