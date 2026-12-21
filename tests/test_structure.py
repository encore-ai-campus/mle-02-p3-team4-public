"""쿼리 로그, 감독 상한, 보류 사유, 검색 결합, Trace 원문 차단."""
import os
import unittest
from unittest import mock

from lineage import advanced, agents, query_log, result_view, tracing, workflow


class QueryLogTest(unittest.TestCase):
    def test_parameters_are_rendered_but_quoted_text_is_kept(self):
        query = "MATCH (p) WHERE p.pid IN $ids AND p.x = '$ids' RETURN p // $ids"
        rendered = query_log.render_cypher(query, {"ids": ["a'b"]})
        self.assertEqual(rendered, "MATCH (p) WHERE p.pid IN ['a\\'b'] AND p.x = '$ids' RETURN p // $ids")


class SupervisorLimitTest(unittest.TestCase):
    def test_too_many_visits_raise(self):
        state = {"decisions": [{}] * agents.MAX_SUPERVISOR_STEPS}
        with self.assertRaises(agents.SupervisorStepLimit):
            agents.supervisor_node(state)


class ResultTest(unittest.TestCase):
    def test_withheld_reasons(self):
        self.assertIsNone(workflow.withheld_reason({"status": "answered"}))
        self.assertEqual(workflow.withheld_reason({"status": "held"}), "insufficient_evidence")
        self.assertEqual(workflow.withheld_reason({"status": "held", "check": {"ok": False, "problems": ["x"]}}),
                         "unsupported_claims")

    def test_guard_rows_for_blocked_document(self):
        self.assertEqual([r["결과"] for r in result_view.guard_rows("blocked_document")], ["통과", "차단", "실행 안 함"])


class AdvancedTest(unittest.TestCase):
    def test_merge_interleaves_and_removes_duplicates(self):
        first, second = [{"id": 1}, {"id": 2}], [{"id": 3}, {"id": 1}]
        self.assertEqual([e["id"] for e in advanced.merge([first, second])], [1, 3, 2])


class TracingTest(unittest.TestCase):
    def test_text_is_hidden_by_default(self):
        with mock.patch.dict(os.environ, {"TRACE_CAPTURE_TEXT": ""}):
            self.assertEqual(tracing.text("비밀 질문"), "<5자 생략>")


if __name__ == "__main__":
    unittest.main()
