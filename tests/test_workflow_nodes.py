"""workflow 의 검색 결과 분기와 추론 노드 (모의). 범위 밖·그래프에 없는 이름·근거 차단·검증 문제 되먹임."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineage import config, workflow  # noqa: E402


def result(**kw):
    base = {"evidence": [], "linked": [], "authors": [], "route": "hybrid", "route_reason": "r", "ranking": "rrf", "unknown": []}
    return base | kw


def vec(score):
    return {"id": "P:1", "kind": "paper", "source": "vector", "score": score, "title": "T", "year": 2020}


class RetrievalStateTest(unittest.TestCase):
    def test_no_link_and_low_vector_score_is_out_of_scope(self):
        st = workflow.retrieval_state({"trace": []}, result(evidence=[vec(config.MIN_VECTOR_SCORE - 0.01)]))
        self.assertEqual(st["status"], "out_of_scope")

    def test_vector_score_at_threshold_is_not_out_of_scope(self):
        st = workflow.retrieval_state({"trace": []}, result(evidence=[vec(config.MIN_VECTOR_SCORE)]))
        self.assertNotIn("status", st)

    def test_linked_name_keeps_in_scope_even_with_no_vector_hits(self):
        st = workflow.retrieval_state({"trace": []}, result(linked=["2005.11401"]))
        self.assertNotIn("status", st)
        self.assertEqual(st["papers"], ["2005.11401"])
        self.assertEqual(st["linked"], ["2005.11401"])

    def test_unknown_name_withholds_without_llm_and_explains(self):
        st = workflow.retrieval_state({"trace": []}, result(linked=["x"], unknown=["Mamba"]))
        self.assertEqual(st["status"], "out_of_scope")
        self.assertFalse(st["draft"]["answerable"])
        self.assertIn("Mamba", st["draft"]["gaps"])
        self.assertTrue(any("Mamba" in line for line in st["trace"]))

    def test_insufficient_marks_held_but_not_when_already_out_of_scope(self):
        st = workflow.retrieval_state({"trace": []}, result(linked=["x"], insufficient=True))
        self.assertEqual((st["status"], st["insufficient"]), ("held", True))
        st = workflow.retrieval_state({"trace": []}, result(insufficient=True, evidence=[vec(0.1)]))
        self.assertEqual(st["status"], "out_of_scope")

    def test_advanced_report_is_carried(self):
        st = workflow.retrieval_state({"trace": []}, result(linked=["x"], advanced={"technique": "hyde"}))
        self.assertEqual(st["advanced"], {"technique": "hyde"})


class ReasonerNodeTest(unittest.TestCase):
    S = {"question": "q", "evidence": [], "trace": [], "attempts": 0}

    def test_blocked_document_stops_before_generating(self):
        with mock.patch.object(workflow, "documents_pass", return_value=False), \
                mock.patch.object(workflow.answer, "generate", side_effect=AssertionError("답변 생성 금지")):
            out = workflow.reasoner_node(dict(self.S))
        self.assertEqual(out["status"], "blocked_document")
        self.assertFalse(out["draft"]["answerable"])

    def test_documents_checked_only_once(self):
        draft = {"answerable": True, "answer": "a", "claims": []}
        with mock.patch.object(workflow, "documents_pass", return_value=True) as dp, \
                mock.patch.object(workflow.answer, "generate", return_value=draft):
            first = workflow.reasoner_node(dict(self.S))
            second = workflow.reasoner_node(dict(self.S) | first | {"attempts": 1})
        self.assertEqual(dp.call_count, 1)                           # 두 번째 추론은 이미 검사한 근거라 다시 부르지 않는다
        self.assertTrue(first["documents_ok"])
        self.assertEqual((first["attempts"], second["attempts"]), (1, 2))
        self.assertIsNone(first["check"])

    def test_failed_check_problems_are_fed_back(self):
        s = dict(self.S) | {"documents_ok": True, "attempts": 1, "check": {"ok": False, "problems": ["주장 2 근거 없음"]}}
        with mock.patch.object(workflow.answer, "generate", return_value={"answerable": False}) as gen:
            workflow.reasoner_node(s)
        self.assertEqual(gen.call_args[0][2], ["주장 2 근거 없음"])
        s["check"] = {"ok": True, "problems": []}
        with mock.patch.object(workflow.answer, "generate", return_value={"answerable": False}) as gen:
            workflow.reasoner_node(s)
        self.assertIsNone(gen.call_args[0][2])


class WithheldReasonTest(unittest.TestCase):
    def test_verification_unavailable_vs_unsupported(self):
        held = {"status": "held", "check": {"ok": False, "problems": ["검증을 실행하지 못함: timeout"]}}
        self.assertEqual(workflow.withheld_reason(held), "verification_unavailable")
        held["check"]["problems"] = ["주장 1: 근거로 확인되지 않음"]
        self.assertEqual(workflow.withheld_reason(held), "unsupported_claims")
        self.assertEqual(workflow.withheld_reason({"status": "out_of_scope"}), "out_of_scope")


if __name__ == "__main__":
    unittest.main()
