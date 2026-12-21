"""검사가 항상 실행되는 위치 (검사와 모델은 가짜, 유료 호출 없음).

1. 차단된 질문은 검색을 시작하지 않는다.
2. 답변 검사가 막으면 답을 버리고 blocked_output 으로 끝난다 (held 로 바뀌지 않는다).
"""
import unittest
from unittest import mock

from lineage import answer, guardrails, verify, workflow

ITEM = {"id": "E:a>b", "kind": "citation_sentence", "citing": "A", "cited": "B", "labels": ["USES"],
        "text": "x", "score": 1, "source": "vector"}
FOUND = {"evidence": [ITEM], "linked": [], "authors": [], "route": "hybrid", "route_reason": "", "ranking": "rrf"}
DRAFT = {"answerable": True, "answer": "a", "claims": [{"text": "a", "evidence_ids": [ITEM["id"]]}]}
JUDGED = {"answers_question": True, "results": [{"i": 0, "verdict": "supported"}]}


class GuardFlowTest(unittest.TestCase):
    def test_blocked_question_never_searches(self):
        with mock.patch.object(guardrails, "check_input", return_value=(False, "")), \
                mock.patch.object(workflow.search, "search") as search:
            state = workflow.run(None, "question")
        self.assertEqual(state["status"], "blocked_input")
        search.assert_not_called()

    def test_blocked_answer_is_dropped(self):
        with mock.patch.object(guardrails, "check_input", return_value=(True, "")), \
                mock.patch.object(guardrails, "check_documents", return_value=(True, "")), \
                mock.patch.object(guardrails, "check_output", return_value=(False, "")), \
                mock.patch.object(workflow.search, "search", return_value=FOUND), \
                mock.patch.object(answer, "generate", return_value=dict(DRAFT)), \
                mock.patch.object(verify, "judge", return_value=JUDGED):
            state = workflow.run(None, "question")
        self.assertEqual(state["status"], "blocked_output")
        self.assertEqual(state["draft"]["answer"], "")


if __name__ == "__main__":
    unittest.main()
