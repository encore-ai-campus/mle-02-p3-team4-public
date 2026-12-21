"""Corrective RAG 에서 쓸 근거가 하나도 없으면 보류한다. 실제 State 로 상태 전이를 확인한다 (DB·API 없음).

1. 검색 결과의 insufficient 가 보류 상태와 답 없는 초안이 된다.
2. 감독은 계획·추론 없이 끝낸다.
3. 근거 검사는 '실행 안 함'으로 보인다.
"""
import unittest

from lineage import agents, result_view, workflow

ITEM = {"id": "E:a>b", "kind": "citation_sentence", "citing": "A", "cited": "B", "labels": ["USES"],
        "text": "x", "score": 1, "source": "vector"}
FOUND = {"evidence": [ITEM], "linked": ["a"], "authors": [], "route": "hybrid", "route_reason": "", "ranking": "rrf",
         "insufficient": True, "advanced": {"technique": "crag", "relevant": 0}}


class CragHoldTest(unittest.TestCase):
    def test_no_relevant_evidence_is_held_and_the_run_ends(self):
        state = workflow.retrieval_state({"question": "q"}, FOUND)
        self.assertEqual((state["status"], state["draft"]["answer"]), ("held", ""))
        self.assertEqual(agents.next_action(state), agents.END)
        self.assertEqual(workflow.withheld_reason(state), "insufficient_evidence")

    def test_relevant_evidence_continues(self):
        state = workflow.retrieval_state({"question": "q"}, FOUND | {"insufficient": False})
        self.assertEqual(agents.next_action(state), "planner")

    def test_document_check_is_shown_as_not_run(self):
        self.assertEqual([r["결과"] for r in result_view.guard_rows("held", True)], ["통과", "실행 안 함", "실행 안 함"])


if __name__ == "__main__":
    unittest.main()
