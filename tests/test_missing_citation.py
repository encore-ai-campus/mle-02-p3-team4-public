import unittest
from unittest.mock import patch

from lineage import search, workflow


def rows(n):
    return patch.object(search.db, "fetch", return_value=[{"n": n}])


class MissingCitationTest(unittest.TestCase):
    def test_missing_direction_is_reported(self):
        with rows(0):
            self.assertEqual(search.missing_citation(None, "REALM 논문이 초기 RAG 논문을 직접 인용했다는 문장을 보여줘"), ("REALM", "RAG"))

    def test_existing_citation_passes(self):
        with rows(1):
            self.assertIsNone(search.missing_citation(None, "GraphRAG는 왜 Lost in the Middle을 인용하나?"))

    def test_other_shapes_are_not_checked(self):
        with rows(0) as fetch:
            for question in ("RAG는 REALM의 어떤 점을 비용 문제로 지적했나?", "IRCoT가 어떤 중간 논문을 통해 RAG를 인용하나?",
                             "REALM을 인용한 논문은?", "Self-RAG가 인용한 논문을 알려줘"):
                self.assertIsNone(search.missing_citation(None, question), question)
            fetch.assert_not_called()

    def test_workflow_holds_with_reason(self):
        res = {"evidence": [], "linked": ["a", "b"], "authors": [], "route": "hybrid", "route_reason": "r",
               "ranking": "x", "unknown": [], "no_citation": ("REALM", "RAG")}
        state = workflow.retrieval_state({"trace": []}, res)
        self.assertEqual(state["status"], "held")
        self.assertTrue(state["insufficient"])
        self.assertIn("인용한 기록이 없습니다", state["draft"]["gaps"])

    def test_direct_or_via_question_is_a_path_question(self):
        self.assertIsNone(search.missing_citation(None, "ReAct는 DPR을 직접 인용해, 아니면 거쳐서 이어져?"))

    def test_premise_with_how_it_connects_is_still_checked(self):
        with rows(0):
            self.assertIsNotNone(search.missing_citation(None, "ReAct는 DPR을 직접 인용한 뒤 어떤 과정을 거쳐서 이어졌어?"))


if __name__ == "__main__":
    unittest.main()
