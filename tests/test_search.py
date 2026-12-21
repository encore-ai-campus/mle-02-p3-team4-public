"""순수 함수 검사: 경로 판단, BM25, RRF, 재순위화 응답 검증. 실제 입력과 반환값만 쓴다(Mock 없음)."""
import unittest

from lineage import planner, search


class RouteTest(unittest.TestCase):
    def test_no_names_uses_vector(self):
        self.assertEqual(search.route("오늘 서울 날씨 알려줘", [], [])[0], "vector")

    def test_author_listing_uses_graph(self):
        self.assertEqual(search.route("Patrick Lewis가 저자로 참여한 논문은?", [], ["Patrick Lewis"])[0], "graph")

    def test_relation_question_about_author_uses_hybrid(self):
        question = "HyDE 제1저자가 공저한 능동 검색 논문은 어떤 방식의 예를 들었나?"
        self.assertEqual(search.route(question, ["2212.10496"], [])[0], "hybrid")

    def test_linked_paper_uses_hybrid(self):
        self.assertEqual(search.route("RAG 논문은 REALM의 어떤 점을 지적했나?", ["2005.11401"], [])[0], "hybrid")


class UnknownNameTest(unittest.TestCase):
    VOCABULARY = search.fold("FLARE: Active Retrieval. We evaluate on StrategyQA and MMLU with GPT-J.")

    def test_names_in_citation_sentences_pass(self):
        self.assertEqual(search.missing_names("FLARE는 StrategyQA, MMLU, GPT-J로 무엇을 했나?", self.VOCABULARY), [])

    def test_absent_name_is_reported(self):
        self.assertEqual(search.missing_names("Mamba는 FLARE의 무엇을 지적했나?", self.VOCABULARY), ["Mamba"])


class PlanTest(unittest.TestCase):
    def test_keeps_at_most_two_valid_numbers(self):
        plan = planner.validate_plan({"bridge": [3, 9, 3, 0, 1], "followup": "q"}, 4)
        self.assertEqual(plan, ([3, 0], "q"))

    def test_bad_shape_means_no_bridge(self):
        self.assertEqual(planner.validate_plan({"bridge": "1"}, 4), ([], ""))


class RankingTest(unittest.TestCase):
    def test_bm25_puts_matching_document_first_and_drops_zero(self):
        documents = ["dense passage retrieval", "active retrieval with FLARE", "language model"]
        self.assertEqual(search.bm25_order("FLARE는 무엇인가", documents), [1])

    def test_bm25_empty(self):
        self.assertEqual(search.bm25_order("FLARE", []), [])

    def test_rrf_rewards_items_ranked_high_in_both(self):
        self.assertEqual(search.rrf_fusion([["a", "b", "c"], ["b", "a", "c"], ["b"]])[0], "b")

    def test_validate_ranked_numbers(self):
        self.assertEqual(search.validate_ranked_numbers([2, 0, 1], 3), [2, 0, 1])
        for bad in ([0, 1, 3], [-1, 0, 1], "012", [0, 1, "2"], [0], None):
            with self.assertRaises(ValueError):
                search.validate_ranked_numbers(bad, 3)

    def test_missing_and_duplicated_numbers_are_completed_in_original_order(self):
        ranked = [11, 3, 3, 0, 1, 2, 4, 5, 6, 7, 8]
        self.assertEqual(search.validate_ranked_numbers(ranked, 12), [11, 3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10])


if __name__ == "__main__":
    unittest.main()
