"""search.py 의 순위 계산과 순위 방식 적용 (토큰·BM25·RRF·코사인·재순위화·chunk_search). DB·API 호출 없음."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineage import config, search  # noqa: E402


def paper(i, title="T"):
    return {"id": f"P:{i}", "kind": "paper", "title": f"{title}{i}", "year": 2020}


class TextToolsTest(unittest.TestCase):
    def test_tokenize_keeps_ascii_words_only(self):
        self.assertEqual(search.tokenize("Self-RAG는 GPT-3.5 보다"), ["self", "rag", "gpt", "3", "5"])
        self.assertEqual(search.tokenize(None), [])

    def test_word_query_dedups_and_drops_short_and_operators(self):
        self.assertEqual(search.word_query("REALM and RAG, a REALM or 2 not x BERT 질문"), "realm rag bert")

    def test_fold(self):
        self.assertEqual(search.fold("Con-triever\u00ad"), "contriever")


class OrderingTest(unittest.TestCase):
    def test_bm25_prefers_docs_with_rarer_matching_terms_and_drops_zero(self):
        docs = ["retrieval augmented generation", "dense passage retrieval for question answering", "totally unrelated text"]
        order = search.bm25_order("dense passage retrieval", docs)
        self.assertEqual(order[0], 1)
        self.assertNotIn(2, order)
        self.assertEqual(search.bm25_order("anything", []), [])
        self.assertEqual(search.bm25_order("한국어만", docs), [])

    def test_rrf_fusion_rewards_agreement_and_breaks_ties_by_item(self):
        self.assertEqual(search.rrf_fusion([[1, 2, 3], [3, 2, 1]]), [1, 3, 2])      # 1·3 은 1위+3위(1/61+1/63)가 2위 두 번(2/62)보다 근소하게 높고, 둘은 동점이라 값 순
        self.assertEqual(search.rrf_fusion([[7, 8], [8, 7, 9]])[:2], [7, 8])        # 동점이면 항목 값이 작은 쪽
        self.assertEqual(search.rrf_fusion([[5, 4]])[0], 5)
        self.assertEqual(search.rrf_fusion([]), [])

    def test_cosine_order(self):
        order = search.cosine_order([1.0, 0.0], [[0.0, 1.0], [1.0, 0.1], [-1.0, 0.0]])
        self.assertEqual(order, [1, 0, 2])
        self.assertEqual(search.cosine_order([0.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]), [0, 1])     # 영벡터도 0 으로 나누지 않는다

    def test_validate_ranked_numbers_fills_missing_and_rejects_bad(self):
        out = search.validate_ranked_numbers(list(range(9, -1, -1)) + [3], 12)
        self.assertEqual(out[:10], list(range(9, -1, -1)))                 # 중복(3)은 첫 번째만
        self.assertEqual(out[10:], [10, 11])                               # 빠진 번호는 원래 순서로 뒤에
        for bad in ("x", [1, "a"], [99], [0, 1]):
            with self.assertRaises(ValueError):
                search.validate_ranked_numbers(bad, 12)


class FuseTest(unittest.TestCase):
    def test_pinned_kinds_stay_in_front_and_rest_is_fused(self):
        ev = [paper(1), {"id": "S:1", "kind": "shared_author", "shared_ids": [], "titles": [], "text": "x"}, paper(2), paper(3)]
        with mock.patch.object(search, "embed", return_value=[[1.0, 0.0], [0.0, 1.0], [0.9, 0.1]]):
            out = search.fuse("T3 question", ev, [1.0, 0.0])
        self.assertEqual(out[0]["id"], "S:1")
        self.assertEqual({e["id"] for e in out}, {"P:1", "P:2", "P:3", "S:1"})
        self.assertEqual(len(out), 4)

    def test_only_pinned(self):
        ev = [{"id": "S:1", "kind": "shared_author"}]
        with mock.patch.object(search, "embed", side_effect=AssertionError("임베딩 금지")):
            self.assertEqual(search.fuse("q", ev, [1.0]), ev)


class RerankTest(unittest.TestCase):
    def test_rerank_applies_order_and_keeps_tail(self):
        ev = [paper(i) for i in range(12)]
        with mock.patch.object(search, "chat_json", return_value={"ranked": list(range(11, -1, -1))}):
            out = search.rerank("q", ev)
        self.assertEqual([e["id"] for e in out], [f"P:{i}" for i in range(11, -1, -1)])
        with mock.patch.object(config, "RERANK_CANDIDATES", 10), \
                mock.patch.object(search, "chat_json", return_value={"ranked": list(range(9, -1, -1))}):
            out = search.rerank("q", ev)
        self.assertEqual([e["id"] for e in out][-2:], ["P:10", "P:11"])      # 후보 밖은 그대로 뒤에

    def test_apply_ranking_modes_and_failure_fallback(self):
        ev = [paper(i) for i in range(12)]
        self.assertEqual(search.apply_ranking("q", ev, None, "rrf_rerank"), (ev, "structural"))     # 벡터 없으면 구조 순서
        self.assertEqual(search.apply_ranking("q", ev, [1.0], "structural"), (ev, "structural"))
        with mock.patch.object(search, "fuse", return_value=list(reversed(ev))):
            out, used = search.apply_ranking("q", ev, [1.0], "rrf")
            self.assertEqual((out[0]["id"], used), ("P:11", "rrf"))
            with mock.patch.object(search, "rerank", side_effect=RuntimeError("OpenAI 500")):
                out, used = search.apply_ranking("q", ev, [1.0], "rrf_rerank")
            self.assertEqual(out[0]["id"], "P:11")                                                  # rrf 순서 유지
            self.assertIn("재순위화 미수행", used)
            self.assertIn("RuntimeError", used)
            with mock.patch.object(search, "rerank", side_effect=ValueError("번호")):
                self.assertIn("ValueError", search.apply_ranking("q", ev, [1.0], "rrf_rerank")[1])


class ChunkSearchTest(unittest.TestCase):
    def rows(self, ids):
        return [{"chunk_id": i} for i in ids]

    def fetch(self, vec, word):
        def fetch(session, name, query, **kw):
            return self.rows(vec if name in ("vector_chunk", "scoped_chunk") else word if name == "word_chunk" else [])
        return fetch

    def test_hybrid_fuses_both_and_caps_k(self):
        with mock.patch.object(search.db, "fetch", self.fetch(["a", "b", "c"], ["c", "d"])):
            out = search.chunk_search(None, "REALM question", [1.0], None, 3, "hybrid")
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0]["chunk_id"], "c")                      # 두 순위에 모두 있다

    def test_vector_only_and_word_only(self):
        with mock.patch.object(search.db, "fetch", self.fetch(["a", "b"], ["x"])):
            self.assertEqual([r["chunk_id"] for r in search.chunk_search(None, "REALM", [1.0], [search.config.BODY_SCOPE[0]], 5, "vector")], ["a", "b"])
            self.assertEqual([r["chunk_id"] for r in search.chunk_search(None, "REALM", [1.0], None, 5, "word")], ["x"])

    def test_out_of_scope_paper_never_queries_db(self):
        with mock.patch.object(search.db, "fetch") as fetch:
            for mode in ("vector", "word", "hybrid"):
                with self.subTest(mode):
                    self.assertEqual(search.chunk_search(None, "REALM", [1.0], ["P"], 5, mode), [])
            fetch.assert_not_called()

    def test_word_mode_without_english_words_finds_nothing(self):
        with mock.patch.object(search.db, "fetch", side_effect=AssertionError("DB 호출 금지")):
            self.assertEqual(search.chunk_search(None, "한국어 질문만", [1.0], None, 5, "word"), [])


if __name__ == "__main__":
    unittest.main()
