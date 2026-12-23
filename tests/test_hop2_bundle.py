import os
import unittest
from unittest.mock import patch

from lineage import config, evidence, search


def edge(a, b, text, source="graph_hop2"):
    return dict(id=f"E:{a}>{b}", kind="citation_edge", source=source,
                citing=a, cited=b, text=text,
                sentences=[dict(cid=f"{a}-{b}", text=text)] if text else [])


def path(mid):
    return dict(edge("start", mid, "first"), kind="path", source="graph_path")


class Hop2BundleTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(search._TRANSLATED, clear=True))
        self.enterContext(patch.dict(search._TRANSLATE_FAILED, clear=True))
        self.enterContext(patch.dict(os.environ, LINEAGE_BODY_TRANSLATE="on", LINEAGE_BODY_SEARCH="hybrid",
                                     LINEAGE_HOP2_TRANSLATE=""))
        self.chat = self.enterContext(patch.object(search, "chat_json", return_value={"query": " sparse retrieval "}))
        self.embed = self.enterContext(patch.object(search, "embed", return_value=[[1]]))
        self.mark = self.enterContext(patch.object(search, "mark"))
        self.question = "희소 검색은?"
        self.rows = [path("mid"), edge("mid", "a", "ordinary"), edge("mid", "b", "sparse retrieval")]

    def test_expanded_query_without_embedding(self):
        with patch.object(search, "bm25_order", wraps=search.bm25_order) as bm25:
            ranked = search._bundle_hop2(self.question, self.rows)
        self.assertEqual(bm25.call_args.args[0], self.question + " sparse retrieval")
        self.assertIs(ranked[1], self.rows[-1])
        self.embed.assert_not_called()
        self.mark.assert_not_called()

    def test_translation_does_not_add_relation_hints(self):
        self.chat.return_value = {"query": "sparse retrieval 사용"}
        self.rows[1]["labels"] = ["USES"]
        self.assertIs(search._bundle_hop2(self.question, self.rows)[1], self.rows[-1])

    def test_body_embedding_failure_preserves_translation(self):
        self.embed.side_effect = TimeoutError()
        self.assertEqual(search.body_query(self.question, [0]), (self.question, [0]))
        self.mark.assert_called_once_with("body_query", "original_after_failure")
        self.assertIs(search._bundle_hop2(self.question, self.rows)[1], self.rows[-1])
        self.chat.assert_called_once()

    def test_skip_translation(self):
        search._bundle_hop2(self.question, [path("mid"), edge("other", "a", "ordinary")])
        search._bundle_hop2("sparse retrieval", self.rows)
        with patch.dict(os.environ, LINEAGE_HOP2_TRANSLATE="off"):
            self.assertEqual(search._bundle_hop2(self.question, self.rows), self.rows)
        self.chat.assert_not_called()
        self.embed.assert_not_called()

    def test_shared_translation_both_orders(self):
        for body_first in (True, False):
            with self.subTest(body_first=body_first):
                q = self.question + str(body_first)
                if body_first:
                    self.assertEqual(search.body_query(q), ("sparse retrieval", [1]))
                self.assertIs(search._bundle_hop2(q, self.rows)[1], self.rows[-1])
                self.assertEqual(search.body_query(q), ("sparse retrieval", [1]))
                self.mark.assert_called_with("body_query", "translated")
                self.chat.assert_called_once()
                self.embed.assert_called_once_with(["sparse retrieval"])
                self.chat.reset_mock()
                self.embed.reset_mock()

    def test_failure_cached_across_searches(self):
        for i, failure in enumerate([KeyError("OPENAI_API_KEY"), TimeoutError(), {"query": "  "}]):
            with self.subTest(failure=failure):
                q = self.question + str(i)
                self.chat.side_effect = [failure]
                self.assertEqual(search._bundle_hop2(q, self.rows), self.rows)
                self.assertEqual(search.body_query(q, [0]), (q, [0]))
                self.mark.assert_called_with("body_query", "original_after_failure")
                self.assertEqual(search._bundle_hop2(q, self.rows), self.rows)
                self.chat.assert_called_once()
                self.chat.reset_mock()
        self.embed.assert_not_called()

    def test_no_paid_call_when_no_room_for_pairs(self):
        paths = [path(str(i)) for i in range(8)]
        direct = [edge("start", f"d{i}", "direct", "graph_hop1") for i in range(30)]
        bodies = [dict(id=f"B:{i}", kind="body") for i in range(config.BODY_SLOTS)]
        search._bundle_hop2(self.question, paths + direct + bodies + [edge("0", "end", "match")])
        self.chat.assert_not_called()

    def test_failed_translation_retried_after_a_minute(self):
        self.chat.side_effect = [TimeoutError(), {"query": "sparse retrieval"}]
        with patch.object(search.time, "monotonic", side_effect=[0, 0, 61, 61]):
            self.assertEqual(search._translation(self.question), "")
            self.assertEqual(search._translation(self.question), "sparse retrieval")
        self.assertEqual(self.chat.call_count, 2)

    def test_late_hit_survives_all_modes(self):
        rows = [path("mid"), edge("start", "mid", "first", "graph_hop1"),
                edge("start", "direct", "direct", "graph_hop1")]
        rows += [edge("mid", str(i), "ordinary") for i in range(199)]
        target = edge("mid", "199", "sparse retrieval")
        rows.append(target)
        rows += [dict(id=f"B:{i}", kind="body", source="body", text="body", title="title")
                 for i in range(config.BODY_SLOTS + 2)]
        initial = search.structural_rank(rows, ["start"])
        self.assertNotIn(target, evidence.select(initial))
        for mode in ("structural", "rrf", "rrf_rerank"):
            with self.subTest(mode=mode), patch.object(search, "embed", side_effect=lambda xs: [[1]] * len(xs)), \
                    patch.object(search, "rerank", side_effect=lambda q, xs: xs[::-1]):
                ranked, used = search.apply_ranking("sparse retrieval", initial, [1], mode)
                self.assertEqual(used, mode)
                self.assertCountEqual(map(id, ranked), map(id, initial))
                kept = evidence.select(ranked)
                self.assertEqual(len(kept), config.EVIDENCE_LIMIT)
                self.assertEqual(sum(e["kind"] == "body" for e in kept), config.BODY_SLOTS)
                self.assertIn("E:start>direct", [e["id"] for e in kept])
                for items in (ranked, kept):
                    i = items.index(rows[0])
                    self.assertEqual(items[i + 1]["id"], "E:mid>199")
                    self.assertTrue(all(evidence.shown_sentences(e) for e in items[i:i + 2]))

    def test_title_match_requires_sentence_and_matching_mid(self):
        rows = [path("mid"), edge("mid", "rare", ""), edge("else", "rare", "rare"),
                edge("mid", "other", "ordinary"), edge("mid", "rare title", "ordinary", "graph_hop2+vector")]
        ranked, _ = search.apply_ranking("rare", rows, None, "structural")
        self.assertEqual(ranked[:2], [rows[0], rows[-1]])
        self.assertEqual(rows[1]["sentences"], [])
        self.assertEqual(search.apply_ranking("absent", rows, None, "structural")[0], rows)

    def test_many_paths_leave_room_for_direct_edges(self):
        rows = [path(str(i)) for i in range(50)]
        rows += [edge(str(i), "end", "match") for i in range(50)]
        direct = [edge("start", f"d{i}", "direct", "graph_hop1") for i in range(10)]
        ranked, _ = search.apply_ranking("match", rows + direct, None, "structural")
        kept = evidence.select(ranked)
        self.assertTrue(all(item in kept for item in direct))
        self.assertLessEqual(sum(e["source"] == "graph_hop2" for e in kept),
                             (config.EVIDENCE_LIMIT - config.BODY_SLOTS) // 4)

    def test_rerank_failure_keeps_pair(self):
        rows = [path("mid"), edge("mid", "other", "ordinary"), edge("mid", "end", "match")]
        with patch.object(search, "fuse", return_value=rows), \
                patch.object(search, "rerank", side_effect=RuntimeError):
            ranked, used = search.apply_ranking("match", rows, [1], "rrf_rerank")
        self.assertIn("RuntimeError", used)
        self.assertEqual(ranked[:2], [rows[0], rows[-1]])

    def test_unpaired_path_survives_duplicate_direct(self):
        other = dict(path("other"), mid_summary="summary", next="next")
        duplicate = edge("start", "other", "first", "graph_hop1")
        rows = [path("mid"), other, duplicate, edge("mid", "end", "match")]
        kept = evidence.select(search.apply_ranking("match", rows, None, "structural")[0])
        self.assertIn(other, kept)
        self.assertNotIn(duplicate, kept)

    def test_only_spare_slots_used_for_pairs(self):
        paths = [path(str(i)) for i in range(8)]
        direct = [edge("start", f"d{i}", "direct", source) for i, source in
                  enumerate(["graph_hop1"] * 15 + ["graph_follow_up"] * 10)]
        bodies = [dict(id=f"B:{i}", kind="body") for i in range(12)]
        rows = paths + direct + bodies + [edge(str(i), "end", "match") for i in range(8)]
        kept = evidence.select(search.apply_ranking("match", rows, None, "structural")[0])
        self.assertTrue(all(e in kept for e in paths + direct))
        self.assertEqual(kept[:4], [paths[0], rows[-8], paths[1], rows[-7]])
        self.assertEqual(sum(e in kept for e in bodies), config.BODY_SLOTS)

    def test_author_evidence_survives_full_limit(self):
        shared = dict(id="A:someone", kind="shared_author", source="graph", paper_ids=[], titles=[], shared_ids=[])
        paths = [path(str(i)) for i in range(8)]
        direct = [edge("start", f"d{i}", "direct", "graph_hop1") for i in range(27)]
        bodies = [dict(id=f"B:{i}", kind="body") for i in range(config.BODY_SLOTS)]
        rows = [shared] + paths + direct + bodies + [edge(str(i), "end", "match") for i in range(8)]
        kept = evidence.select(search.apply_ranking("match", rows, None, "structural")[0])
        self.assertIn(shared, kept)

    def test_hidden_first_sentence_skips_bundle(self):
        rows = [dict(path("mid"), text="unrelated"), path("other"), edge("mid", "end", "match")]
        self.assertEqual(search.apply_ranking("match", rows, None, "structural")[0], rows)

    def test_korean_relation_selects_labeled_edge(self):
        for question, label in [("Mid의 한계는?", "CRITIQUES"), ("무엇을 비판했나?", "CRITIQUES"),
                                ("Mid와 비교한 것은?", "COMPARES"), ("무엇을 사용했나?", "USES")]:
            with self.subTest(question=question):
                rows = [path("Mid"), edge("Mid", "a", "ordinary"),
                        dict(edge("Mid", "b", "ordinary"), labels=[label])]
                ranked, _ = search.apply_ranking(question, rows, None, "structural")
                self.assertEqual(ranked[:2], [rows[0], rows[-1]])
