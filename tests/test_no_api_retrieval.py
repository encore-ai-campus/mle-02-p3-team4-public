"""검색과 채점 분리, 대안 근거 처리 및 로컬 연결 경계 (실제 DB 없음)."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from no_api_retrieval import aggregate, explain, read_local_connection, score  # noqa: E402


class NoApiRetrievalTest(unittest.TestCase):
    def test_or_group_counts_once_and_rank_limits_are_applied(self):
        ranked = ["P:x"] * 5 + ["C:alternative", "C:preferred"]
        self.assertEqual(score(ranked, ["C:preferred|C:alternative", "E:a>b"]), {5: 0, 10: 1, 45: 1})

    def test_retrieval_receives_only_question_and_negative_hits_not_scored(self):
        cases = [{"id": "B-A", "question": "search text", "gold": ["C:target"]},
                 {"id": "OOS-A", "question": "unrelated text"},
                 {"id": "H2-A", "question": "path excluded", "gold": ["E:a>b"], "path_metric_excluded": True}]
        seen = []
        def retrieve(value):
            seen.append(value)
            return {"graph": ["E:a>b"], "word": ["C:target"], "has_anchor": True, "has_english_query": True}
        totals = aggregate(cases, retrieve)
        self.assertEqual(seen, [r["question"] for r in cases])
        self.assertEqual(totals["B"]["all_hit"][5], 1)
        self.assertEqual(totals["OOS"]["word_candidates"], 1)
        self.assertEqual(totals["OOS"]["gold_scored"], 0)
        self.assertEqual(totals["H2"]["gold_path_excluded"], 1)

    def test_explain_does_not_disclose_context_text(self):
        path = {"paper_ids": ["2210.03629", "2005.11401"], "hops": [
            {"citing": "2210.03629", "cited": "2005.11401", "traversed_with_citation": True,
             "sentences": [{"cid": "fixture", "text": "private sentinel"}], "context_status": "linked"}]}
        result = explain([path])
        self.assertNotIn("private sentinel", str(result))
        self.assertEqual(result[0]["hops"][0]["linked_context_count"], 1)
        self.assertEqual(result[0]["hops"][0]["source_url"], "https://arxiv.org/abs/2210.03629")

    def test_secret_env_not_read_even_if_explicit_path(self):
        with patch.object(Path, "read_text", side_effect=AssertionError("unexpected file read")):
            with self.assertRaises(ValueError):
                read_local_connection(Path(".env"))
