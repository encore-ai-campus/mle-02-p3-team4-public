"""Local sparse lexical retrieval, evidence IDs and serializable comparison logic."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from lexical_retrieval import SparseCosine, features, rrf  # noqa: E402
from no_api_retrieval import aggregate  # noqa: E402


class LexicalRetrievalTest(unittest.TestCase):
    def test_duplicate_sentence_hits_do_not_use_extra_edge_slots(self):
        idx = SparseCosine([("E:a>b", "Retriever hyperparameter"),
                            ("E:a>b", "Retriever hyperparameter"),
                            ("E:b>a", "Retriever regularization")])
        self.assertEqual(idx.rank("hyperparameter retriever", 5), ["E:a>b", "E:b>a"])
        self.assertEqual(idx.rank("완전무관", 2), [])
        self.assertIn("w:논문", features("한글 논문"))
        self.assertNotEqual(idx.rank("hyperparameter", 1), ["E:b>a"])

    def test_ranks_cap_and_deterministic_ties(self):
        idx = SparseCosine([("C:z", "same words"), ("C:a", "same words")])
        self.assertEqual(idx.rank("SAME", 1), ["C:a"])
        self.assertEqual(rrf(["E:z", "E:b"], ["E:a", "E:b"], 2), ["E:b", "E:a"])

    def test_gold_outside_family_is_not_scored_or_counted_as_negative(self):
        case = {"id": "H2-X", "question": "text", "gold": ["P:z", "E:a>b"], "gold_outside_family": True}
        proof = {"graph": ["E:a>b"], "word": [], "has_anchor": True, "has_english_query": False}
        with patch("no_api_retrieval.score", side_effect=AssertionError("unmatched family was scored")):
            counts = aggregate([case], lambda q: proof)["H2"]
        self.assertEqual((counts["n"], counts["gold_scored"], counts["gold_missing"], counts["gold_outside_family"]), (1, 0, 0, 1))
