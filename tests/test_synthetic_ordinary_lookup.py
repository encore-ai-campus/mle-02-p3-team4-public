"""Ordinary fictional body lookup: retrieval and exact source binding, not generation."""
import json
from pathlib import Path
import unittest

from lineage.evidence import claim_entries, entry_ref, evidence_table
from lineage.search import bm25_order

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_ordinary_lookup.json"


class SyntheticOrdinaryLookupTest(unittest.TestCase):
    def setUp(self):
        self.docs = json.loads(FIXTURE.read_text(encoding="utf-8"))["documents"]

    def lookup(self, question):
        indices = bm25_order(question, [doc["text"] for doc in self.docs])
        ranked = [self.docs[index] for index in indices]
        table = {}
        rendered, ids = evidence_table(ranked, limit=1, entries=table)
        return ranked, rendered, ids, table

    def test_ordinary_fact_selects_correct_page_and_preserves_cited_evidence(self):
        ranked, rendered, ids, table = self.lookup("MINTTEST의 관측 간격은 몇 분인가요?")
        self.assertEqual(ids, {1: "B:toy-01#p7#c0"})
        self.assertIn("측정 방법, 7쪽", rendered)
        self.assertIn("관측 간격은 7분", rendered)
        self.assertNotIn("3쪽", rendered)
        claim = {"evidence_ids": [ids[1]], "evidence_refs": [entry_ref(1, table[1])]}
        self.assertEqual(claim_entries(claim, ranked), [table[1]])
        self.assertIsNone(claim_entries(claim, [{**table[1], "page": 3}]))

    def test_unknown_query_or_evidence_has_no_source(self):
        ranked, rendered, ids, _ = self.lookup("UNKNOWNTEST의 관측 간격은 몇 분인가요?")
        self.assertEqual((ranked, rendered, ids), ([], "", {}))
        self.assertIsNone(claim_entries({"evidence_ids": ["B:unknown#p9#c0"]}, self.docs))
