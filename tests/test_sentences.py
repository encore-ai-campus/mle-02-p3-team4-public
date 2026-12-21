import unittest

from lineage.evidence import evidence_table, shown_sentences
from lineage.search import structural_rank


def edge(cid, text, source="graph_hop1", kind="citation_edge"):
    return {"id": "E:a>b", "kind": kind, "source": source, "citing": "A", "cited": "B", "labels": [], "text": text,
            "sentences": [{"cid": cid, "text": text}]}


class SentenceTest(unittest.TestCase):
    def test_merged_evidence_keeps_each_cid(self):
        first, second = edge("a>b#0", "first sentence"), edge("a>b#1", "second", "vector", "citation_sentence")
        merged = structural_rank([first, second], [])
        self.assertEqual([s["cid"] for s in merged[0]["sentences"]], ["a>b#0", "a>b#1"])
        self.assertEqual(len(first["sentences"]), 1)

    def test_only_sentences_the_model_saw(self):
        e = edge("a>b#0", "x" * 500)
        e["text"] += " / hidden tail sentence"
        e["sentences"].append({"cid": "a>b#1", "text": "hidden tail sentence"})
        self.assertEqual([s["cid"] for s in shown_sentences(e)], ["a>b#0"])
        entries = {}
        evidence_table([e], entries=entries)
        self.assertIs(entries[1], e)
