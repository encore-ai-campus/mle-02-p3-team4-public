"""Conformance tests at the actual reasoner serialization boundary."""
import unittest

from lineage.evidence import evidence_table, shown_sentences


def edge(a, b, text, **kwargs):
    return {"kind": "citation_sentence", "id": f"E:{a}>{b}", "citing": a, "cited": b,
            "text": text, "sentences": [{"cid": f"{a}>{b}#0", "text": text}]} | kwargs


class PromptEvidenceBoundary(unittest.TestCase):
    def test_same_edge_path_metadata_not_a_second_original(self):
        first = edge("a", "b", "ORIGINAL ONE")
        path = first | {"kind": "path", "next": "→[USES] c"}
        entries = {}
        prompt, ids = evidence_table([path, first], entries=entries)
        self.assertEqual(list(ids.values()), ["E:a>b"])
        self.assertIn("→[USES] c", prompt)
        self.assertEqual([s["cid"] for s in shown_sentences(entries[1])], ["a>b#0"])
        reverse_prompt, _ = evidence_table([first, path])
        self.assertNotIn("→[USES] c", reverse_prompt)
        second = edge("b", "c", "DISTINCT SECOND ORIGINAL")
        entries = {}
        evidence_table([first, path, second], entries=entries)
        self.assertEqual([s["cid"] for e in entries.values() for s in shown_sentences(e)],
                         ["a>b#0", "b>c#0"])

    def test_later_sentence_is_ranked_with_entry_but_clipped_from_prompt(self):
        first, later = "EARLY ORIGINAL", "LATE ORIGINAL"
        value = edge("a", "b", first + " " + "x" * 420 + " " + later,
                     sentences=[{"cid": "a>b#0", "text": first}, {"cid": "a>b#1", "text": later}])
        entries = {}
        prompt, ids = evidence_table([value], entries=entries)
        self.assertIn("E:a>b", ids.values())
        self.assertIn(first, prompt)
        self.assertNotIn(later, prompt)
        self.assertEqual([s["cid"] for s in shown_sentences(entries[1])], ["a>b#0"])
