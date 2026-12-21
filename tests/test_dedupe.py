import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from load_neo4j import dedupe, merge_labels  # noqa: E402


def row(pid, title, refs=(), cited_by=0, role="follow_up"):
    return {"pid": pid, "title": title, "refs_internal": list(refs), "cited_by": cited_by, "role": role}


class DedupeTest(unittest.TestCase):
    def test_same_s2_id_merges_different_titles(self):
        rows = [row("W1", "Search Augmented Learning"), row("2305.00001", "NAME: Search Augmented Learning"),
                row("2401.00002", "Citer", refs=["W1", "2305.00001"])]
        s2 = {"papers": [{"pid": "W1", "s2": "x"}, {"pid": "2305.00001", "s2": "x"}],
              "edges": [{"citing": "2401.00002", "cited": "W1", "contexts": ["a", "b"]},
                        {"citing": "2401.00002", "cited": "2305.00001", "contexts": []}]}
        keep, out, alias = dedupe(rows, s2)
        self.assertEqual(alias, {"W1": "2305.00001"})
        self.assertEqual([r["pid"] for r in keep], ["2305.00001", "2401.00002"])
        self.assertEqual(keep[1]["refs_internal"], ["2305.00001"])
        self.assertEqual([(e["cited"], e["contexts"]) for e in out["edges"]], [("2305.00001", ["a", "b"])])
        self.assertEqual(keep[0]["merged_pids"], ["W1"])

    def test_title_and_s2_groups_join(self):
        rows = [row("2301.00001", "A"), row("W2", "A"), row("W3", "B")]
        s2 = {"papers": [{"pid": "W2", "s2": "x"}, {"pid": "W3", "s2": "x"}], "edges": []}
        _, _, alias = dedupe(rows, s2)
        self.assertEqual(alias, {"W2": "2301.00001", "W3": "2301.00001"})

    def test_missing_title_or_s2_id_does_not_merge(self):
        rows = [row("W1", ""), row("W2", ""), row("W3", "C"), row("W4", "D")]
        s2 = {"papers": [{"pid": "W3", "s2": None}, {"pid": "W4", "s2": None}], "edges": []}
        self.assertEqual(dedupe(rows, s2)[2], {})

    def test_reviewed_label_survives_merge(self):
        labels = {("P", "2305.1"): {"claude_checked": ""}, ("P", "W1"): {"claude_checked": "Y"}}
        for items in (labels, dict(reversed(list(labels.items())))):
            self.assertEqual(merge_labels(items, {"W1": "2305.1"}), {("P", "2305.1"): {"claude_checked": "Y"}})


if __name__ == "__main__":
    unittest.main()
