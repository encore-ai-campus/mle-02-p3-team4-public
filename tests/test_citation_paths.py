import unittest

from lineage.citation_paths import bounded_paths, mix_path_ids


def relation(anchor, neighbor, citing, cited, confirmed=True):
    return {"anchor": anchor, "neighbor": neighbor, "citing": citing, "cited": cited,
            "title": "", "labels": ["USES"], "sentences": [{"cid": "src", "text": "origin"}] if confirmed else []}


class CitationPathsTest(unittest.TestCase):
    def test_three_step_orientation_kept_and_per_hop_context_explicit(self):
        network = [
            relation("a", "b", "a", "b"),
            relation("b", "a", "a", "b"),
            relation("b", "c", "c", "b"),
            relation("c", "b", "c", "b"),
            relation("c", "d", "c", "d", False),
        ]
        paths = bounded_paths(["a"], {"origin"}, str.split,
                              lambda ids: [e for e in network if e["anchor"] in ids])
        path = next(p for p in paths if p["paper_ids"] == ["a", "b", "c", "d"])
        self.assertEqual([h["id"] for h in path["hops"]], ["E:a>b", "E:c>b", "E:c>d"])
        self.assertEqual([h["traversed_with_citation"] for h in path["hops"]], [True, False, True])
        self.assertEqual([h["context_status"] for h in path["hops"]], ["linked", "linked", "unverified"])
        self.assertTrue(all(len(p["paper_ids"]) == len(set(p["paper_ids"])) for p in paths))

    def test_path_promotion_does_not_increase_candidate_cap(self):
        promoted = [{"hops": [{"id": "new"}, {"id": "second"}]}]
        self.assertEqual(mix_path_ids(["a", "b", "c"], promoted, head=1, cap=3), ["new", "a", "b"])
        self.assertEqual(mix_path_ids(["a", "b", "c"], promoted, head=0, cap=2), ["a", "b"])

    def test_no_anchors_do_not_expand(self):
        self.assertEqual(bounded_paths([], set(), str.split, lambda _: self.fail("should not fetch")), [])
