"""Check a real graph candidate with incomplete evidence using invented data."""
import json
from pathlib import Path
import unittest

from demo import find_paths
from lineage.citation_paths import bounded_paths
from lineage.local_path_view import path_evidence_status

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "synthetic_missing_context.json"


class SyntheticMissingContext(unittest.TestCase):
    def setUp(self):
        self.payload = json.loads(FIXTURE.read_text(encoding="utf-8"))

    def test_graph_candidate_survives_but_is_not_displayed_as_complete(self):
        records = [
            {**edge, "anchor": start, "neighbor": end, "title": self.payload["papers"][end]}
            for edge in self.payload["edges"]
            for a, b in [(edge["citing"], edge["cited"])]
            for start, end in ((a, b), (b, a))
        ]
        paths = bounded_paths(
            ["a"], set(), lambda text: set(text.split()),
            lambda ids: [record for record in records if record["anchor"] in ids],
        )
        exact = next(path for path in paths if path["paper_ids"] == ["a", "b", "c"])
        self.assertTrue(all(hop["traversed_with_citation"] for hop in exact["hops"]))
        self.assertEqual([len(hop["sentences"]) for hop in exact["hops"]], [1, 0])
        self.assertEqual(path_evidence_status(exact["hops"]), "missing_context")
        self.assertEqual(find_paths("a", "c", self.payload), [])

    def test_same_path_can_be_displayed_with_correct_pair_evidence(self):
        self.payload["edges"][1]["sentences"] = [
            {"cid": "b>c#0", "text": "가상 검토 연구는 가상 기초 연구를 참고했다."}
        ]
        paths = find_paths("a", "c", self.payload)
        self.assertEqual([path["paper_ids"] for path in paths], [["a", "b", "c"]])
        self.assertEqual(path_evidence_status(paths[0]["hops"]), "linked_in_direction")


if __name__ == "__main__":
    unittest.main()
