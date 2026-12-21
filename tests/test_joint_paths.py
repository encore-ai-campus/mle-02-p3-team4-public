"""Question gate, directed paired provenance and fixed slot mechanics."""
import unittest
from unittest.mock import patch

from lineage.joint_paths import mix_bundles, normalized_anchors, pair_rank, promote


def edge(anchor, neighbor, citing, cited, source=None, labels=()):
    return {"anchor": anchor, "neighbor": neighbor, "citing": citing, "cited": cited, "title": "",
            "labels": labels,
            "sentences": [{"cid": source or f"{citing}>{cited}#0", "text": "Evidence discusses comparison retriever"}]}


class JointPathsTest(unittest.TestCase):
    def test_link_longest_normalized_alias_first_by_appearance(self):
        aliases = {"RAG": "1", "Self-RAG": "2", "REALM": "3"}
        self.assertEqual(normalized_anchors("self rag가 realm을 쓰나요? RAG는?", aliases), ["2", "3", "1"])

    def test_fake_second_context_and_mixed_direction_not_promoted(self):
        ab = edge("a", "b", "a", "b")
        real = edge("b", "c", "b", "c")
        fake = edge("b", "d", "b", "d", source="a>b#0")
        mixed = edge("b", "e", "e", "b")
        fetch = lambda ids: [e for e in (ab, real, fake, mixed) if e["anchor"] in ids]
        self.assertEqual(pair_rank("어떤 논문을 사용한 방법인지 두 단계로 확인", ["a"], fetch),
                         [("E:a>b", "E:b>c")])

    def test_reverse_discovery_preserves_direction_and_pair_slot_is_atomic(self):
        reverse = [edge("c", "b", "b", "c"), edge("b", "a", "a", "b")]
        pairs = pair_rank("누가 인용한 논문인지 두 단계로 확인", ["c"],
                          lambda ids: [e for e in reverse if e["anchor"] in ids])
        self.assertEqual(pairs, [("E:a>b", "E:b>c")])
        self.assertEqual(mix_bundles(["x", "y", "z"], pairs, cap=4, slots=1), ["x", "y", "z"])
        self.assertEqual(mix_bundles(["x", "y", "z"], pairs, cap=5, slots=2), ["x", "y", "z", "E:a>b", "E:b>c"])

    def test_nonpath_query_returns_base_without_db_read(self):
        with patch("lineage.joint_paths.graph.fetch", side_effect=AssertionError("unexpected DB access")):
            self.assertEqual(promote(None, "이 논문의 제목은?", ["p"], {}, ["x", "y"], {}, 1), ["x"])
