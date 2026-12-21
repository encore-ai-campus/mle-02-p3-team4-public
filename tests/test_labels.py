import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from load_neo4j import reviewed_labels, split_labels  # noqa: E402


class LabelTest(unittest.TestCase):
    def test_human_wins_and_others_are_kept(self):
        lab = {"claude_checked": "Y", "claude_labels": "USES", "rule_labels": "BACKGROUND", "human_label": "CRITIQUES"}
        got = split_labels(lab, [], [])
        self.assertEqual((got["labels"], got["label_source"]), (["CRITIQUES"], "human"))
        self.assertEqual((got["labels_claude"], got["labels_rule"]), (["USES"], ["BACKGROUND"]))

    def test_without_review_claude_then_rule(self):
        checked = split_labels({"claude_checked": "Y", "claude_labels": "USES", "rule_labels": "BACKGROUND"}, [], [])
        self.assertEqual(checked["label_source"], "claude")
        unchecked = split_labels({"claude_checked": "", "claude_labels": "COMPARES"}, [], [])
        self.assertEqual((unchecked["labels"], unchecked["label_source"]), (["COMPARES"], "rule"))
        self.assertEqual(split_labels({}, [], [])["labels"], ["NO_CONTEXT"])

    def test_review_row(self):
        self.assertEqual(reviewed_labels({"human_label": "", "human_ok": "", "llm_labels": "USES"}), "")
        self.assertEqual(reviewed_labels({"human_label": "", "human_ok": "Y", "llm_labels": "USES"}), "USES")
        self.assertEqual(reviewed_labels({"human_label": "EXTENDS", "human_ok": "N", "llm_labels": "USES"}), "EXTENDS")
