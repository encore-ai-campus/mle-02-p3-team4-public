"""Run the real review CLI in a disposable synthetic checkout, never on label data."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "review_sample.py"


class ReviewSampleCliTest(unittest.TestCase):
    def run_compare(self, sample_rows, review_rows, old_rows=None):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "scripts").mkdir()
            script = shutil.copyfile(SCRIPT, root / "scripts" / SCRIPT.name)
            base = root / "data_private" / "expanded"
            base.mkdir(parents=True)

            def write(name, header, rows):
                with (base / name).open("w", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(header)
                    writer.writerows(rows)

            write("human_review_sample_blind.csv", ("edge", "human_label"), sample_rows)
            write("citation_labels_review.csv", ("edge", "llm_labels", "claude_판단_1219"), review_rows)
            if old_rows is not None:
                write("citation_labels_claude_20261217.csv", ("edge", "claude_labels_20261217"), old_rows)
            args = [sys.executable, "-B", "-S", str(script), "compare"]
            default = subprocess.run(args, text=True, capture_output=True, check=True).stdout
            explicit = subprocess.run(args + ["--sample", str(base / "human_review_sample_blind.csv")],
                                      text=True, capture_output=True, check=True).stdout
            self.assertEqual(default, explicit)
            return default

    def test_denominators_use_coverage_and_no_context_is_a_real_label(self):
        out = self.run_compare(
            [("1", "CRITIQUES"), ("2", "NO_CONTEXT"), ("3", "EXTENDS"), ("4", "")],
            [("1", "CRITIQUES", " | "), ("2", "NO_CONTEXT", "NO_CONTEXT"), ("3", "", "CRITIQUES"),
             ("4", "EXTENDS", "EXTENDS")],
            [("1", "CRITIQUES"), ("2", " "), ("4", "EXTENDS")],
        )
        self.assertIn("사람 vs API: 비교 가능 2/3건 · 완전일치 2/2건", out)
        self.assertIn("사람 vs Claude 12-17: 비교 가능 1/3건 · 완전일치 1/1건", out)
        self.assertIn("사람 vs Claude 12-19: 비교 가능 2/3건 · 완전일치 1/2건", out)

    def test_no_coverage_and_no_human_labels_are_distinct(self):
        missing = self.run_compare([("1", "CRITIQUES")], [("1", "", "")])
        self.assertEqual(missing.count("비교 가능 0/1건 · 대응하는 모델 판정 없음"), 3)
        empty = self.run_compare([("1", "  ")], [("1", "CRITIQUES", "NO_CONTEXT")])
        self.assertEqual(empty.count("사람 판정 0건 (비교 불가)"), 3)
