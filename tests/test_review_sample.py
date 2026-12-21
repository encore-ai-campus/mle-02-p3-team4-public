"""사람 검수 표본 만들기와 일치율 계산 (임시 파일만 사용, 실제 데이터 없이)."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import review_sample as rs  # noqa: E402


def rows(n):
    out = []
    for i in range(n):
        core = "CRITIQUES|COMPARES" if i % 2 == 0 else "BACKGROUND"
        out.append({"edge": str(i), "citing_title": f"A{i}", "cited_title": f"B{i}", "evidence_sentence": f"s{i}",
                    "all_contexts": f"s{i} || t{i}", "llm_labels": core, "claude_판단_1219": "BACKGROUND"})
    return out


class PickTest(unittest.TestCase):
    def test_only_core_rows_and_deterministic(self):
        a = rs.pick(rows(40), 10, 1)
        b = rs.pick(rows(40), 10, 1)
        self.assertEqual([r["edge"] for r in a], [r["edge"] for r in b])
        self.assertTrue(all(int(r["edge"]) % 2 == 0 for r in a))     # 핵심 라벨은 짝수 행에만 있다
        self.assertEqual(len(a), 10)

    def test_small_pool_is_not_oversampled(self):
        self.assertEqual(len(rs.pick(rows(6), 60, 1)), 3)


class MakeTest(unittest.TestCase):
    def test_blind_sheet_has_no_label_columns(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "review.csv"
            with open(src, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows(1)[0].keys()))
                w.writeheader()
                w.writerows(rows(20))
            old = rs.REVIEW
            rs.REVIEW = src
            try:
                out = Path(d) / "sample.csv"
                n = rs.make(4, 7, out)
            finally:
                rs.REVIEW = old
            self.assertEqual(n, 4)
            header = out.read_text(encoding="utf-8-sig").splitlines()[0]
            for hidden in ("llm_labels", "claude", "판단"):
                self.assertNotIn(hidden, header)
            for r in rs.read(out):
                self.assertEqual(r["human_label"], "")


class AgreementTest(unittest.TestCase):
    def test_counts(self):
        human = {"1": {"CRITIQUES"}, "2": {"BACKGROUND"}, "3": set()}
        other = {"1": {"CRITIQUES", "COMPARES"}, "2": {"BACKGROUND"}, "3": {"USES"}}
        r = rs.agreement(human, other)
        self.assertEqual(r["n"], 2)                                  # 사람이 안 채운 3번은 뺀다
        self.assertAlmostEqual(r["exact"], 0.5)
        self.assertAlmostEqual(r["core_set"], 1.0)
        self.assertAlmostEqual(r["overlap"], 1.0)

    def test_empty(self):
        self.assertEqual(rs.agreement({"1": set()}, {"1": {"USES"}}), {"human_n": 0, "n": 0})

    def test_human_label_without_model_coverage(self):
        for other in ({}, {"1": set()}):
            self.assertEqual(rs.agreement({"1": {"NO_CONTEXT"}}, other), {"human_n": 1, "n": 0})


if __name__ == "__main__":
    unittest.main()
