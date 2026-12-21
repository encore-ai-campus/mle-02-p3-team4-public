"""검색 지표 계산: MRR 은 가장 높은 정답 순위, Recall@K 는 찾은 정답 비율."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import retrieval_metrics  # noqa: E402


class RetrievalMetricsTest(unittest.TestCase):
    def test_mrr_and_recall(self):
        m = retrieval_metrics.evaluate(["E:x>y", "E:a>b", "P:z", "E:c>d"], ["E:a>b", "E:c>d"])
        self.assertEqual((m["hit_rate"], m["mrr"]), (1.0, 0.5))
        self.assertEqual((m["recall@1"], m["recall@3"], m["recall@5"]), (0.0, 0.5, 1.0))

    def test_paper_gold_accepts_its_citation_evidence(self):
        self.assertEqual(retrieval_metrics.evaluate(["E:p1>p2"], ["P:p2"])["mrr"], 1.0)

    def test_nothing_found(self):
        self.assertEqual(retrieval_metrics.evaluate(["E:x>y"], ["E:a>b"])["mrr"], 0.0)


if __name__ == "__main__":
    unittest.main()
