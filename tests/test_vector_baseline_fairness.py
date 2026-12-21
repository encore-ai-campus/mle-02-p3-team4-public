"""벡터 단독 기준선도 동일한 코퍼스에 접근하는지 확인(모의 DB, API 없음)."""
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import vector_only_baseline as vb  # noqa: E402
from lineage import evidence, graph  # noqa: E402


class BaselineTest(unittest.TestCase):
    def test_context_paper_and_body(self):
        ctx = {"citing_id": "a", "cited_id": "b", "citing": "A", "cited": "B", "labels": [],
               "text": "sample", "cid": "s1", "score": .9}
        paper = {"id": "a", "title": "A", "year": 2020, "summary": "abstract sample", "score": .8}
        body = {"chunk_id": "b-1", "pid": "b", "title": "B", "page": 2, "end_page": 2,
                "section": "Method", "url": "https://example.com", "text": "method sample", "score": .8}
        with mock.patch.object(vb, "embed", return_value=[[1]]), \
                mock.patch.object(vb.hs, "body_ready", return_value=True), \
                mock.patch.object(graph, "fetch", side_effect=[[ctx], [paper], [body]]) as fetch:
            result = vb.vector_search(None, "question")
        self.assertEqual([e["id"] for e in result["evidence"]], ["E:a>b", "P:a", "C:b-1"])
        self.assertEqual([c.args[2] for c in fetch.call_args_list], [graph.VECTOR_CTX, graph.VECTOR_PAPER, graph.VECTOR_CHUNK])
        self.assertIn("abstract sample", evidence.describe(result["evidence"][1]))
        self.assertEqual(result["evidence"][0]["sentences"][0]["cid"], "s1")

    def test_restores_search_on_error(self):
        saved = vb.hs.search
        progress = mock.Mock()
        progress.get.side_effect = RuntimeError("mock failure")
        with mock.patch.object(vb, "load", return_value=[{"id": "x"}]):
            with self.assertRaises(RuntimeError):
                vb.graph_eval(None, 1, progress)
        self.assertIs(vb.hs.search, saved)


if __name__ == "__main__":
    unittest.main()
