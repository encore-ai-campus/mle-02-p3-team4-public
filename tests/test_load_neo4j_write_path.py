"""load_neo4j.load / verify 를 모의 세션으로 확인한다: 적재는 MERGE 만 쓰고 삭제를 하지 않으며, 묶음 크기를 지킨다. DB 접속 없음."""
import contextlib
import io
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import load_neo4j  # noqa: E402


class Result:
    def __init__(self, rows=None):
        self.rows = rows or []

    def data(self):
        return self.rows

    def single(self):
        return self.rows[0] if self.rows else None


class RecordingSession:
    """session.run 의 질의와 인자를 기록한다."""

    def __init__(self):
        self.calls = []

    def run(self, query, **params):
        self.calls.append((query, params))
        if "RETURN l, n" in query:
            return Result([{"l": "Paper", "n": 2}])
        if "RETURN count(c) AS n" in query:
            return Result([{"n": 1}])
        return Result()



class FakeTx:
    def __init__(self, counts):
        self.counts = counts

    def run(self, query, **params):
        key = next(k for k in ("CitationContext {project:$t}) WHERE NOT", "Paper {project:$t}) RETURN", ":Author {project:$t}) RETURN",
                               "(:Author {project:$t})-[r:AUTHORED]", "(:Paper {project:$t})-[r:CITES]", "CitationContext {project:$t}) RETURN")
                   if k in query)
        return Result([{"n": self.counts[key]}])


class ChunksTest(unittest.TestCase):
    def test_batches_cover_all_rows_in_order(self):
        rows = list(range(4500))
        parts = list(load_neo4j.chunks(rows))
        self.assertEqual([len(p) for p in parts], [2000, 2000, 500])
        self.assertEqual([x for p in parts for x in p], rows)
        self.assertEqual(list(load_neo4j.chunks([])), [])
        self.assertEqual(list(load_neo4j.chunks([1, 2, 3], 2)), [[1, 2], [3]])


class LoadWriteTest(unittest.TestCase):
    def run_load(self, n_papers=2, n_ctx=2):
        s = RecordingSession()
        papers = [{"pid": f"p{i}"} for i in range(n_papers)]
        authors = [{"aid": "x", "name": "n", "s2_id": None, "pid": "p0", "position": 1}]
        cites = [{"citing": "p0", "cited": "p1"}]
        contexts = [{"cid": f"c{i}", "citing": "p0", "cited": "p1", "text": "t", "idx": i} for i in range(n_ctx)]
        with contextlib.redirect_stdout(io.StringIO()):
            load_neo4j.load(s, papers, authors, cites, contexts)
        return s

    def test_only_merge_and_constraints_never_delete(self):
        s = self.run_load()
        for query, _ in s.calls:
            self.assertIsNone(re.search(r"\b(DELETE|DETACH|REMOVE|DROP)\b", query, re.I), query)
        merges = [q for q, _ in s.calls if "MERGE" in q]
        self.assertEqual(len(merges), 4)                                                # 논문·저자·인용·인용 문장
        constraints = [q for q, _ in s.calls if q.startswith("CREATE CONSTRAINT")]
        self.assertEqual(len(constraints), 3)
        self.assertTrue(all("IF NOT EXISTS" in q for q in constraints))

    def test_project_tag_is_set_and_big_input_is_batched(self):
        s = self.run_load(n_papers=2, n_ctx=4100)
        tagged = [p for q, p in s.calls if "MERGE (p:Paper" in q]
        self.assertEqual(tagged[0]["t"], load_neo4j.TAG)
        ctx_batches = [p["rows"] for q, p in s.calls if "MERGE (c:CitationContext" in q]
        self.assertEqual([len(b) for b in ctx_batches], [2000, 2000, 100])

    def test_tag_is_the_documented_project_name(self):
        self.assertEqual(load_neo4j.TAG, "paper_lineage")


class VerifyTest(unittest.TestCase):
    ROWS = dict(papers=[{"pid": "a"}, {"pid": "b"}], authors=[{"aid": "x", "pid": "a"}, {"aid": "x", "pid": "b"}],
                cites=[{"citing": "a", "cited": "b"}], contexts=[{"cid": "a>b#0"}, {"cid": "a>b#0"}])

    class Session:
        def __init__(self, counts):
            self.counts = counts

        def execute_read(self, fn):
            return fn(FakeTx(self.counts))

    def counts(self, **over):
        base = {"Paper {project:$t}) RETURN": 2, ":Author {project:$t}) RETURN": 1, "(:Author {project:$t})-[r:AUTHORED]": 2,
                "(:Paper {project:$t})-[r:CITES]": 1, "CitationContext {project:$t}) RETURN": 1,
                "CitationContext {project:$t}) WHERE NOT": 0}
        return base | over

    def test_matching_counts_ok_and_duplicates_are_counted_once(self):
        result = load_neo4j.verify(self.Session(self.counts()), **self.ROWS)
        self.assertTrue(all(r["ok"] for r in result), result)
        self.assertEqual({r["name"]: r["expected"] for r in result}["Author"], 1)          # 같은 저자 두 행은 1명
        self.assertEqual({r["name"]: r["expected"] for r in result}["CitationContext"], 1)

    def test_mismatch_and_dangling_context_flagged(self):
        result = load_neo4j.verify(self.Session(self.counts(**{"(:Paper {project:$t})-[r:CITES]": 0,
                                                                "CitationContext {project:$t}) WHERE NOT": 3})), **self.ROWS)
        bad = {r["name"] for r in result if not r["ok"]}
        self.assertEqual(bad, {"CITES", "근거 연결 없는 CitationContext"})


if __name__ == "__main__":
    unittest.main()
