import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from load_fulltext import check_replace, load, replace_plan  # noqa: E402


class FakeResult:
    def __init__(self, row):
        self.row = row

    def single(self):
        return self.row


class FakeSession:
    """DB 에 쓰지 않는 가짜 세션. 실행한 질의를 순서대로 모은다."""

    def __init__(self, stale=0, embedded=0, tokens=0, papers=0):
        self.plan = {"stale": stale, "embedded": embedded, "tokens": tokens, "papers": papers}
        self.queries = []

    def run(self, query, **params):
        self.queries.append(query)
        return FakeResult(self.plan if "count(c) AS stale" in query else {})


CHUNKS = [{"chunk_id": "p_1", "pid": "p", "chunk_no": 1, "page": 1, "end_page": 1, "start": 0, "end": 5, "section": "",
           "text": "hello", "hash": "h", "tokens": 2}]
DOCS = [{"pid": "p", "status": "ok", "version": "v1", "canonical_url": "u", "data_source_id": "d", "doc_key": "k",
         "doc_kind": "paper", "event_date": "2020-01-01", "hash": "x", "artifact_id": "a",
         "pages": [{"page": 1, "start": 0, "end": 5, "text": "hello", "hash": "h", "file_page_no": 1}]}]


class CheckReplaceTest(unittest.TestCase):
    def test_nothing_to_delete_is_always_fine(self):
        check_replace({"stale": 0, "embedded": 0, "tokens": 0, "papers": 0}, 10, False, False)

    def test_stale_chunks_need_replace(self):
        with self.assertRaises(SystemExit) as e:
            check_replace({"stale": 3, "embedded": 0, "tokens": 0, "papers": 1}, 10, False, False)
        self.assertIn("--replace", str(e.exception))

    def test_replace_without_embeddings_is_allowed(self):
        check_replace({"stale": 3, "embedded": 0, "tokens": 0, "papers": 1}, 10, True, False)

    def test_embedded_chunks_need_the_extra_option_and_cost_is_shown(self):
        plan = {"stale": 3, "embedded": 3, "tokens": 1_000_000, "papers": 2}
        with self.assertRaises(SystemExit) as e:
            check_replace(plan, 10, True, False)
        msg = str(e.exception)
        self.assertIn("--allow-delete-embedded", msg)
        self.assertIn("$0.0200", msg)
        check_replace(plan, 10, True, True)                       # 둘 다 주면 통과

    def test_empty_result_never_deletes_even_with_both_options(self):
        plan = {"stale": 279, "embedded": 279, "tokens": 65_000, "papers": 6}
        with self.assertRaises(SystemExit) as e:
            check_replace(plan, 0, True, True)
        self.assertIn("0개", str(e.exception))


class LoadOrderTest(unittest.TestCase):
    def test_refused_load_runs_no_delete_and_no_write(self):
        s = FakeSession(stale=5, embedded=5, tokens=100, papers=1)
        with self.assertRaises(SystemExit):
            load(s, DOCS, CHUNKS, True, False)
        self.assertFalse(any("DELETE" in q or "MERGE (c:Chunk" in q for q in s.queries))

    def test_deletes_run_after_the_new_chunks_are_written(self):
        s = FakeSession(stale=5, embedded=0)
        load(s, DOCS, CHUNKS, True, False)
        write = max(i for i, q in enumerate(s.queries) if "MERGE (c:Chunk" in q)
        deletes = [i for i, q in enumerate(s.queries) if "DETACH DELETE" in q]
        self.assertEqual(len(deletes), 2)
        self.assertTrue(all(i > write for i in deletes))

    def test_replace_plan_reads_only(self):
        s = FakeSession(stale=2)
        self.assertEqual(replace_plan(s, CHUNKS)["stale"], 2)
        self.assertFalse(any("DELETE" in q for q in s.queries))


if __name__ == "__main__":
    unittest.main()
