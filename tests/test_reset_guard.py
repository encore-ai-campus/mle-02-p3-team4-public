import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from load_neo4j import check_allow_option, protected_counts, reset  # noqa: E402


class FakeResult:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows

    def single(self):
        return self.rows[0]


class FakeSession:
    """DB 에 아무것도 쓰지 않는 가짜 세션. 실행한 질의를 모아 둔다."""

    def __init__(self, chunks=0, pages=0, embedded=0):
        self.counts = {"chunks": chunks, "pages": pages, "embedded": embedded}
        self.queries = []
        self.deleted_rounds = 0

    def run(self, query, **params):
        self.queries.append(query)
        if "DETACH DELETE" in query:
            self.deleted_rounds += 1
            return FakeResult([{"n": 5 if self.deleted_rounds == 1 else 0}])      # 첫 묶음만 지우고 다음엔 0
        return FakeResult([self.counts])

    def deleted(self):
        return any("DETACH DELETE" in q for q in self.queries)


class ProtectedCountsTest(unittest.TestCase):
    def test_only_nonzero_are_reported(self):
        self.assertEqual(protected_counts(FakeSession()), {})
        self.assertEqual(protected_counts(FakeSession(chunks=279, pages=60, embedded=279)),
                         {"Chunk": 279, "Page": 60, "임베딩이 있는 노드": 279})
        self.assertEqual(protected_counts(FakeSession(embedded=3)), {"임베딩이 있는 노드": 3})

    def test_none_values_count_as_zero(self):
        s = FakeSession()
        s.counts = {"chunks": None, "pages": None, "embedded": None}              # 노드가 하나도 없을 때 sum 은 null
        self.assertEqual(protected_counts(s), {})


class ResetGuardTest(unittest.TestCase):
    def refuse(self, **counts):
        s = FakeSession(**counts)
        with self.assertRaises(SystemExit) as stop:
            reset(s)
        return s, str(stop.exception.code)

    def test_refuses_chunks_without_deleting_anything(self):
        s, msg = self.refuse(chunks=279)
        self.assertFalse(s.deleted())                                                # 삭제 질의가 한 번도 나가지 않음
        self.assertIn("Chunk 279개", msg)

    def test_refuses_pages_and_embeddings(self):
        for counts, text in (({"pages": 10}, "Page 10개"), ({"embedded": 4}, "임베딩이 있는 노드 4개")):
            s, msg = self.refuse(**counts)
            self.assertFalse(s.deleted())
            self.assertIn(text, msg)

    def test_message_explains_reason_and_both_ways_out(self):
        _, msg = self.refuse(chunks=1, embedded=1)
        self.assertIn("OpenAI 임베딩 비용", msg)                                       # 이유
        self.assertIn("--execute", msg)                                              # 라벨만 갱신하는 안전한 방법
        self.assertIn("--allow-delete-fulltext", msg)                                # 정말 지우는 방법

    def test_explicit_option_allows_delete(self):
        s = FakeSession(chunks=2, embedded=2)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            reset(s, allow_fulltext=True)
        self.assertTrue(s.deleted())
        self.assertIn("삭제 허용", out.getvalue())
        self.assertIn("Chunk 2개", out.getvalue())

    def test_nothing_protected_deletes_as_before(self):
        s = FakeSession()
        with contextlib.redirect_stdout(io.StringIO()):
            reset(s)
        self.assertTrue(s.deleted())
        self.assertEqual(s.deleted_rounds, 2)                                        # 5개 지우고, 0개가 나올 때까지

    def test_guard_runs_before_any_delete(self):
        s, _ = self.refuse(chunks=1)
        self.assertEqual(len(s.queries), 1)                                          # 점검 질의 하나뿐


class AllowOptionTest(unittest.TestCase):
    def test_only_with_rebuild_or_reset_only(self):
        for mode in ("rebuild", "reset_only"):
            check_allow_option(mode, True)
        for mode in ("dry_run", "verify", "execute"):
            with self.assertRaises(SystemExit):
                check_allow_option(mode, True)
            check_allow_option(mode, False)


if __name__ == "__main__":
    unittest.main()
