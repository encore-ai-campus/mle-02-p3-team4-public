"""build_vector_index: 임베딩 요청·대상 조회·대조·실행 흐름 (모의 연결·모의 임베딩, 유료 호출 없음).

지금 DB 에는 임베딩이 없으므로 이 스크립트가 시연·재평가의 선행 조건이다. 여기서는 안전장치(dry-run 기본,
DB 이름 확인, 호출 상한)와 쓰기 내용만 확인한다.
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

VECTOR = [0.1] * 1536

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_vector_index as bvi  # noqa: E402

ENV = {"NEO4J_URI": "neo4j://x", "NEO4J_USER": "u", "NEO4J_PASSWORD": "p", "OPENAI_API_KEY": "k", "NEO4J_DATABASE": "mydb"}


class Result:
    def __init__(self, rows=None):
        self.rows = rows or []

    def data(self):
        return self.rows

    def single(self):
        return self.rows[0]

    def consume(self):
        return None

    def __iter__(self):
        return iter(self.rows)


class FakeSession:
    """질의 내용으로 응답을 고르고 모든 run 을 기록하는 세션."""

    def __init__(self, ctx=3, papers=2, db="mydb"):
        self.ctx, self.papers, self.db = ctx, papers, db
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        self.calls.append((query, params))
        if "db.info" in query:
            return Result([{"name": self.db}])
        if "MATCH (n:CitationContext" in query and "elementId" in query:
            return Result([{"id": f"c{i}", "text": f"문장{i}"} for i in range(self.ctx)])
        if "MATCH (n:Paper" in query and "elementId" in query:
            return Result([{"id": f"p{i}", "text": f"논문{i}"} for i in range(self.papers)])
        if "AS total" in query:
            n = self.ctx if ":CitationContext" in query else self.papers
            return Result([{"total":n,"embedded":n,"wrong":0}])
        if "SHOW INDEXES" in query and any("CREATE VECTOR" in q for q, _ in self.calls):
            return Result([{"name": n, "state":"ONLINE", "type":"VECTOR", "entityType":"NODE",
                            "labelsOrTypes":[label], "properties":["embedding"], "options":{"indexConfig":
                            {"vector.dimensions":1536, "vector.similarity_function":"COSINE"}}}
                           for n,label in bvi.LABELS.items() if label != "Chunk"])
        return Result()

    def writes(self):
        return [q for q, _ in self.calls if "SET n.embedding" in q or "CREATE VECTOR INDEX" in q]


class FakeDriver:
    def __init__(self, session):
        self.session_obj = session

    def session(self, database=None):
        return self.session_obj

    def close(self):
        pass


def run_main(argv, session, embed=None):
    embed = embed or mock.Mock(side_effect=lambda texts: ([VECTOR for _ in texts], 10 * len(texts)))
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["build_vector_index", *argv]), mock.patch.dict("os.environ", ENV, clear=False), \
            mock.patch.object(bvi, "load_env"), mock.patch.object(bvi, "embed", embed), \
            mock.patch.object(bvi.GraphDatabase, "driver", return_value=FakeDriver(session)), \
            mock.patch.object(bvi.run_modes, "write_report") as report, mock.patch.object(bvi.run_modes, "usage_line"), \
            contextlib.redirect_stdout(out):
        try:
            bvi.main()
            error = None
        except SystemExit as stop:
            error = stop
    return embed, report, out.getvalue(), error


class EmbedTest(unittest.TestCase):
    def test_request_shape_and_ordering(self):
        body = {"data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}], "usage": {"total_tokens": 7}}
        response = mock.MagicMock()
        response.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
        with mock.patch.dict("os.environ", {"OPENAI_API_KEY": "k"}), mock.patch.object(bvi, "MODEL", "text-embedding-3-small"), \
                mock.patch.object(bvi.urllib.request, "urlopen", return_value=response) as urlopen:
            vectors, tokens = bvi.embed(["a", "b"])
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/embeddings")
        self.assertEqual(json.loads(request.data), {"model": "text-embedding-3-small", "input": ["a", "b"]})
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 30)
        self.assertEqual((vectors, tokens), ([[1.0], [2.0]], 7))                      # index 순서로 돌려준다


class TargetsVerifyTest(unittest.TestCase):
    def test_targets_skip_embedded_unless_forced(self):
        s = FakeSession()
        bvi.targets(s, force=False)
        bvi.targets(s, force=True)
        queries = [q for q, _ in s.calls]
        self.assertEqual(sum("embedding IS NULL" in q for q in queries), 2)           # 기본: 논문·문장 두 질의 모두 없는 것만
        self.assertEqual(sum("embedding IS NULL" not in q for q in queries), 2)       # --force: 전부
        self.assertTrue(all("SET" not in q and "CREATE" not in q for q in queries))   # 대상 조회는 읽기만

    def test_verify_reports_missing_wrong_dim_and_indexes(self):
        class S:
            def run(self, query, **params):
                if "SHOW INDEXES" in query:
                    return Result([{"name": "ctx_embedding"}])
                return Result([{"total": 5, "embedded": 0, "wrong": 0}])
        by_name = {c["name"]: c for c in bvi.verify(S(), 1536)}
        self.assertFalse(by_name["Paper 범위 및 임베딩"]["ok"])
        self.assertFalse(by_name["색인 ctx_embedding"]["ok"])
        self.assertFalse(by_name["색인 paper_embedding"]["ok"])


class MainFlowTest(unittest.TestCase):
    def test_default_is_dry_run_no_embedding_no_writes(self):
        s = FakeSession(ctx=250, papers=2)
        embed, report, out, error = run_main([], s)
        self.assertIsNone(error)
        embed.assert_not_called()
        self.assertEqual(s.writes(), [])
        self.assertIn("대상: 인용문장 250, 논문 2 | 예상 호출 4", out)                  # 250→3묶음 + 논문 1묶음
        self.assertEqual(report.call_args.args[2]["calls_planned"], 4)

    def test_execute_with_wrong_database_name_stops_before_any_call(self):
        s = FakeSession()
        embed, _, _, error = run_main(["--execute", "--confirm-database", "other"], s)
        self.assertIn("쓰기 중단", str(error.code))
        embed.assert_not_called()
        self.assertEqual(s.writes(), [])

    def test_execute_over_max_calls_stops_before_any_call(self):
        s = FakeSession(ctx=2500)
        embed, _, _, error = run_main(["--execute", "--confirm-database", "mydb", "--max-calls", "20"], s)
        self.assertIn("상한", str(error.code))
        embed.assert_not_called()

    def test_execute_embeds_in_batches_writes_vectors_and_creates_indexes(self):
        s = FakeSession(ctx=150, papers=3)
        embed, report, out, error = run_main(["--execute", "--confirm-database", "mydb", "--max-calls", "10"], s)
        self.assertIsNone(error)
        self.assertEqual([len(c.args[0]) for c in embed.call_args_list], [100, 50, 3])      # 문장 100+50, 논문 3
        writes = [(q, p) for q, p in s.calls if "SET n.embedding" in q]
        self.assertEqual(len(writes), 3)
        self.assertEqual(writes[0][1]["rows"][0], {"id": "c0", "v": VECTOR})
        indexes = [q for q, _ in s.calls if "CREATE VECTOR INDEX" in q]
        self.assertEqual(len(indexes), 2)
        self.assertTrue(all("`vector.dimensions`: 1536" in q and "cosine" in q and "IF NOT EXISTS" in q for q in indexes))
        self.assertIn("완료: 호출 3회", out)
        self.assertEqual(report.call_args.args[2]["calls"], 3)

    def test_invalid_api_batch_cannot_write_vectors_or_indexes(self):
        command = ["--execute", "--confirm-database", "mydb"]
        for malformed in ([VECTOR], [VECTOR, [0.1]], [VECTOR, [float("nan")] * 1536]):
            with self.subTest(second_length=len(malformed[-1])):
                session = FakeSession(ctx=2, papers=1)
                with self.assertRaises(ValueError):
                    run_main(command, session, mock.Mock(return_value=(malformed, 2)))
                self.assertEqual(session.writes(), [])

    def test_empty_project_has_no_calls_or_writes(self):
        session = FakeSession(ctx=0)
        embed, _, _, error = run_main(["--execute", "--confirm-database", "mydb"], session)
        self.assertIn("비어", str(error))
        self.assertEqual(session.writes(), [])
        embed.assert_not_called()

    def test_existing_wrong_schema_blocks_before_calls(self):
        session = FakeSession()
        normal_run = session.run
        session.run = lambda q, **p: (Result([{"name":"ctx_embedding","state":"ONLINE","type":"RANGE"}])
                                      if "SHOW INDEXES" in q else normal_run(q, **p))
        embed, _, _, error = run_main(["--execute", "--confirm-database", "mydb"], session)
        self.assertIn("스키마", str(error))
        self.assertEqual(session.writes(), [])
        embed.assert_not_called()

    def test_different_dimensions_are_rejected_before_connecting(self):
        with mock.patch.dict(ENV, {"OPENAI_EMBED_MODEL": "text-embedding-3-large"}), \
             mock.patch.object(bvi.GraphDatabase, "driver") as connect:
            embed, _, _, error = run_main(["--execute", "--confirm-database", "mydb"], FakeSession())
        self.assertIn("차원", str(error))
        embed.assert_not_called()
        connect.assert_not_called()

    def test_embeddings_cut_long_text_to_8000_chars(self):
        s = FakeSession(ctx=1, papers=1)
        normal_run = s.run
        s.run = lambda q, **p: (Result([{"name": "mydb"}]) if "db.info" in q else
                                Result([{"id": "c0", "text": "가" * 9000}]) if "CitationContext" in q and "elementId" in q else normal_run(q, **p))
        embed, *_ = run_main(["--execute", "--confirm-database", "mydb"], s)
        self.assertEqual(len(embed.call_args_list[0].args[0][0]), 8000)


if __name__ == "__main__":
    unittest.main()
