"""load_fulltext.add_embeddings / verify / main 의 안전장치 (모의 세션·모의 임베딩, 유료 호출 없음)."""
import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import load_fulltext as lf  # noqa: E402


class Result:
    def __init__(self, rows):
        self.rows = rows

    def data(self):
        return self.rows

    def single(self):
        return self.rows[0]


class EmbedSession:
    def __init__(self, todo):
        self.todo, self.calls = todo, []

    def run(self, query, **params):
        self.calls.append((query, params))
        return Result(self.todo if "c.embedding IS NULL" in query else [])


class AddEmbeddingsTest(unittest.TestCase):
    def todo(self, n, text="본문"):
        return [{"id": f"c{i}", "text": text} for i in range(n)]

    def run_it(self, todo):
        s = EmbedSession(todo)
        fake = mock.Mock(side_effect=lambda texts: [[0.5] * 3 for _ in texts])
        with mock.patch.object(lf, "embed", fake):
            lf.add_embeddings(s)
        return s, fake

    def test_batches_of_200_and_write_back_with_hash_and_model(self):
        s, fake = self.run_it(self.todo(450))
        self.assertEqual([len(c.args[0]) for c in fake.call_args_list], [200, 200, 50])
        writes = [p for q, p in s.calls if "SET c.embedding = r.v" in q]
        self.assertEqual(len(writes), 3)
        row = writes[0]["rows"][0]
        self.assertEqual((row["id"], row["v"], row["h"]), ("c0", [0.5] * 3, lf.sha("본문")))
        self.assertTrue(writes[0]["m"])

    def test_long_text_cut_to_6000_for_embedding_and_hash(self):
        s, fake = self.run_it(self.todo(1, "가" * 7000))
        self.assertEqual(len(fake.call_args.args[0][0]), 6000)
        self.assertEqual([p for q, p in s.calls if "SET c.embedding = r.v" in q][0]["rows"][0]["h"], lf.sha("가" * 6000))

    def test_nothing_to_embed_makes_no_api_call_but_still_ensures_indexes(self):
        s, fake = self.run_it([])
        fake.assert_not_called()
        queries = " ".join(q for q, _ in s.calls)
        for text in ("CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS", "CREATE FULLTEXT INDEX chunk_text IF NOT EXISTS",
                     "`vector.dimensions`: 1536", "'english'", "db.awaitIndexes"):
            self.assertIn(text, queries)

    def test_only_unembedded_chunks_of_this_project_are_selected_and_no_delete(self):
        s, _ = self.run_it([])
        select = next(q for q, _ in s.calls if "c.embedding IS NULL" in q)
        self.assertIn("project: $t", select)
        self.assertFalse(any("DELETE" in q for q, _ in s.calls))


class VerifySession:
    def __init__(self, counts):
        self.counts = counts

    def execute_read(self, fn):
        return fn(self)

    def run(self, query, **params):
        key = next(k for k in ("MATCH (n:Page", "UNWIND", "n.embedding IS NULL", "size(n.embedding)", "NOT ()-[:HAS_CHUNK]",
                               "MATCH (n:Chunk {project:$t}) RETURN") if k in query)
        return Result([{"n": self.counts[key]}])


class VerifyTest(unittest.TestCase):
    DOCS = [{"pages": [1, 2]}, {"pages": [3]}]
    CHUNKS = [{"chunk_id": f"c{i}", "hash": f"h{i}"} for i in range(5)]
    OK = {"MATCH (n:Page": 3, "UNWIND": 5, "n.embedding IS NULL": 0, "size(n.embedding)": 0, "NOT ()-[:HAS_CHUNK]": 0,
          "MATCH (n:Chunk {project:$t}) RETURN": 5}

    def test_all_match(self):
        result = lf.verify(VerifySession(self.OK), self.DOCS, self.CHUNKS)
        self.assertTrue(all(r["ok"] for r in result), result)
        self.assertEqual({r["name"]: r["expected"] for r in result}["Page"], 3)

    def test_missing_embeddings_and_stale_hash_flagged(self):
        result = lf.verify(VerifySession(self.OK | {"n.embedding IS NULL": 7, "UNWIND": 4}), self.DOCS, self.CHUNKS)
        self.assertEqual({r["name"] for r in result if not r["ok"]}, {"임베딩 없는 Chunk", "해시 일치 Chunk"})


class MainGuardTest(unittest.TestCase):
    def test_execute_with_empty_scope_stops_before_connecting(self):
        with mock.patch.object(sys, "argv", ["load_fulltext", "--execute", "--confirm-database", "x"]), \
                mock.patch.object(lf.config, "load_env"), mock.patch.object(lf.config, "BODY_SCOPE", frozenset()), \
                mock.patch.object(lf.GraphDatabase, "driver", side_effect=AssertionError("접속 금지")), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as stop:
                lf.main()
        self.assertIn("BODY_SCOPE", str(stop.exception.code))


    def test_execute_requires_key_and_compatible_model_before_connecting(self):
        argv = ["load_fulltext", "--execute", "--confirm-database", "x"]
        for settings, expected in (({}, "OPENAI_API_KEY"),
                                   ({"OPENAI_EMBED_MODEL": "text-embedding-3-large"}, "모델")):
            with self.subTest(expected=expected), mock.patch.object(sys, "argv", argv), \
                 mock.patch.dict("os.environ", settings, clear=True), mock.patch.object(lf.config, "load_env"), \
                 mock.patch.object(lf.config, "BODY_SCOPE", frozenset({"paper"})), \
                 mock.patch.object(lf.GraphDatabase, "driver", side_effect=AssertionError("접속 금지")), \
                 self.assertRaisesRegex(SystemExit, expected):
                lf.main()


    def test_local_plan_routes_early_without_environment_or_db(self):
        for scope in ("enabled", "seed"):
            with self.subTest(scope=scope), mock.patch.object(
                    sys, "argv", ["load_fulltext", "--local-plan", "--scope", scope]), \
                 mock.patch.object(lf.config, "load_env", side_effect=AssertionError("환경 파일 접근 금지")), \
                 mock.patch.object(lf.GraphDatabase, "driver", side_effect=AssertionError("DB 접속 금지")), \
                 mock.patch.object(lf, "local_plan", return_value=0) as plan, self.assertRaises(SystemExit) as exit:
                lf.main()
            self.assertEqual(exit.exception.code, 0)
            plan.assert_called_once_with(scope)

    def test_local_plan_rejects_mutating_options(self):
        for flags in (["--execute"], ["--verify"], ["--confirm-database", "x"], ["--replace"],
                      ["--allow-delete-embedded"]):
            with self.subTest(flags=flags), mock.patch.object(
                    sys, "argv", ["load_fulltext", "--local-plan", *flags]), \
                 mock.patch.object(lf, "local_plan", side_effect=AssertionError("실행하면 안 됨")), \
                 contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit:
                lf.main()
            self.assertEqual(exit.exception.code, 2)

    def test_disabled_cache_never_calls_tiktoken_download(self):
        from tiktoken_ext import openai_public

        with mock.patch.dict("os.environ", {"TIKTOKEN_CACHE_DIR": ""}), \
             mock.patch.object(openai_public, "load_tiktoken_bpe", side_effect=AssertionError("다운로드 금지")) as downloader, \
             self.assertRaisesRegex(SystemExit, "로컬 토크나이저"):
            lf.cached_local_encoder()
        downloader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
