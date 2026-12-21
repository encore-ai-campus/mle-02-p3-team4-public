"""collect_papers / collect_expand 의 순수 함수와 재시도 (모의 통신, 실제 요청 없음)."""
import io
import json
import sys
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import collect_expand as ce  # noqa: E402
import collect_papers as cp  # noqa: E402


def http_error(code):
    return urllib.error.HTTPError("u", code, "x", {}, None)


def response(payload):
    r = mock.MagicMock()
    r.__enter__.return_value = io.BytesIO(json.dumps(payload).encode())
    return r


class AbstractTest(unittest.TestCase):
    def test_rebuild_from_inverted_index(self):
        self.assertEqual(cp.abstract_from_index({"world": [1], "Hello": [0], "again": [2, 4]}), "Hello world again again")
        self.assertEqual(cp.abstract_from_index(None), "")
        self.assertEqual(cp.abstract_from_index({}), "")

    def test_gaps_are_skipped(self):
        self.assertEqual(cp.abstract_from_index({"a": [0], "b": [3]}), "a b")


class HttpJsonTest(unittest.TestCase):
    def test_post_sends_json_body_and_header(self):
        with mock.patch.object(cp.urllib.request, "urlopen", return_value=response({"ok": 1})) as urlopen:
            self.assertEqual(cp.http_json("https://x", data={"a": 1}, headers={"X-K": "v"}), {"ok": 1})
        request = urlopen.call_args.args[0]
        self.assertEqual(json.loads(request.data), {"a": 1})
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(request.get_header("X-k"), "v")

    def test_retries_transient_codes_with_growing_wait_then_succeeds(self):
        calls = [http_error(429), http_error(503), response({"ok": 1})]
        sleeps = []
        with mock.patch.object(cp.urllib.request, "urlopen", side_effect=calls), mock.patch.object(cp.time, "sleep", sleeps.append):
            self.assertEqual(cp.http_json("https://x"), {"ok": 1})
        self.assertEqual(sleeps, [3, 6])

    def test_gives_up_after_tries_and_does_not_retry_other_codes(self):
        with mock.patch.object(cp.urllib.request, "urlopen", side_effect=http_error(500)) as urlopen, \
                mock.patch.object(cp.time, "sleep"):
            with self.assertRaises(urllib.error.HTTPError):
                cp.http_json("https://x", tries=3)
        self.assertEqual(urlopen.call_count, 3)
        with mock.patch.object(cp.urllib.request, "urlopen", side_effect=http_error(404)) as urlopen:
            with self.assertRaises(urllib.error.HTTPError):
                cp.http_json("https://x")
        self.assertEqual(urlopen.call_count, 1)


class ExpandHelpersTest(unittest.TestCase):
    def test_pid_prefers_arxiv_id_then_doi_then_openalex_id(self):
        self.assertEqual(ce.pid_of({"ids": {"arxiv": "https://arxiv.org/abs/2401.00001"}, "id": "https://openalex.org/W1"}), "2401.00001")
        self.assertEqual(ce.pid_of({"doi": "https://doi.org/10.48550/ARXIV.2402.12345", "id": "https://openalex.org/W2"}), "2402.12345")
        self.assertEqual(ce.pid_of({"id": "https://openalex.org/W3"}), "W3")

    def test_oa_get_adds_api_key_only_when_set_and_encodes_params(self):
        with mock.patch.object(ce, "http_json", return_value={}) as get:
            with mock.patch.dict("os.environ", {}, clear=True):
                ce.oa_get({"filter": "cites:W1|W2"})
            self.assertNotIn("api_key", get.call_args.args[0])
            self.assertIn("filter=cites:W1|W2", get.call_args.args[0])
            with mock.patch.dict("os.environ", {"OPENALEX_API_KEY": "kk"}, clear=True):
                ce.oa_get({"filter": "x"})
            self.assertIn("api_key=kk", get.call_args.args[0])

    def test_to_rows_shape(self):
        work = {"id": "https://openalex.org/W9", "ids": {}, "doi": None, "title": "T", "publication_year": 2023, "cited_by_count": 5,
                "primary_topic": {"display_name": "NLP"},
                "authorships": [{"author": {"display_name": f"A{i}", "id": f"https://openalex.org/A{i}"}} for i in range(15)],
                "referenced_works": ["https://openalex.org/W1", "https://openalex.org/W2"],
                "abstract_inverted_index": {"Hi": [0]}}
        row = ce.to_rows([(0.5, 3, work)], "expanded")[0]
        self.assertEqual((row["pid"], row["openalex"], row["role"], row["n_seed_links"], row["topic"]), ("W9", "W9", "expanded", 3, "NLP"))
        self.assertEqual(len(row["authors"]), 12)                                     # 저자는 앞 12명까지
        self.assertEqual(row["authors"][0], ["A0", "A0"])
        self.assertEqual(row["refs"], ["W1", "W2"])
        self.assertEqual(row["abstract"], "Hi")

    def test_to_rows_tolerates_missing_fields(self):
        row = ce.to_rows([(0, 0, {"id": "https://openalex.org/W5"})], "foundation")[0]
        self.assertEqual((row["pid"], row["topic"], row["authors"], row["refs"], row["abstract"]), ("W5", None, [], [], ""))


if __name__ == "__main__":
    unittest.main()
