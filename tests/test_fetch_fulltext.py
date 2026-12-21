"""fetch_fulltext: 허용 사이트만 받고, 연속 차단 시 멈추고, 받은 파일은 건너뛴다 (모의 통신·임시 폴더, 실제 요청 없음)."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_fulltext as ff  # noqa: E402


def openalex(*urls):
    return json.dumps({"locations": [{"pdf_url": u} for u in urls]}).encode()


class OpenPdfUrlTest(unittest.TestCase):
    def pick(self, *urls):
        with mock.patch.object(ff, "get", return_value=openalex(*urls)):
            return ff.open_pdf_url("W1")

    def test_allowed_academic_hosts_https_only(self):
        self.assertEqual(self.pick("https://aclanthology.org/x.pdf"), "https://aclanthology.org/x.pdf")
        self.assertEqual(self.pick("https://www.arxiv.org/pdf/1"), "https://www.arxiv.org/pdf/1")        # 하위 도메인
        self.assertEqual(self.pick(None, "https://ojs.aaai.org/a.pdf"), "https://ojs.aaai.org/a.pdf")     # 앞의 빈 값은 건너뜀

    def test_rejects_http_other_hosts_and_lookalikes(self):
        for url in ("http://arxiv.org/pdf/1", "https://evil.example/arxiv.org/x.pdf", "https://notarxiv.org/x.pdf",
                    "https://arxiv.org.evil.com/x.pdf", "ftp://arxiv.org/x", ""):
            with self.subTest(url=url):
                self.assertIsNone(self.pick(url))

    def test_no_locations(self):
        with mock.patch.object(ff, "get", return_value=b"{}"):
            self.assertIsNone(ff.open_pdf_url("W1"))

    def test_work_id_is_url_quoted(self):
        with mock.patch.object(ff, "get", return_value=b"{}") as get:
            ff.open_pdf_url("a/b c")
        self.assertIn("a/b%20c", get.call_args.args[0])
        self.assertIn("select=locations", get.call_args.args[0])


class FileOfTest(unittest.TestCase):
    def test_slash_pids_are_flattened(self):
        self.assertEqual(ff.file_of("cs/0501001").name, "cs_0501001.pdf")
        self.assertEqual(ff.file_of("2401.00001").parent.name, "pdf")


class MainTest(unittest.TestCase):
    def run_main(self, pids, get, existing=()):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "pdf").mkdir()
            for pid in existing:
                (out / "pdf" / f"{pid}.pdf").write_bytes(b"%PDF-old")
            sleeps = []
            with mock.patch.object(ff, "OUT", out), mock.patch.object(ff, "load_body_scope", return_value=pids), \
                    mock.patch.object(ff, "get", get), mock.patch.object(ff.time, "sleep", sleeps.append), mock.patch.object(ff.logging, "basicConfig"), \
                    contextlib.redirect_stdout(io.StringIO()):
                ff.main()
            log = json.loads((out / "download_log.json").read_text(encoding="utf-8"))
            files = {p.name: p.read_bytes() for p in (out / "pdf").iterdir()}
        return log, files, sleeps

    def test_empty_scope_downloads_nothing(self):
        with mock.patch.object(ff, "load_body_scope", return_value=[]):
            with self.assertRaises(SystemExit) as stop:
                ff.main()
        self.assertIn("BODY_SCOPE", str(stop.exception.code))

    def test_downloads_validates_pdf_magic_and_skips_existing(self):
        responses = {"https://export.arxiv.org/pdf/2401.00001": b"%PDF-1.7 ok", "https://export.arxiv.org/pdf/2401.00002": b"<html>"}
        get = mock.Mock(side_effect=lambda url: responses[url])
        log, files, sleeps = self.run_main(["2401.00001", "2401.00002", "2401.00003"], get, existing=["2401.00003"])
        self.assertEqual(log, {"2401.00001": "ok", "2401.00002": "not_pdf_or_too_big", "2401.00003": "ok"})
        self.assertEqual(files["2401.00001.pdf"], b"%PDF-1.7 ok")
        self.assertNotIn("2401.00002.pdf", files)                                        # PDF 가 아니면 저장하지 않는다
        self.assertEqual(files["2401.00003.pdf"], b"%PDF-old")                           # 기존 파일은 그대로
        self.assertEqual(get.call_count, 2)                                              # 받은 것은 다시 받지 않는다
        self.assertIn(ff.DELAY, sleeps)                                                  # 요청 간격을 지킨다

    def test_oversized_pdf_is_not_saved(self):
        big = b"%PDF-" + b"0" * ff.MAX_BYTES
        log, files, _ = self.run_main(["2401.00001"], mock.Mock(return_value=big))
        self.assertEqual((log["2401.00001"], files), ("not_pdf_or_too_big", {}))

    def test_five_consecutive_blocks_stop_the_run(self):
        def blocked(url):
            raise urllib.error.HTTPError(url, 429, "slow down", {}, None)
        pids = [f"2401.0000{i}" for i in range(1, 9)]
        get = mock.Mock(side_effect=blocked)
        log, _, sleeps = self.run_main(pids, get)
        self.assertEqual(get.call_count, 5)
        self.assertEqual(list(log.values()), ["http_429"] * 5)
        self.assertIn(30, sleeps)                                                        # 차단되면 쉬었다 간다

    def test_other_http_error_and_network_error_do_not_stop(self):
        calls = iter([urllib.error.HTTPError("u", 404, "nf", {}, None), TimeoutError("t"), b"%PDF-ok"])

        def get(url):
            value = next(calls)
            if isinstance(value, Exception):
                raise value
            return value
        log, files, _ = self.run_main(["2401.00001", "2401.00002", "2401.00003"], get)
        self.assertEqual(log, {"2401.00001": "http_404", "2401.00002": "TimeoutError", "2401.00003": "ok"})

    def test_non_arxiv_pid_uses_openalex_and_missing_pdf_is_recorded(self):
        get = mock.Mock(return_value=openalex("https://example.com/x.pdf"))
        log, _, _ = self.run_main(["W123"], get)
        self.assertEqual(log, {"W123": "no_open_pdf"})


if __name__ == "__main__":
    unittest.main()
