"""load_fulltext.build / source_of / read_pdf: 가짜 PDF 글로 문서·청크 만들기 (파일·DB·API 없음)."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import load_fulltext as lf  # noqa: E402

PAGE1 = ("arXiv:2401.00001v2 [cs.CL] 1 Jan 2024\nAbstract\n" + "We study retrieval. " * 20 +
         "\n1 Introduction\n" + "Retrieval helps generation a lot. " * 30)
PAGE2 = "Experiments\n" + "Results improve over baselines. " * 40


class FakePool:
    """ProcessPoolExecutor 대신: 같은 프로세스에서 map 한다."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, items, chunksize=1):
        return map(fn, items)


def fake_read(pages_by_pid):
    def read(pid):
        value = pages_by_pid[pid]
        return (pid, [], value) if isinstance(value, str) else (pid, value, None)
    return read


class FakeEncoding:
    """Only token-count plumbing is under test, not the vendor tokenizer."""

    def encode(self, text, *, disallowed_special):
        assert disallowed_special == ()
        return list(text.split())


def run_build(papers, pages_by_pid, skip=None):
    with mock.patch.object(lf.tiktoken, "get_encoding", return_value=FakeEncoding()) as get_encoding, \
            mock.patch.object(lf, "ProcessPoolExecutor", FakePool), mock.patch.object(lf, "read_pdf", fake_read(pages_by_pid)), \
            mock.patch.object(lf, "source_of", lambda paper, has_pdf: {"data_source_id": "arxiv" if has_pdf else "openalex", "doc_key": paper["pid"]}), \
            mock.patch.object(lf.chunking, "listed_exclusions", return_value=skip or {}):
        result = lf.build(papers)
        get_encoding.assert_called_once_with("cl100k_base")
        return result


class ShaAndSourceTest(unittest.TestCase):
    def test_sha_matches_hashlib(self):
        self.assertEqual(lf.sha("본문"), hashlib.sha256("본문".encode()).hexdigest())

    def test_source_of_arxiv_without_pdf_uses_openalex_and_derives_dates(self):
        got = lf.source_of({"pid": "2401.00001", "title": "T", "venue": "V", "url": "u"}, has_pdf=False)
        self.assertEqual((got["data_source_id"], got["canonical_url"], got["event_date"], got["artifact_id"]),
                         ("openalex", "https://arxiv.org/abs/2401.00001", "2024-01-01", None))

    def test_source_of_non_arxiv_keeps_own_url_and_no_date(self):
        got = lf.source_of({"pid": "W123", "title": "T", "url": "https://x/y"}, has_pdf=False)
        self.assertEqual((got["canonical_url"], got["event_date"]), ("https://x/y", None))

    def test_source_of_pdf_hashes_the_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.pdf"
            path.write_bytes(b"%PDF fake")
            with mock.patch.object(lf, "file_of", return_value=path):
                got = lf.source_of({"pid": "2401.00001"}, has_pdf=True)
        self.assertEqual((got["data_source_id"], got["artifact_id"]), ("arxiv", hashlib.sha256(b"%PDF fake").hexdigest()))


class ReadPdfTest(unittest.TestCase):
    def test_missing_file_and_broken_pdf_return_error_kind_only(self):
        with tempfile.TemporaryDirectory() as d:
            missing, broken = Path(d) / "none.pdf", Path(d) / "bad.pdf"
            broken.write_bytes(b"not a pdf")
            with mock.patch.object(lf, "file_of", return_value=missing):
                self.assertEqual(lf.read_pdf("a"), ("a", [], "no_pdf"))
            with mock.patch.object(lf, "file_of", return_value=broken):
                pid, pages, error = lf.read_pdf("b")
        self.assertEqual((pid, pages), ("b", []))
        self.assertTrue(error and error != "no_pdf")


class BuildTest(unittest.TestCase):
    def test_fulltext_paper_gets_pages_chunks_ids_hashes_and_version(self):
        docs, chunks, stats = run_build([{"pid": "p1", "title": "T"}], {"p1": [PAGE1, PAGE2]})
        self.assertEqual((stats["fulltext"], stats["abstract_only"], stats["no_text"]), (1, 0, 0))
        self.assertEqual(docs[0]["status"], "fulltext")
        self.assertEqual(docs[0]["version"], "v2")
        self.assertEqual(stats["pdf_pages"], 2)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertEqual(c["chunk_id"], f"p1#p{c['page']}#c{c['chunk_no']}")
            self.assertEqual(c["hash"], lf.sha(c["text"]))
            self.assertGreater(c["tokens"], 0)
            self.assertEqual(c["tokens"], len(c["text"].split()))
            self.assertEqual(docs[0]["body"][c["start"]:c["end"]][:20], c["text"][:20])      # 쪽 안 위치가 본문과 맞는다
        self.assertEqual(stats["chunks"], len(chunks))
        self.assertEqual(sum(len(d["pages"]) for d in docs), stats["pages"])

    def test_no_pdf_uses_abstract_as_single_chunk(self):
        docs, chunks, stats = run_build([{"pid": "p2", "abstract": "짧은  초록 입니다. " * 5}], {"p2": "no_pdf"})
        self.assertEqual(stats["abstract_only"], 1)
        self.assertEqual([c["chunk_id"] for c in chunks], ["p2#p0#c0"])
        self.assertEqual(chunks[0]["section"], "Abstract")
        self.assertEqual(docs[0]["status"], "abstract_only")
        self.assertIsNone(docs[0]["version"])
        self.assertNotIn("  ", chunks[0]["text"])                                             # 공백 정리

    def test_no_pdf_no_abstract_is_counted_and_skipped(self):
        docs, chunks, stats = run_build([{"pid": "p3"}], {"p3": "no_pdf"})
        self.assertEqual((docs, chunks, stats["no_text"]), ([], [], 1))

    def test_pdf_error_is_recorded_and_falls_back(self):
        docs, _, stats = run_build([{"pid": "p4", "abstract": "초록 " * 10}], {"p4": "PdfReadError"})
        self.assertEqual(stats["errors"], {"p4": "PdfReadError"})
        self.assertEqual(docs[0]["status"], "abstract_only")

    def test_listed_exclusions_remove_chunk_but_keep_numbering(self):
        _, all_chunks, _ = run_build([{"pid": "p1"}], {"p1": [PAGE1, PAGE2]})
        victim = all_chunks[1]
        _, kept, stats = run_build([{"pid": "p1"}], {"p1": [PAGE1, PAGE2]}, skip={victim["chunk_id"]: "표"})
        self.assertEqual(stats["excluded"], 1)
        self.assertNotIn(victim["chunk_id"], [c["chunk_id"] for c in kept])
        self.assertEqual([c["chunk_id"] for c in kept], [c["chunk_id"] for c in all_chunks if c is not victim])


if __name__ == "__main__":
    unittest.main()
