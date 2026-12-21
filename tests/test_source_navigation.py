"""Source navigation contracts for displayed claims, using synthetic local evidence only."""
import unittest
from unittest.mock import patch

from lineage import graph, result_view as rv, search


class SourceNavigationTest(unittest.TestCase):
    def render(self, item):
        claim = {"text": "Synthetic claim", "evidence_ids": [item["id"]]}
        state = {"status": "answered", "evidence": [item], "draft": {"claims": [claim]}}
        with patch.object(rv, "st") as ui, patch.object(rv, "render_cost_and_trace"):
            rv.render_result(state, 0, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}, {})
        return ui

    def body(self, **extra):
        return {"id": "C:paper#p3#c0", "kind": "body", "source": "body", "title": "Test paper",
                "page": 3, "end_page": 3, "section": "Methods", "text": "Synthetic excerpt", **extra}

    def test_missing_or_nonweb_source_keeps_page_and_quote_without_broken_link(self):
        for url in (None, "", "file:///tmp/example.pdf", "/tmp/example.pdf", "javascript:noop",
                    "https://user:password@example.org/paper.pdf"):
            with self.subTest(url=url):
                ui = self.render(self.body(url=url))
                ui.link_button.assert_not_called()
                ui.caption.assert_any_call("원문 링크 미확인")
                self.assertTrue(any("3쪽" in call.args[0] for call in ui.text.call_args_list))
                ui.text.assert_any_call("Synthetic excerpt")

    def test_canonical_url_is_not_invented_exact_pdf_location(self):
        url = "https://example.org/abs/20"
        ui = self.render(self.body(canonical_url=url, url="https://example.org/another.pdf"))
        self.assertEqual(ui.link_button.call_args.args, ("논문 출처 열기", url))
        self.assertTrue(any("해당 쪽을 보장하지" in call.args[0] for call in ui.caption.call_args_list))

    def test_abstract_location_does_not_claim_pdf_page(self):
        ui = self.render(self.body(page=0, end_page=0, url="https://example.org/abstract"))
        self.assertTrue(any("초록" in call.args[0] for call in ui.text.call_args_list))
        self.assertFalse(any("추출에 사용한 PDF" in call.args[0] for call in ui.caption.call_args_list))

    def test_source_family_preserved_through_query_and_search(self):
        row = {"chunk_id": "paper#p3#c0", "title": "Paper", "pid": "paper", "page": 3, "end_page": 3,
               "section": "Methods", "url": None, "canonical_url": "https://example.org/paper",
               "score": 1.0, "text": "Synthetic excerpt"}
        for query in (graph.VECTOR_CHUNK, graph.WORD_CHUNK, graph.SCOPED_CHUNK):
            self.assertIn("p.canonical_url AS canonical_url", query)
        with patch.object(search, "chunk_search", return_value=[row]), patch.object(search.config, "setting", return_value="word"):
            self.assertEqual(search.body_items(None, "q", [], None, 1, "all")[0]["canonical_url"], row["canonical_url"])

    def test_next_hop_candidate_is_not_supported_by_first_hop_quote(self):
        item = {"id": "E:a>b", "kind": "path", "source": "graph_path", "citing": "First", "cited": "Middle",
                "labels": ["EXTENDS"], "sentences": [{"cid": "a>b#1", "text": "First hop only."}],
                "text": "First hop only.", "next": "→[USES] Last"}
        ui = self.render(item)
        self.assertTrue(any("First hop only." in call.args[0] for call in ui.caption.call_args_list))
        ui.text.assert_any_call("후속 인용 후보: →[USES] Last")
        self.assertTrue(any("후속 관계의 원문 구절은 별도로" in call.args[0] for call in ui.caption.call_args_list))
