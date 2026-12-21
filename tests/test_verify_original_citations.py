import unittest
from scripts.verify_original_citations import locate


class OriginalCitationTest(unittest.TestCase):
    def test_exact_numbered_title_and_offsets(self):
        body = "The reported method [7] is relevant."
        result = locate([body, "References\n[7] On Thorough Methods for Information Retrieval"],
                        "1234.56789", "On Thorough Methods for Information Retrieval")
        self.assertEqual(result["method"], "numbered_exact_title")
        self.assertEqual(result["page"], 1)
        self.assertEqual(body[result["citation_start"]:result["citation_end"]], "[7]")
        self.assertEqual(body[result["start"]:result["end"]], result["source_excerpt"])

    def test_mentions_in_references_not_body_evidence(self):
        row = locate(["Unrelated work [8].",
                      "References\n[7] A long relevant title arXiv:1234.56789"],
                     "1234.56789", "")
        self.assertEqual(row["status"], "inline_anchor_missing")

    def test_distinct_reference_entries_are_ambiguous(self):
        row = locate(["Some method [7] and others [8].",
                      "References\n[7] arXiv:1234.56789\n[8] arXiv:1234.56789"],
                     "1234.56789", "")
        self.assertEqual(row["status"], "ambiguous_reference")


    def test_number_dot_entries_and_single_marker_only(self):
        pages = ["Our method cites these studies [1, 2].",
                 "References\n1. Other title.\n2. On Thorough Methods for Information Retrieval.\n3. Another paper."]
        self.assertEqual(locate(pages, "1234.56789", "On Thorough Methods for Information Retrieval")["status"],
                         "shared_marker_ambiguous")
        pages[0] = "Our method specifically invokes this study [2]."
        self.assertEqual(locate(pages, "1234.56789", "On Thorough Methods for Information Retrieval")["status"],
                         "recovered")

    def test_no_reference_boundary_cannot_promote_bibliography_arxiv(self):
        self.assertEqual(locate(["An unrecognized bibliography heading arXiv:1234.56789"], "1234.56789", "")["status"],
                         "references_boundary_missing")

    def test_reused_reference_number_fails_closed(self):
        row = locate(["Body [7].", "References\n[7] arXiv:1234.56789\n[7] Unrelated entry."], "1234.56789", "")
        self.assertEqual(row["status"], "ambiguous_reference")

    def test_author_year_exact_first_author_title_and_unique_key(self):
        title = "On Thorough Methods for Information Retrieval"
        refs = "References\nJane Doe and Sam Smith. 2023. " + title + "."
        body = "Our method relies on the approach (Doe et al., 2023)."
        self.assertEqual(locate([body, refs], "1234.56789", title, "Jane Doe")["method"],
                         "author_year_exact_title_first_author")
        refs += "\nJack Doe and Zed Smith. 2023. A different work entirely."
        self.assertNotEqual(locate([body, refs], "1234.56789", title, "Jane Doe")["status"], "recovered")
