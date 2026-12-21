"""본문 섹션 나누기·청킹 규칙과 본문 근거 표시."""
import unittest

from lineage import chunking, evidence

PAGES = ["Contents\nReferences\nAbstract\n" + "short abstract sentence. " * 12,
         "1 Introduction\n" + "intro sentence number one. " * 30,
         "continued introduction text. " * 30 + "\n5 Limitations\n" + "it is limited. " * 30,
         "References\n[1] someone. " + "cited work title. " * 30,
         "Appendix\n" + "extra dataset detail. " * 30 + "\nDatasets\n" + "appendix subsection text. " * 30]


class ChunkingTest(unittest.TestCase):
    def test_sections_and_reference_appendix_exclusion(self):
        body, spans, chunks = chunking.chunk(PAGES)
        names = [c["section"] for c in chunks]
        self.assertEqual(list(dict.fromkeys(names)), ["Abstract", "Introduction", "Limitations"])
        self.assertFalse(any("cited work title" in c["text"] for c in chunks))
        self.assertIn("cited work title", body)
        for excluded in ("extra dataset detail", "appendix subsection text"):      # 부록과 그 안의 소제목 글은 청크가 아니다
            self.assertFalse(any(excluded in c["text"] for c in chunks))
            self.assertIn(excluded, body)

    def test_wrapped_sentence_ending_in_appendix_is_not_a_heading(self):
        pages = PAGES[:2] + ["details are given in\nAppendix C.\n" + "text after the mention. " * 30] + PAGES[2:]
        self.assertTrue(any("text after the mention" in c["text"] for c in chunking.chunk(pages)[2]))

    def test_appendix_in_table_of_contents_does_not_cut_the_body(self):
        pages = ["Contents\nAppendix\nAbstract\n" + "short abstract sentence. " * 12] + PAGES[1:3] + PAGES[1:3]
        names = {c["section"] for c in chunking.chunk(pages)[2]}
        self.assertIn("Limitations", names)

    def test_chunk_stays_inside_one_page_and_offsets_point_into_body(self):
        body, spans, chunks = chunking.chunk(PAGES)
        ranges = {n: (a, b) for n, a, b in spans}
        for c in chunks:
            a, b = ranges[c["page"]]
            self.assertTrue(a <= c["start"] < c["end"] <= b)
            self.assertEqual(body[c["start"]:c["end"]].strip(), c["text"])
        self.assertEqual([n for n, _, _ in spans], [1, 2, 3, 4, 5])

    def test_chunk_number_restarts_on_each_page(self):
        chunks = chunking.chunk(PAGES)[2]
        for page in {c["page"] for c in chunks}:
            numbers = [c["chunk_no"] for c in chunks if c["page"] == page]
            self.assertEqual(numbers, list(range(len(numbers))))

    def test_hyphenated_line_break_is_joined(self):
        self.assertEqual(chunking.tidy("retrie-\nval  works"), "retrieval works")

    def test_body_evidence_has_title_section_and_page(self):
        line = evidence.describe({"kind": "body", "title": "T", "page": 3, "end_page": 4, "section": "Method",
                                  "text": "x"})
        self.assertEqual(line, "본문: T (Method, 3-4쪽) | x")


if __name__ == "__main__":
    unittest.main()
