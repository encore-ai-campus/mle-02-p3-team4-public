"""load_neo4j 의 같은 논문 묶기·제목 정규화 (파일·DB 없이)."""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import load_neo4j as ln  # noqa: E402


class NormTitleTest(unittest.TestCase):
    def test_keeps_only_lowercase_alnum(self):
        self.assertEqual(ln.norm_title("Self-RAG: Learning to Retrieve!"), "selfraglearningtoretrieve")
        self.assertEqual(ln.norm_title("A  b\tC"), "abc")
        self.assertEqual(ln.norm_title(None), "")
        self.assertEqual(ln.norm_title("한글만"), "")                    # 영문·숫자가 없으면 빈 문자열이라 묶는 기준이 되지 못한다


class GroupsTest(unittest.TestCase):
    def groups(self, rows, s2_ids):
        s2 = {"papers": [{"pid": r["pid"], "s2": s2_ids.get(r["pid"])} for r in rows]}
        return sorted(sorted(r["pid"] for r in g) for g in ln.same_paper_groups(rows, s2))

    def test_same_title_different_punctuation_merges(self):
        rows = [{"pid": "A", "title": "Dense Passage Retrieval"}, {"pid": "B", "title": "dense passage retrieval."}, {"pid": "C", "title": "Other"}]
        self.assertEqual(self.groups(rows, {}), [["A", "B"], ["C"]])

    def test_same_s2_id_merges_even_if_titles_differ(self):
        rows = [{"pid": "A", "title": "X v1"}, {"pid": "B", "title": "X (conference)"}]
        self.assertEqual(self.groups(rows, {"A": "s2-1", "B": "s2-1"}), [["A", "B"]])

    def test_transitive_merge_through_title_then_s2(self):
        rows = [{"pid": "A", "title": "Same"}, {"pid": "B", "title": "Same"}, {"pid": "C", "title": "Different"}]
        self.assertEqual(self.groups(rows, {"B": "s2-9", "C": "s2-9"}), [["A", "B", "C"]])

    def test_empty_titles_and_missing_s2_do_not_merge(self):
        rows = [{"pid": "A", "title": ""}, {"pid": "B", "title": None}, {"pid": "C", "title": "한글"}]
        self.assertEqual(self.groups(rows, {}), [["A"], ["B"], ["C"]])


if __name__ == "__main__":
    unittest.main()
