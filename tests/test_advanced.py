"""고급 RAG 기법(advanced.py): LLM·검색을 모의해 분기·대체 경로를 확인한다 (API·DB 호출 없음)."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineage import advanced  # noqa: E402


def ev(i):
    return {"id": f"e{i}", "kind": "paper", "title": f"T{i}", "year": 2020}


def fake_search(by_query):
    """질문에 따라 근거를 돌려주는 모의 search. 호출된 질문을 기록한다."""
    calls = []

    def search(session, q, forced_route=None):
        calls.append(q)
        return {"evidence": by_query.get(q, []), "insufficient": False, "route": "hybrid"}
    search.calls = calls
    return search


class MergeTest(unittest.TestCase):
    def test_interleaves_and_dedups_with_first_list_first(self):
        a, b = [ev(1), ev(2)], [ev(2), ev(3), ev(4)]
        self.assertEqual([e["id"] for e in advanced.merge([a, b])], ["e1", "e2", "e3", "e4"])

    def test_empty(self):
        self.assertEqual(advanced.merge([]), [])
        self.assertEqual(advanced.merge([[], []]), [])


class ExtraQueriesTest(unittest.TestCase):
    def test_cleans_and_caps(self):
        resp = {"queries": [" a ", "", 3, "b", "c", "d"]}
        with mock.patch.object(advanced, "chat_json", return_value=resp):
            self.assertEqual(advanced.extra_queries("rewrite", "q"), ["a", "b", "c"])

    def test_failures_return_none(self):
        for bad in (ValueError("x"), RuntimeError("OpenAI 500"), OSError("net")):
            with mock.patch.object(advanced, "chat_json", side_effect=bad):
                self.assertIsNone(advanced.extra_queries("hyde", "q"))
        with mock.patch.object(advanced, "chat_json", return_value={"wrong": 1}):
            self.assertIsNone(advanced.extra_queries("hyde", "q"))


class GradeTest(unittest.TestCase):
    def test_keeps_only_relevant_numbers(self):
        with mock.patch.object(advanced, "chat_json", return_value={"relevant": [1, 3]}):
            out = advanced.grade("q", [ev(1), ev(2), ev(3)])
        self.assertEqual([e["id"] for e in out], ["e1", "e3"])

    def test_failure_is_none_and_empty_is_empty_list(self):
        with mock.patch.object(advanced, "chat_json", side_effect=OSError()):
            self.assertIsNone(advanced.grade("q", [ev(1)]))
        with mock.patch.object(advanced, "chat_json", return_value={"relevant": []}):
            self.assertEqual(advanced.grade("q", [ev(1)]), [])


class AdvancedSearchTest(unittest.TestCase):
    def test_unknown_technique_raises(self):
        with self.assertRaises(ValueError):
            advanced.advanced_search(None, "q", "nope")

    def test_rewrite_adds_second_search_and_merges(self):
        s = fake_search({"q": [ev(1)], "검색어": [ev(2)]})
        with mock.patch.object(advanced, "search", s), mock.patch.object(advanced, "chat_json", return_value={"queries": ["검색어"]}):
            out = advanced.advanced_search(None, "q", "rewrite")
        self.assertEqual(s.calls, ["q", "검색어"])
        self.assertEqual([e["id"] for e in out["evidence"]], ["e1", "e2"])
        self.assertEqual(out["advanced"], {"technique": "rewrite", "queries": ["검색어"]})

    def test_llm_failure_falls_back_to_base_search(self):
        s = fake_search({"q": [ev(1)]})
        with mock.patch.object(advanced, "search", s), mock.patch.object(advanced, "chat_json", side_effect=RuntimeError("OpenAI 500")):
            out = advanced.advanced_search(None, "q", "hyde")
        self.assertEqual([e["id"] for e in out["evidence"]], ["e1"])
        self.assertTrue(out["advanced"]["fallback"])
        self.assertEqual(s.calls, ["q"])

    def test_crag_filters_to_relevant(self):
        s = fake_search({"q": [ev(1), ev(2)]})
        with mock.patch.object(advanced, "search", s), mock.patch.object(advanced, "chat_json", return_value={"relevant": [2]}):
            out = advanced.advanced_search(None, "q", "crag")
        self.assertEqual([e["id"] for e in out["evidence"]], ["e2"])
        self.assertFalse(out["insufficient"])
        self.assertEqual(out["advanced"]["relevant"], 1)

    def test_crag_grading_failure_keeps_original_result(self):
        s = fake_search({"q": [ev(1)]})
        with mock.patch.object(advanced, "search", s), mock.patch.object(advanced, "chat_json", side_effect=OSError()):
            out = advanced.advanced_search(None, "q", "crag")
        self.assertTrue(out["advanced"]["grading_failed"])
        self.assertEqual([e["id"] for e in out["evidence"]], ["e1"])

    def test_crag_all_irrelevant_searches_again_once_then_marks_insufficient(self):
        s = fake_search({"q": [ev(1)], "다시": [ev(5)]})
        replies = iter([{"relevant": []}, {"queries": ["다시"]}, {"relevant": []}])
        with mock.patch.object(advanced, "search", s), mock.patch.object(advanced, "chat_json", side_effect=lambda *a, **k: next(replies)):
            out = advanced.advanced_search(None, "q", "crag")
        self.assertEqual(s.calls, ["q", "다시"])
        self.assertTrue(out["insufficient"])
        self.assertTrue(out["advanced"]["searched_again"])
        self.assertEqual([e["id"] for e in out["evidence"]], ["e1"])       # 원래 근거를 그대로 둔다


if __name__ == "__main__":
    unittest.main()
