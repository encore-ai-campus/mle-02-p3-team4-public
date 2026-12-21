"""planner: 후보 모으기·계획 실패·중간 논문 불필요·추가 근거 경로 (DB·LLM 모의)."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineage import planner  # noqa: E402


def fetch_by_name(table):
    def fetch(session, name, query, **kw):
        return table.get(name, [])
    return fetch


class CandidatesTest(unittest.TestCase):
    def test_merges_sources_dedups_and_drops_named_papers(self):
        table = {
            "bridge_cited": [{"cited_id": "B", "cited": "TB", "citing": "A논문", "labels": ["USES"], "texts": ["긴 문장"]},
                             {"cited_id": "A", "cited": "TA", "citing": "x", "labels": [], "texts": []}],
            "bridge_coauthor": [{"author": "김", "other_ids": ["B", "C"], "others": ["TB2", "TC"]}],
            "bridge_author": [{"author": "이", "ids": ["D"], "titles": ["TD"]}],
        }
        with mock.patch.object(planner.db, "fetch", fetch_by_name(table)):
            out = planner.bridge_candidates(None, ["A"], ["이"])
        self.assertEqual([c["id"] for c in out], ["B", "C", "D"])           # 질문에 이름 나온 A 는 후보가 아니다
        self.assertEqual(out[0]["title"], "TB")                              # 같은 id 는 먼저 온 것을 쓴다
        self.assertIn("저자 김", out[1]["why"])

    def test_no_papers_no_authors_is_empty(self):
        with mock.patch.object(planner.db, "fetch", fetch_by_name({})):
            self.assertEqual(planner.bridge_candidates(None, [], []), [])


class BridgeEvidenceTest(unittest.TestCase):
    def test_small_result_returned_without_embedding(self):
        rows = [{"citing_id": "M", "cited_id": "N", "citing": "TM", "cited": "TN", "labels": ["EXTENDS"], "label_source": "rule",
                 "texts": ["a", "b"], "sentences": []}]
        with mock.patch.object(planner.db, "fetch", return_value=rows), mock.patch.object(planner, "embed", side_effect=AssertionError("임베딩 호출 금지")):
            out = planner.bridge_evidence(None, ["M"], "q")
        self.assertEqual(out[0]["id"], "E:M>N")
        self.assertEqual(out[0]["text"], "a / b")
        self.assertEqual(out[0]["kind"], "citation_edge")


class ExpandTest(unittest.TestCase):
    base = [{"id": "e0", "kind": "paper", "title": "T", "year": 2020}]
    cand = [{"id": "M", "title": "Mid", "why": "w"}]

    def run_expand(self, chat):
        with mock.patch.object(planner, "bridge_candidates", return_value=self.cand), \
                mock.patch.object(planner, "chat_json", **chat), \
                mock.patch.object(planner, "bridge_evidence", return_value=[{"id": "x1"}, {"id": "x2"}]), \
                mock.patch.object(planner, "body_ready", return_value=False):
            return planner.expand(None, "질문", list(self.base), ["A"], [])

    def test_no_candidates(self):
        with mock.patch.object(planner, "bridge_candidates", return_value=[]):
            ev, note = planner.expand(None, "q", list(self.base), ["A"], [])
        self.assertEqual(ev, self.base)
        self.assertIn("후보 없음", note)

    def test_llm_failure_keeps_evidence(self):
        for err in (RuntimeError("OpenAI 500"), OSError("net")):
            ev, note = self.run_expand({"side_effect": err})
            self.assertEqual(ev, self.base)
            self.assertIn("계획 실패", note)
            self.assertIn(type(err).__name__, note)

    def test_bad_format_counts_as_failure(self):
        ev, note = self.run_expand({"return_value": {"followup": "x"}})          # bridge 없음 -> 형식 오류
        self.assertEqual(ev, self.base)
        self.assertIn("계획 실패", note)

    def test_not_needed(self):
        ev, note = self.run_expand({"return_value": {"bridge": [], "followup": ""}})
        self.assertEqual(ev, self.base)
        self.assertIn("불필요", note)

    def test_bridge_adds_evidence_in_front(self):
        ev, note = self.run_expand({"return_value": {"bridge": [0, 7], "followup": "more"}})   # 7 은 후보 밖이라 무시
        self.assertEqual([e["id"] for e in ev], ["x1", "x2", "e0"])
        self.assertIn("Mid", note)
        self.assertIn("2개 추가", note)


if __name__ == "__main__":
    unittest.main()
