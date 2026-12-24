import unittest
from unittest.mock import patch

from lineage import verify

QUESTION = "CRAG 는 PopQA 에서 RAG 보다 정확도가 몇 % 높았나?"
OLD = {"id": "E:a>b", "kind": "citation_sentence", "citing": "CRAG", "cited": "Mallen", "labels": [],
       "text": "CRAG outperformed RAG by 2.1% accuracy on PopQA", "chain": [(1, "a", "b", "c", "A", "M", "Z", 1)]}
BODY = {"id": "C:p1", "kind": "body", "title": "CRAG", "pid": "p", "text": "CRAG outperformed RAG by 4.4% on PopQA"}
DRAFT = {"answerable": True, "answer": "CRAG 는 PopQA 에서 RAG 보다 4.4% 높았다.", "claims": [{"text": "4.4% 높았다", "evidence_ids": ["C:p1"]}]}
FOUND = {"conflict": True, "answer_value": "4.4%", "other_value": "2.1%", "n": 0}


def run(question=QUESTION, reply=FOUND, draft=DRAFT, cited=(BODY,)):
    state = {"question": question, "evidence": [OLD, BODY], "draft": draft, "trace": []}
    out = {"status": "answered", "check": {"ok": True, "problems": []}, "trace": ["verifier: 통과"]}
    with patch.object(verify, "claim_entries", lambda c, e: list(cited)), patch.object(verify, "chat_json", lambda *a, **k: reply):
        return verify.resolve_numbers(state, out)


class NumberConflictTest(unittest.TestCase):
    def test_different_value_holds_and_shows_both_without_internal_notes(self):
        out = run()
        self.assertEqual(out["status"], "held")
        self.assertTrue(out["check"]["conflicting"])
        self.assertIn("4.4% / 2.1% (인용 문장: CRAG → Mallen)", out["draft"]["gaps"])
        self.assertNotIn("이 줄은", out["draft"]["gaps"])
        self.assertEqual(out["trace"][0], "verifier: 통과")

    def test_named_version_answers_with_a_separate_warning(self):
        out = run("최신판(v3) 기준으로 " + QUESTION)
        self.assertEqual(out["status"], "answered")
        self.assertEqual(out["draft"]["answer"], DRAFT["answer"])
        self.assertIn("2.1%", out["draft"]["warning"])

    def test_named_version_without_a_cited_body_is_held(self):
        self.assertEqual(run("논문 v3 기준으로 " + QUESTION, cited=())["status"], "held")

    def test_dataset_version_or_the_word_alone_does_not_pick_a_version(self):
        for question in ("SQuAD v2 에서 " + QUESTION, "SQuAD v2 기준으로 " + QUESTION, "판본에 따라 다른가? " + QUESTION):
            self.assertEqual(run(question)["status"], "held", question)

    def test_the_other_number_for_another_dataset_does_not_hide_the_conflict(self):
        other = dict(DRAFT, answer="PopQA 는 4.4%, 다른 데이터셋은 2.1% 높았다.")
        self.assertEqual(run(draft=other)["status"], "held")

    def test_body_cited_by_another_claim_does_not_count(self):
        other = dict(DRAFT, claims=[{"text": "다른 주장", "evidence_ids": ["C:p1"]}])
        self.assertEqual(run("최신판 기준으로 " + QUESTION, draft=other)["status"], "held")

    def test_lowercase_question_is_still_checked(self):
        self.assertEqual(run("crag 는 popqa 에서 rag 보다 몇 % 높았나?")["status"], "held")

    def test_not_a_conflict(self):
        both = dict(DRAFT, answer="본문은 4.4%, 인용 문장은 2.1% 로 다르다.")
        for name, kwargs in (("없는 값", {"reply": {**FOUND, "other_value": "9.9%"}}),
                             ("같은 값", {"reply": {**FOUND, "other_value": "4.40%"}}),
                             ("모델이 아니라고 함", {"reply": {"conflict": False}}),
                             ("이미 두 값을 말함", {"draft": both})):
            self.assertEqual(run(**kwargs)["status"], "answered", name)

    def test_failed_check_holds(self):
        def broken(*a, **k):
            raise RuntimeError("timeout")
        with patch.object(verify, "chat_json", broken):
            state = {"question": QUESTION, "evidence": [OLD], "draft": DRAFT, "trace": []}
            out = verify.resolve_numbers(state, {"status": "answered", "trace": []})
        self.assertEqual(out["status"], "held")
        self.assertTrue(out["check"]["unavailable"])


if __name__ == "__main__":
    unittest.main()
