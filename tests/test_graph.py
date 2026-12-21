"""감독 에이전트의 분기·종료 조건과 근거 검사."""
import unittest

from langgraph.graph import END

from lineage import agents, evidence, verify

FOUND = {"evidence": [{"id": "P:1"}]}
DRAFT = {"answerable": True, "claims": []}


class SupervisorTest(unittest.TestCase):
    def test_order(self):
        self.assertEqual(agents.next_action({}), "retriever")
        self.assertEqual(agents.next_action(FOUND), "reasoner")
        self.assertEqual(agents.next_action({**FOUND, "draft": DRAFT}), "verifier")

    def test_linked_question_is_planned_once_before_reasoning(self):
        state = {**FOUND, "linked": ["2005.11401"]}
        self.assertEqual(agents.next_action(state), "planner")
        self.assertEqual(agents.next_action({**state, "planned": True}), "reasoner")

    def test_out_of_scope_ends(self):
        self.assertEqual(agents.next_action({**FOUND, "status": "out_of_scope"}), END)

    def test_unanswerable_escalates_once_then_ends(self):
        state = {**FOUND, "draft": {"answerable": False}, "route": "vector", "attempts": 1}
        self.assertEqual(agents.next_action(state), "escalate")
        self.assertEqual(agents.next_action({**state, "route": "hybrid"}), END)
        self.assertEqual(agents.next_action({**state, "attempts": 2}), END)

    def test_failed_check_retries_until_limit(self):
        state = {**FOUND, "draft": DRAFT, "check": {"ok": False, "problems": ["x"]}}
        self.assertEqual(agents.next_action({**state, "attempts": 1}), "reasoner")
        self.assertEqual(agents.next_action({**state, "attempts": 2}), END)


class EvidenceTest(unittest.TestCase):
    def test_table_numbers_map_to_ids_and_respect_limit(self):
        items = [{"id": f"P:{i}", "kind": "paper", "title": f"t{i}", "year": 2024} for i in range(3)]
        text, numbers = evidence.evidence_table(items, limit=2)
        self.assertEqual(numbers, {1: "P:0", 2: "P:1"})
        self.assertEqual(len(text.splitlines()), 2)

    def test_claim_without_real_evidence_is_rejected(self):
        draft = {"answerable": True, "claims": [{"text": "a", "evidence_ids": ["INVALID:9"]}]}
        self.assertTrue(verify.check_claims(draft, [{"id": "P:1"}]))


if __name__ == "__main__":
    unittest.main()
