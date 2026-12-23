import unittest
from unittest.mock import patch

from lineage import evidence, search, verify, workflow

from test_between_paths import row


def found():
    def fetch(session, stage, query, **params):
        return [row("Middle Paper")] if (params["start"], params["end"]) == ("A", "Z") else []

    with patch.object(search.db, "fetch", fetch):
        between = search.between_evidence(None, ["A", "Z"])
    plain = [dict(e, source="graph_hop1", chain=None) for e in between]
    return search._paths_first(plain, between)


def draft(answer, ids):
    return dict(answerable=True, answer=answer, claims=[dict(text=answer, evidence_ids=ids)])


BOTH = ["E:A>Middle Paper", "E:Middle Paper>Z"]


class ChainCheckTest(unittest.TestCase):
    def test_line_shows_the_whole_path(self):
        first, second = found()
        self.assertIn("A → Middle Paper → Z", evidence.describe(first))
        self.assertIn("앞 인용", evidence.describe(first))
        self.assertIn("뒤 인용", evidence.describe(second))

    def test_named_middle_with_both_citations_passes(self):
        self.assertEqual(verify.check_chain(draft("A cites Z through Middle Paper.", BOTH), found()), [])

    def test_endpoint_as_middle_or_one_citation_fails(self):
        for bad in (draft("A cites Z through Z.", BOTH), draft("Through Middle Paper.", BOTH[:1])):
            self.assertEqual(len(verify.check_chain(bad, found())), 1)

    def test_no_path_or_held_draft_is_untouched(self):
        self.assertEqual(verify.check_chain(draft("x", []), []), [])
        self.assertEqual(verify.check_chain(dict(answerable=False), found()), [])

    def test_owner_filter_cannot_drop_one_half(self):
        kept = [dict(text="A cites Z through Middle Paper.", evidence_ids=BOTH[:1])]
        state = dict(draft=draft("A cites Z through Middle Paper.", BOTH), evidence=found(), attempts=1,
                     question="q", trace=[])
        with patch.object(verify, "check_claims", return_value=[]), \
                patch.object(verify, "check_owners", return_value=(kept, {}, set())), \
                patch.object(verify, "judge") as judge:
            out = verify.verification_node(state)
        judge.assert_not_called()
        self.assertFalse(out["check"]["ok"])

    def test_generic_name_counts_as_middle(self):
        items = [dict(e, chain=[(1, "A", "2005.11401", "Z", "A", "Retrieval Paper", "Z", half)],
                      id=i) for half, (e, i) in enumerate(zip(found(), ["E:A>2005.11401", "E:2005.11401>Z"]), 1)]
        ok = draft("A cites Z through RAG.", ["E:A>2005.11401", "E:2005.11401>Z"])
        self.assertEqual(verify.check_chain(ok, items), [])

    def test_passing_through_reasoning_is_not_a_path_question(self):
        self.assertIsNone(search.PATH_CUE.search("IRCoT는 추론 단계를 거쳐 검색하는데, DPR을 어떻게 쓰나?"))

    def test_planner_skipped_when_path_found(self):
        with patch.object(workflow.planner, "expand") as expand:
            out = workflow.planner_node({"evidence": found(), "trace": []}, None)
        expand.assert_not_called()
        self.assertTrue(out["planned"])
        self.assertNotIn("evidence", out)


if __name__ == "__main__":
    unittest.main()
