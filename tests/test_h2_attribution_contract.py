"""Retrospective attribution fixtures, not a score or a natural-language judge.

Primary-source checks already recorded by the project: IRCoT (2212.10509,
datasets); Self-Ask (2210.03350, §3.3, direct prompting); Toolformer
(2302.04761, §3.2, QA tool). H2-29 is deliberately excluded: LLaMA's OPT
exception refers to training-data disclosure, not competitiveness.
"""
import unittest

from lineage import answer, evidence, verify


CASES = (
    ("H2-02", "IRCoT", "FLARE", "datasets",
     ("HotpotQA", "2WikiMultihopQA", "MuSiQue", "IIRC"), "E:2305.06983>2212.10509"),
    ("H2-12", "Self-Ask", "IRCoT", "direct_prompting_baseline",
     ("Brown et al.",), "E:2212.10509>2210.03350"),
    ("H2-21", "Toolformer", "FLARE", "qa_tool",
     ("Atlas",), "E:2305.06983>2302.04761"),
)


def source(eid, cid, text):
    return {"kind": "citation_sentence", "id": eid, "citing": "Fixture actor",
            "cited": "Fixture source", "text": text,
            "sentences": [{"cid": cid, "text": text}], "labels": []}


class H2AttributionContract(unittest.TestCase):
    def evaluate(self, case, actor, values, cite, *, reorder=False):
        qid, expected_actor, _, relation, expected, eid = case
        # Compare precisely controlled typed statements, not arbitrary text. Identical
        # relation IDs on rank 1–3 deliberately do not identify a source sentence.
        rows = [source(eid, "bridge", "A route to an intermediary, not its factual claim."),
                source(eid, "other", "A different context with the same edge ID."),
                source(eid, "original", "Controlled original-source proposition.")]
        entries = {}
        _, ids = evidence.evidence_table(rows, entries=entries)
        statements = tuple((actor, relation, value) for value in values)
        draft = answer.bind_citations(
            {"claims": [{"text": repr(x), "evidence_ids": [cite]} for x in statements]}, entries, ids)
        supported = {(expected_actor, relation, value) for value in expected}
        original = "[1] " + evidence.describe(rows[2])
        try:
            payload = verify.verification_payload(draft, rows[::-1] if reorder else rows)
        except ValueError:
            return False
        observed = {statement for statement, item in zip(statements, payload)
                    if item["evidence"] == [original] and statement in supported}
        return bool(supported) and observed == supported and set(statements) == supported

    def test_each_case_requires_subject_fact_and_exact_source(self):
        for case in CASES:
            qid, actor, wrong_actor, _, values, _ = case
            for label, subject, facts, ordinal, expected in (
                ("complete", actor, values, 3, True),
                ("method-only", actor, (), 3, False),
                ("endpoint-only", "", values, 3, False),
                ("wrong-subject", wrong_actor, values, 3, False),
                ("bridge-only", actor, values, 1, False),
                ("same-id-wrong-source", actor, values, 2, False),
            ):
                with self.subTest(qid=qid, control=label):
                    self.assertEqual(self.evaluate(case, subject, facts, ordinal), expected)
            with self.subTest(qid=qid, control="reordered-attempt"):
                self.assertFalse(self.evaluate(case, actor, values, 3, reorder=True))
        with self.subTest(qid="H2-02", control="missing-dataset"):
            case = CASES[0]
            self.assertFalse(self.evaluate(case, case[1], case[4][:-1], 3))
