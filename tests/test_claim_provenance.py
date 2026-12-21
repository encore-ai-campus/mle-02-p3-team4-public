"""같은 인용 관계의 근거 문장을 바꿔치기하지 않는지 확인한다. 외부 호출 없음."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from lineage import answer, evidence, verify


def edge(cid, text, eid="E:2305.06983>2212.10509", citing="FLARE", cited="IRCoT"):
    return {"kind": "citation_sentence", "id": eid, "citing": citing, "cited": cited, "text": text,
            "sentences": [{"cid": cid, "text": text}], "labels": []}


class ClaimProvenanceTest(unittest.TestCase):
    def setUp(self):
        self.ev = [edge(str(i), f"Independent example {i}.") for i in range(3)]

    def bind(self, numbers, text="서로 다른 출처"):
        entries = {}
        _, ids = evidence.evidence_table(self.ev, entries=entries)
        return answer.bind_citations({"answerable": True, "claims": [{"text": text, "evidence_ids": numbers}]},
                                     entries, ids)

    def test_third_context_only_for_judge_ragas_and_ui(self):
        d = self.bind([3])
        exact = evidence.describe(self.ev[2])
        self.assertEqual(evidence.claim_entries(d["claims"][0], self.ev), [self.ev[2]])
        self.assertEqual(verify.verification_payload(d, self.ev)[0]["evidence"], ["[1] " + exact])
        self.assertEqual(answer.cited_contexts({"draft": d, "evidence": self.ev}), [exact])
        self.assertFalse(verify.check_claims(d, self.ev))

    def test_export_counts_only_selected_citation_separately_from_ranked_pool(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import eval_multi
        from ragas_eval import context_sets
        d = self.bind([3])
        state = {"draft": d, "evidence": self.ev}
        with patch.object(eval_multi, "run_question", return_value=state), patch.object(eval_multi, "grade"):
            row = eval_multi.answer_one(None, {"id":"H1-01", "question":"fixture", "expected_status":"answered"})["context"]
        full = [evidence.describe(e) for e in self.ev]
        self.assertEqual(context_sets(row), ([full[2]], full, "exact_final_citations"))

    def test_invalid_reference_numbers_fail_closed_without_crashing(self):
        for bad in ("²", "9" * 5000, 10 ** 5000, 0, -1, 4, True, 1.0):
            d = self.bind([bad, "٢", 3])
            claim = d["claims"][0]
            self.assertTrue(claim["evidence_ids"][0].startswith("INVALID:"))
            self.assertIsNone(claim["evidence_refs"][0])
            self.assertEqual([s["cid"] for s in claim["sentences"]], ["1", "2"])
            self.assertTrue(verify.check_claims(d, self.ev))

    def test_same_id_swapped_after_generation_fails_closed(self):
        d = self.bind([3])
        reordered = self.ev[::-1]
        self.assertTrue(verify.check_claims(d, reordered))
        with self.assertRaises(ValueError):
            verify.verification_payload(d, reordered)
        self.assertEqual(answer.cited_contexts({"draft": d, "evidence": reordered}), [])

    def test_old_claims_use_cid_or_unambiguous_id_only(self):
        c = {"evidence_ids": [self.ev[0]["id"]]}
        self.assertIsNone(evidence.claim_entries(c, self.ev))
        self.assertEqual(evidence.claim_entries(c, self.ev[:1]), self.ev[:1])
        c["sentences"] = [dict(self.ev[2]["sentences"][0], evidence_id=c["evidence_ids"][0])]
        self.assertEqual(evidence.claim_entries(c, self.ev), self.ev[2:])

    def test_owner_filter_keeps_the_matching_refs(self):
        self.ev.append(edge("4", "Third-party example.", "E:2407.09417>2212.10509", "A Survey"))
        d = self.bind([3, 4], "FLARE와 IRCoT는 검색을 쓴다")
        fixed, lost, _ = verify.check_owners(d["claims"], self.ev)
        self.assertFalse(lost)
        self.assertEqual(evidence.claim_entries(fixed[0], self.ev), self.ev[2:3])
