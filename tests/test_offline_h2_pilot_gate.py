import unittest
from scripts.offline_h2_pilot_gate import compare

class OfflineH2PilotGateTest(unittest.TestCase):
    roster = [{"id": f"{s}{h}", "split":s, "hop":h} for s in ("dev", "heldout") for h in (1,2)]
    def trial(self, metric="exact_shown_source"):
        return {"metric":metric,"rows":[{"id":r["id"], "baseline_hit":r["hop"]==1,
                                         "candidate_hit":True} for r in self.roster]}
    def test_candidate_improvement_alone_is_insufficient(self):
        result=compare(self.roster,self.trial("linked_candidate_top5"))
        self.assertEqual(result["recommendation"],"hold")
        self.assertEqual(result["reasons"],["not_exact_shown_original_evidence"])
    def test_exact_shown_heldout_gain_and_no_h1_loss_can_consider_pilot(self):
        self.assertEqual(compare(self.roster,self.trial())["recommendation"],"consider_one_paid_pilot")
    def test_h1_loss_or_unknown_cannot_hide_in_aggregate(self):
        t=self.trial()
        t["rows"][0]["candidate_hit"]=False
        t["rows"][-1]["candidate_hit"]=None
        r=compare(self.roster,t)
        self.assertIn("h1_regression",r["reasons"])
        self.assertIn("missing_comparable_groups_or_rows",r["reasons"])
        self.assertEqual(r["groups"]["heldout_h2"]["unknown"],1)
    def test_missing_or_duplicate_ids_rejected(self):
        t=self.trial()
        t["rows"].pop()
        with self.assertRaisesRegex(ValueError,"differ"):
            compare(self.roster,t)
        t["rows"].append(t["rows"][0])
        with self.assertRaisesRegex(ValueError,"duplicate"):
            compare(self.roster,t)
