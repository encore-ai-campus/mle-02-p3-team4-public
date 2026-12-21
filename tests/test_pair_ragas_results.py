import unittest
from scripts.pair_ragas_results import pair

class PairTest(unittest.TestCase):
    def setUp(self):
        self.m=[{"id":"H1-A"},{"id":"H2-A"},{"id":"H2-B"}]
        self.a=[{"id":"H1-A","status":"answered"},{"id":"H2-A","status":"answered"},{"id":"H2-B","status":"held"}]
        self.b=[{"id":"H1-A","status":"answered"},{"id":"H2-A","status":"answered"},{"id":"H2-B","status":"answered"}]
        self.sa=[{"id":"H1-A","faithfulness":0.0},{"id":"H2-A","answer_relevancy":0.5}]
        self.sb=[{"id":"H1-A","faithfulness":0.4,"answer_relevancy":0.1},{"id":"H2-A","answer_relevancy":0.7}]
    def run_pair(self):return pair(self.m,self.a,self.b,self.sa,self.sb,["H1","H2"])
    def test_intersection_zero_and_hops(self):
        x=self.run_pair()
        self.assertEqual(x["all"]["transitions"]["held->answered"],1)
        self.assertEqual(x["all"]["metrics"]["faithfulness"]["paired_a"],0)
        self.assertEqual(x["all"]["metrics"]["answer_relevancy"]["paired_n"],1)
        self.assertEqual(x["by_hop"]["H2"]["metrics"]["faithfulness"]["paired_n"],0)
        self.assertIsNone(x["by_hop"]["H2"]["metrics"]["faithfulness"]["paired_delta"])
        self.assertEqual(x["by_hop"]["H2"]["metrics"]["answer_relevancy"]["b_answered_missing"],1)
    def test_missing_terminal(self):
        self.b.pop()
        with self.assertRaisesRegex(ValueError,"terminal IDs"):self.run_pair()
    def test_foreign_terminal(self):
        self.b.append({"id":"foreign","status":"held"})
        with self.assertRaisesRegex(ValueError,"terminal IDs"):self.run_pair()
    def test_held_is_not_scoreable(self):
        self.sa.append({"id":"H2-B","faithfulness":0})
        with self.assertRaisesRegex(ValueError,"scored non-answered"):self.run_pair()
    def test_rejects_nonfinite(self):
        self.sa[0]["faithfulness"]=float("nan")
        with self.assertRaisesRegex(ValueError,"invalid faithfulness"):self.run_pair()
    def test_rejects_duplicate(self):
        self.sb.append(self.sb[0])
        with self.assertRaisesRegex(ValueError,"duplicate"):self.run_pair()
