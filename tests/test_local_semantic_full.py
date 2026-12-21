"""Pure exact-ranking and offset contract tests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from local_semantic_full import best_per_edge, scoped_chain  # noqa: E402


class ExactSemanticTest(unittest.TestCase):
    def test_scope_before_budget_and_winning_context_provenance(self):
        rows=[("E:x>y","x>y#0",0,10),
              ("E:a>b","a>b#1",100,140),
              ("E:a>b","a>b#1",10,20),
              ("E:b>a","b>a#1",20,30),
              ("E:c>d","c>d#1",0,10)]
        ids, proof=best_per_edge([.99,.95,.95,.87,.80],rows,2,{"E:a>b","E:b>a","E:c>d"})
        self.assertEqual(ids,["E:a>b","E:b>a"])
        self.assertEqual(proof["E:a>b"][1:],("a>b#1",10,20))
        self.assertEqual(best_per_edge([.99,.95,.95,.87,.80],rows,2,set()),([],{}))

    def test_direction_and_ineligible_group_not_conflated(self):
        cases=[{"id":"H2-1","question":"q","gold":["E:a>b","E:b>c"]},
               {"id":"H2-2","question":"q","gold":["E:a>b","E:c>b"]},
               {"id":"H2-3","question":"q","gold":["E:a>b","P:b"]}]
        self.assertEqual(scoped_chain(cases,{"q":["E:a>b","E:b>c"]},{"E:a>b","E:b>c"}),
                         {"eligible":1,"complete_at45":1})
