"""Source-backed conditional retrieval contracts, no DB or network."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from conditioned_hop_diagnostic import ContextIndex  # noqa: E402
from lexical_retrieval import features  # noqa: E402


def cite(a,b,text,cid=None):
    return {"a":a,"b":b,"text":text,"cid":cid or f"{a}>{b}#0"}


class ConditionedHopTests(unittest.TestCase):
    def test_source_direction_and_distinct_cids(self):
        idx=ContextIndex([cite("a","b","alpha model"),cite("b","c","alpha bridge"),
                          cite("d","b","alpha model"),
                          cite("b","e","alpha model",cid="a>b#0")])
        result=idx.retrieve("alpha 두 단계",["a"],True)
        self.assertEqual(result["pairs"],[(("E:a>b","a>b#0"),("E:b>c","b>c#0"))])
        reverse=idx.retrieve("alpha 두 단계",["c"],True)
        self.assertEqual(reverse["pairs"],result["pairs"])
        self.assertNotIn("E:b>e",idx.rows)

    def test_first_context_changes_second_score_without_changing_source_identity(self):
        idx=ContextIndex([cite("a","b","alpha latent triangulation"),cite("b","c","alpha latent triangulation"),
                          cite("b","d","alpha metric")])
        q=idx.vector(features("alpha metric"))
        _,_,v=idx.best("E:a>b",q)
        score0,cid0,_=idx.best("E:b>c",q)
        score1,cid1,_=idx.best("E:b>c",q,v)
        self.assertGreater(score1,score0)
        self.assertEqual(cid0,cid1)

    def test_empty_or_regex_gated_queries_never_expand(self):
        idx=ContextIndex([cite("a","b","alpha model"),cite("b","c","alpha model")])
        self.assertFalse(idx.retrieve("alpha",["a"],True)["began"])
        self.assertTrue(idx.retrieve("alpha",["a"],True,require_intent=False)["began"])
        self.assertFalse(idx.retrieve("alpha 두 단계",[],True)["began"])
