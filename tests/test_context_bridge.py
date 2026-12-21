"""Synthetic graph/source fixtures for context-first ranking, without DB or model."""
import unittest

from lineage.context_bridge import CONTEXTS, ContextBridge
from scripts.lexical_retrieval import SparseCosine


class StaticLexical:
    def __init__(self, rows):
        self.ids = [identity for identity, _ in rows]

    def rank(self, question, cap):
        return self.ids[:cap]


def edge(a,b,text="context"):
    return {"citing":a,"cited":b,"text":text}


class ContextBridgeTest(unittest.TestCase):
    def test_late_bridge_considered_before_fanout_and_two_hops_kept_atomic(self):
        rows = [edge("a",f"dead{i}","common noise") for i in range(20)]
        rows += [edge("a","mid","distinctive fusion"),edge("mid","b","distinctive fusion"),edge("b","mid","distinctive fusion")]
        ranker = ContextBridge(rows,SparseCosine)
        pairs = ranker.pairs("distinctive fusion",["a"])
        self.assertEqual(pairs,[("E:a>mid","E:mid>b")])
        ranked, paths = ranker.promote("distinctive fusion",["a"],{},["old1","old2","old3"],4)
        self.assertEqual(ranked,["old1","old2","old3"])
        self.assertEqual(paths,[])

    def test_reverse_walk_keeps_actual_arrow_and_mixed_direction_excluded(self):
        ranker = ContextBridge([edge("a","b"),edge("b","c"),edge("d","b")],StaticLexical)
        self.assertEqual(ranker.pairs("what is the route",["c"]),[("E:a>b","E:b>c")])
        self.assertEqual(ranker.pairs("what is the route",["b"]),[])
        self.assertIn("x.cid STARTS WITH a.pid+'>'+b.pid+'#'",CONTEXTS)
        self.assertIn("trim(coalesce(x.text,'')) <> ''",CONTEXTS)

    def test_no_anchor_or_raw_source_support_preserves_baseline(self):
        ranker = ContextBridge([edge("a","b","critic benchmark"),edge("b","c","critic cost")],SparseCosine)
        self.assertEqual(ranker.promote("비용 문제",["a"],{},["old"],45),(["old"],[]))
        self.assertEqual(ranker.promote("benchmark cost",[],{},["old"],45),(["old"],[]))
