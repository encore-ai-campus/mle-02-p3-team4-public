"""CPU-only evaluation contracts; no DB, no challenge labels."""
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from local_e5_anchored import (E5, E5_TOKENIZER_SHA, WEIGHT_SHA, common_span, connections,
                               graph_pairs, summarize)  # noqa: E402


class AnchoredE5Test(unittest.TestCase):
    def test_direction_and_path_adjacency_preserved_from_either_end(self):
        edges=["E:a>b","E:b>c","E:d>b","E:e>f"]
        adj=connections(edges)
        paths=[pair for pair,_ in graph_pairs(["a"],adj,edges)]
        self.assertEqual(paths,[("E:a>b","E:b>c")])
        paths=[pair for pair,_ in graph_pairs(["c"],adj,edges)]
        self.assertIn(("E:a>b","E:b>c"),paths)
        self.assertIn(("E:d>b","E:b>c"),paths)

    def test_same_text_span_reserves_prefix_and_special_tokens(self):
        class CharTokenizer:
            def enable_truncation(self,max_length):
                self.max_length=max_length
            def encode(self,text):
                n=min(len(text),self.max_length-2)
                return SimpleNamespace(offsets=[(0,0),*[(i,i+1) for i in range(n)],(0,0)],
                                       special_tokens_mask=[1,*([0]*n),1])
        raw="0123456789"*30
        self.assertEqual(common_span(raw,CharTokenizer(),CharTokenizer(),"passage: "),raw[:117])

    def test_heldout_gold_only_scores_exact_distinct_directed_ids(self):
        queries=[{"id":"k","question":"question-only"}]
        truth={"k":{"kind":"H2","gold":["E:a>b","E:b>c"]}}
        arms={"k":{"mode":{"pool":["E:a>b","E:b>c"],"ranked":["E:a>b","E:c>b"],"selected_pairs":[]}}}
        t=summarize(queries,truth,arms,{"E:a>b","E:b>c"})["mode"]["H2"]
        self.assertEqual((t["complete_pool"],t["all45"],t["outside_k"]),(1,0,1))

    @unittest.skipUnless(os.environ.get("RUN_LOCAL_E5_FIXTURE")=="1","local verified public model required")
    def test_actual_masking_and_literal_prefix_contract(self):
        import numpy as np

        path=Path(os.environ["E5_PUBLIC_MODEL_PATH"])
        e5=E5(path/"model_qint8_arm64.onnx",path/"tokenizer.json",E5_TOKENIZER_SHA,WEIGHT_SHA)
        texts=["query: 인용 논문 검색","passage: a passage of citation retrieval "*180]
        a=np.array(e5.encode(texts,512))
        self.assertEqual(a.shape,(2,384))
        np.testing.assert_allclose(np.linalg.norm(a,axis=1),[1,1],atol=1e-4)
        self.assertEqual(e5.truncated[512],1)
        single=e5.encode(texts[:1],128)[0]
        self.assertGreater(float(single@a[0]),.99)
