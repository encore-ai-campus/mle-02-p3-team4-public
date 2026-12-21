"""Deterministic fixed candidate reranking and optional public-fixture model contract."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_semantic_rerank import CpuMiniLM, evaluate  # noqa: E402


class LocalSemanticRerankTest(unittest.TestCase):
    def test_candidate_ids_fixed_and_gold_never_encoded(self):
        distractors = [f"C:{n:02d}" for n in range(45)]
        ids = distractors + ["C:match"]
        q = "synthetic matching question"
        pool = {q: {"graph": [], "word": ids, "has_anchor": False, "has_english_query": True}}
        sources = {v: ["distraction"] for v in distractors}
        sources["C:match"] = ["matching original"]
        seen = set()
        def encode(values):
            seen.update(values)
            return [np.array([0, 1]) if v == "distraction" else np.array([1, 0]) for v in values]
        cases = [{"id": "B-X", "question": q, "gold": ["C:match"]}]
        with contextlib.redirect_stderr(io.StringIO()):
            scores = evaluate(cases,pool,sources,encode)
        self.assertEqual(seen,{"distraction","matching original",q})
        self.assertEqual(scores["same_pool_rrf"]["B"]["all_hit"][45],0)
        self.assertEqual(scores["minilm_rerank"]["B"]["all_hit"][5],1)
        self.assertEqual(scores["minilm_rerank"]["B"]["gold_groups"],1)

    @unittest.skipUnless(os.environ.get("RUN_LOCAL_MINILM_FIXTURE") == "1", "explicit local public fixture only")
    def test_actual_model_truncation_pooling_and_normalization(self):
        model = Path(os.environ["MINILM_PUBLIC_MODEL_PATH"])
        manifest = json.loads((model / "manifest.json").read_text())
        encoder = CpuMiniLM(model/"model_optimized.onnx",model/"tokenizer.json",
                            manifest["model_optimized.onnx"]["sha256"],
                            manifest["tokenizer.json"]["sha256"],2,8)
        text = ["citation context", "evidence corpus "*200]
        self.assertEqual(len(encoder.tokenizer.encode(text[1]).ids),128)
        vectors = encoder.encode(text)
        self.assertEqual(encoder.truncated,1)
        self.assertEqual(np.asarray(vectors).shape,(2,384))
        np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),[1,1],atol=1e-5)
        # Different batch padding must not influence the pooled result.
        np.testing.assert_allclose(vectors[0],encoder.encode(text[:1])[0],atol=2e-3)
