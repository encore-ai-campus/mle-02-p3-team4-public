"""eval_multi.run_eval: 점수 집계, 결과 파일 위치, 이어하기 (answer_one 모의, 임시 폴더, 유료 호출 없음)."""
import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_multi as em  # noqa: E402

QS = [{"id": "H1-01", "question": "a", "expected_status": "ANSWERED"}, {"id": "H2-01", "question": "b", "expected_status": "ANSWERED"}, {"id": "OOS-01", "question": "c", "expected_status": "WITHHELD"}]


def fake_answer(calls):
    def answer_one(session, q):
        calls.append(q["id"])
        ok = q["id"] != "H2-01"
        usage = {k: 1 for k in em.USAGE}
        row = {"id": q["id"], "question": q["question"], "status": "answered", "ok": ok, "answer": "답", "gold_cited": ok, **usage}
        return {"row": row, "context": {**row, "contexts": ["근거"]}}
    return answer_one


class RunEvalTest(unittest.TestCase):
    def run_eval(self, root, calls, runs=2, name="final_x"):
        (root / "data").mkdir(exist_ok=True)
        args = argparse.Namespace(set="main", stage=None, runs=runs, name=name)
        with mock.patch.object(em, "ROOT", root), mock.patch.object(em, "questions", return_value=QS), \
                mock.patch.object(em, "answer_one", fake_answer(calls)), mock.patch.object(em, "usage_line"), \
                mock.patch.dict("os.environ", {"LINEAGE_RANKING": "rrf_rerank"}), contextlib.redirect_stdout(io.StringIO()):
            em.run_eval(None, args)

    def test_scores_files_and_progress_cleanup(self):
        with tempfile.TemporaryDirectory() as d:
            root, calls = Path(d), []
            self.run_eval(root, calls)
            out = json.loads((root / "data" / "eval_final_x.json").read_text(encoding="utf-8"))
            ctx = json.loads((root / "data_private" / "eval" / "final_x_contexts.json").read_text(encoding="utf-8"))
            leftovers = list((root / "data_private" / "eval").glob("*.progress.jsonl"))
        self.assertEqual(len(calls), 6)                                                  # 3문항 × 2회
        self.assertEqual(out["summary"]["total"]["runs"], [2, 2])
        self.assertEqual(out["summary"]["H2"]["mean"], 0)
        self.assertEqual(out["summary"]["ok_with_gold_cited"]["mean"], 2)
        self.assertEqual((out["ranking"], out["n"], out["usage"]["calls"]), ("rrf_rerank", 3, 6))
        self.assertEqual(len(ctx["rows"]), 6)
        self.assertEqual({r["run"] for r in ctx["rows"]}, {1, 2})
        self.assertNotIn("contexts", out["runs"][0]["rows"][0])                          # 공개 파일에 근거 글 없음
        self.assertEqual(leftovers, [])

    def test_existing_result_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data").mkdir()
            (root / "data" / "eval_final_x.json").write_text("OLD", encoding="utf-8")
            self.run_eval(root, [], runs=1)
            self.assertEqual((root / "data" / "eval_final_x.json").read_text(encoding="utf-8"), "OLD")
            self.assertEqual(len(list((root / "data").glob("eval_final_x_*.json"))), 1)

    def test_resume_skips_finished_questions(self):
        with tempfile.TemporaryDirectory() as d:
            root, calls = Path(d), []
            (root / "data").mkdir()
            real = em.Progress
            state = {"n": 0}

            def boom(session, q):
                state["n"] += 1
                if state["n"] == 3:
                    raise KeyboardInterrupt
                return fake_answer(calls)(session, q)
            args = argparse.Namespace(set="main", stage=None, runs=1, name="r")
            patches = [mock.patch.object(em, "ROOT", root), mock.patch.object(em, "questions", return_value=QS),
                       mock.patch.object(em, "usage_line"), mock.patch.dict("os.environ", {"LINEAGE_RANKING": "rrf"})]
            with contextlib.ExitStack() as stack, contextlib.redirect_stdout(io.StringIO()):
                for p in patches:
                    stack.enter_context(p)
                with mock.patch.object(em, "answer_one", boom), self.assertRaises(KeyboardInterrupt):
                    em.run_eval(None, args)
                self.assertTrue(list((root / "data_private" / "eval").glob("r.progress.jsonl")))   # 중간 저장
                with mock.patch.object(em, "answer_one", fake_answer(calls)):
                    em.run_eval(None, args)
            self.assertEqual(calls, ["H1-01", "H2-01", "OOS-01"][:2] + ["OOS-01"])         # 끝난 2문항은 다시 부르지 않는다
            self.assertIs(em.Progress, real)


if __name__ == "__main__":
    unittest.main()
