"""judge_eval 의 호출 흐름 (chat_json 모의, 임시 폴더). 유료 API·실제 데이터 없음."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lineage import config

sys.path.insert(0, str(config.ROOT / "scripts"))
import judge_eval  # noqa: E402

VERDICT = {k: 4 for k in judge_eval.ITEMS} | {f"reason_{k}": "사유" for k in judge_eval.ITEMS}
ROW = {"id": "Q1", "question": "질문", "answer": "답변", "status": "answered", "ok": True, "contexts": ["근거1", "근거2"]}


class JudgeOneTest(unittest.TestCase):
    def test_prompt_contains_question_reference_answer_and_contexts(self):
        with mock.patch.object(judge_eval, "chat_json", return_value=VERDICT) as chat:
            score = judge_eval.judge_one(ROW, "기준", "m")
        content = chat.call_args.args[1]
        for text in ("질문: 질문", "기준 답변: 기준", "답: 답변", "근거1", "근거2"):
            self.assertIn(text, content)
        self.assertEqual(chat.call_args.kwargs["model"], "m")
        self.assertEqual(score["mean_score"], 4.0)

    def test_no_contexts_marked_and_bad_verdict_becomes_error(self):
        with mock.patch.object(judge_eval, "chat_json", return_value={"accuracy": 9}) as chat:
            score = judge_eval.judge_one({**ROW, "contexts": []}, "기준", "m")
        self.assertIn("(없음)", chat.call_args.args[1])
        self.assertEqual(list(score), ["error"])                                     # 오류 종류 이름만 남긴다


class CompareOneTest(unittest.TestCase):
    def test_contexts_are_deduplicated_and_order_kept(self):
        first, second = {"answer": "A", "contexts": ["x", "y"]}, {"answer": "B", "contexts": ["y", "z"]}
        with mock.patch.object(judge_eval, "chat_json", return_value={"winner": "1", "reason": "r"}) as chat:
            result = judge_eval.compare_one("q", "ref", first, second, "m")
        content = chat.call_args.args[1]
        self.assertEqual(content.split("검색 근거:")[1].count("y"), 1)                  # 중복 제거 후 한 번만 나열
        self.assertLess(content.index("답 1: A"), content.index("답 2: B"))
        self.assertEqual(result["winner"], "1")

    def test_invalid_winner_is_error(self):
        with mock.patch.object(judge_eval, "chat_json", return_value={"winner": "3", "reason": ""}):
            self.assertEqual(list(judge_eval.compare_one("q", "r", ROW, ROW, "m")), ["error"])


class MainFlowTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        rows = [{**ROW, "run": 1}, {**ROW, "id": "Q2", "run": 1, "status": "held", "answer": ""},
                {**ROW, "id": "Q3", "run": 2}, {**ROW, "id": "NOREF", "run": 1}]
        self.input = self.root / "in.json"
        self.input.write_text(json.dumps({"rows": rows}), encoding="utf-8")
        self.other = self.root / "other.json"
        self.other.write_text(json.dumps({"rows": [{**ROW, "answer": "다른 답변입니다", "run": 1}]}), encoding="utf-8")
        self.refs = self.root / "refs.json"
        self.refs.write_text(json.dumps({"Q1": "기준1", "Q2": "기준2", "Q3": "기준3"}), encoding="utf-8")
        self.out = self.root / "out.json"

    def tearDown(self):
        self.dir.cleanup()

    def run_main(self, *extra, chat):
        argv = ["judge_eval", "--input", str(self.input), "--references", str(self.refs), "--out", str(self.out), *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(judge_eval, "ROOT", self.root), \
                mock.patch.object(judge_eval.config, "load_env"), mock.patch.object(judge_eval, "chat_json", chat), \
                mock.patch.object(judge_eval, "load_references", lambda p: json.loads(Path(p).read_text(encoding="utf-8"))), \
                mock.patch.object(judge_eval, "usage_line"), contextlib.redirect_stdout(io.StringIO()):
            judge_eval.main()
        return json.loads(self.out.read_text(encoding="utf-8"))

    def test_single_mode_scores_only_answered_first_run_rows_with_reference(self):
        chat = mock.Mock(return_value=VERDICT)
        result = self.run_main(chat=chat)
        self.assertEqual(chat.call_count, 1)                                         # Q1 만: 보류 Q2·run2 Q3·기준 없는 NOREF 제외
        self.assertEqual([r["id"] for r in result["rows"]], ["Q1"])
        self.assertEqual(result["summary"]["n"], 2)                                  # 기준 답변이 있는 1회차 행: Q1, Q2
        self.assertEqual(result["summary"]["n_held"], 1)
        self.assertEqual(result["summary"]["mean_score"], 4.0)
        self.assertFalse(list(self.root.glob("data_private/eval/*.progress.jsonl")))   # 끝나면 진행 파일을 지운다

    def test_compare_mode_runs_both_orders_per_question(self):
        calls = []

        def chat(system, content, **kw):
            calls.append(content)
            return {"winner": "1", "reason": "r"}                                    # 늘 앞의 답
        result = self.run_main("--compare", str(self.other), chat=chat)
        self.assertEqual(len(calls), 2)                                              # 문항당 두 순서
        self.assertEqual(result["rows"][0]["winner"], "inconsistent")
        self.assertEqual(result["summary"]["always_first"], 1)
        self.assertEqual(result["summary"]["a"], "in.json")


if __name__ == "__main__":
    unittest.main()
