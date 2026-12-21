"""적재 안전장치 (가이드 8.1): 쓰기 전 원본 검증, 실패 보고서와 종료 코드. 실제 입력, DB 없음."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import load_neo4j  # noqa: E402
import run_modes  # noqa: E402

PAPERS = [{"pid": "a"}, {"pid": "b"}]
AUTHORS = [{"aid": "x", "pid": "a"}]
CITES = [{"citing": "a", "cited": "b"}]
CONTEXTS = [{"cid": "a>b#0", "citing": "a", "cited": "b"}]


class SourceCheckTest(unittest.TestCase):
    def test_clean_rows_pass(self):
        self.assertEqual(load_neo4j.source_problems(PAPERS, AUTHORS, CITES, CONTEXTS), [])

    def test_duplicates_and_orphans_are_reported(self):
        problems = load_neo4j.source_problems(
            PAPERS + [{"pid": "a"}], AUTHORS + [{"aid": "y", "pid": "z"}],
            CITES + [{"citing": "a", "cited": "z"}], CONTEXTS * 2 + [{"cid": "b>a#0", "citing": "b", "cited": "a"}])
        for word in ("논문 pid 중복", "저자 y", "인용 a>z", "cid 중복", "인용 문장 b>a#0"):
            self.assertTrue(any(word in p for p in problems), word)


class GuardedTest(unittest.TestCase):
    def run_guarded(self, main):
        """(종료 코드, 남긴 보고서 목록)"""
        with tempfile.TemporaryDirectory() as folder:
            code = 0
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                try:
                    run_modes.guarded("x", main, Path(folder))
                except SystemExit as stop:
                    code = stop.code
            return code, [json.loads(p.read_text(encoding="utf-8")) for p in Path(folder).rglob("report.json")]

    def test_success_adds_no_failure_report(self):
        self.assertEqual(self.run_guarded(lambda: None), (0, []))

    def test_crash_exits_2_and_keeps_only_the_error_type(self):
        def main():
            raise ConnectionError("password=secret")
        code, reports = self.run_guarded(main)
        self.assertEqual(code, 2)
        self.assertEqual(reports[0]["error_type"], "ConnectionError")
        self.assertNotIn("secret", json.dumps(reports))

    def test_safety_stop_keeps_its_message_and_exit_code(self):
        def main():
            raise SystemExit("확인 인자가 다릅니다")
        code, reports = self.run_guarded(main)
        self.assertEqual(code, "확인 인자가 다릅니다")          # 파이썬 종료 코드 1
        self.assertEqual(reports[0]["stopped"], "확인 인자가 다릅니다")

    def test_verify_mismatch_exit_code_is_unchanged(self):
        def main():
            raise SystemExit(1)
        self.assertEqual(self.run_guarded(main), (1, []))


if __name__ == "__main__":
    unittest.main()
