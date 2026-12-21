"""run_modes 의 사용량 표 한 줄과 대조 종료 코드 (파일은 임시 폴더)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import run_modes as rm  # noqa: E402


class UsageLineTest(unittest.TestCase):
    def line(self, *a, **k):
        with contextlib.redirect_stdout(io.StringIO()):
            return rm.usage_line(*a, **k)

    def test_known_model_cost(self):
        out = self.line("작업", "gpt-5.4-mini", 10, prompt=1_000_000, completion=1_000_000)
        self.assertIn("$5.2500", out)                                   # 0.75 + 4.50
        self.assertIn("| 작업 | gpt-5.4-mini | 10 | 1,000,000 | 1,000,000 | 0 |", out)

    def test_embedding_model_cost(self):
        self.assertIn("$0.0200", self.line("임베딩", "text-embedding-3-small", 1, embedding=1_000_000))

    def test_unknown_model_has_no_price(self):
        self.assertIn("단가 기록 없음", self.line("작업", "other-model", 1, prompt=5))


class FinishVerifyTest(unittest.TestCase):
    def run_verify(self, checks):
        """보고서는 쓰지 않고(write_report 모의) 출력과 종료 코드만 본다."""
        with mock.patch.object(rm, "write_report") as report, contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                rm.finish_verify("t", checks)
                code = 0
            except SystemExit as stop:
                code = stop.code
        report.assert_called_once()
        return code, out.getvalue()

    def test_all_ok_exits_normally(self):
        code, out = self.run_verify([{"name": "n", "expected": 1, "actual": 1, "ok": True}])
        self.assertEqual(code, 0)
        self.assertIn("[OK] n", out)

    def test_any_mismatch_exits_1(self):
        code, out = self.run_verify([{"name": "a", "expected": 1, "actual": 1, "ok": True},
                                     {"name": "b", "expected": 2, "actual": 3, "ok": False}])
        self.assertEqual(code, 1)
        self.assertIn("[NG] b: 기대 2, 실제 3", out)


class GuardedAndReportTest(unittest.TestCase):
    def test_write_report_never_overwrites_and_records_mode(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            a = rm.write_report("s", "verify", {"x": 1}, Path(d))
            b = rm.write_report("s", "verify", {"x": 2}, Path(d))
            self.assertNotEqual(a, b)
            self.assertEqual(json.loads(a.read_text(encoding="utf-8"))["mode"], "verify")

    def test_guarded_maps_failures_to_exit_codes_and_hides_error_text(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            def boom():
                raise ValueError("neo4j+s://user:secret@host")
            with self.assertRaises(SystemExit) as cm:
                rm.guarded("s", boom, Path(d))
            self.assertEqual(cm.exception.code, 2)
            report = next(Path(d).glob("*/report.json")).read_text(encoding="utf-8")
            self.assertIn("ValueError", report)
            self.assertNotIn("secret", report)                           # 접속 정보가 섞일 수 있어 종류만 남긴다

    def test_guarded_keeps_safety_stop_text(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            def stop():
                raise SystemExit("쓰기 중단: 확인 인자")
            with self.assertRaises(SystemExit):
                rm.guarded("s", stop, Path(d))
            self.assertIn("쓰기 중단", next(Path(d).glob("*/report.json")).read_text(encoding="utf-8"))


class CheckpointAndPublishTest(unittest.TestCase):
    def test_same_namespace_fails_closed_and_releases_even_after_error(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "stop"):
                with rm.evaluation_lock(root, "same"):
                    with self.assertRaisesRegex(SystemExit, "이미 실행 중"):
                        with rm.evaluation_lock(root, "same"):
                            self.fail("busy namespace was not blocked")
                    with rm.evaluation_lock(root, "different"):
                        pass
                    raise ValueError("stop")
            path = root / ".same.eval.lock"
            inode = path.stat().st_ino
            with rm.evaluation_lock(root, "same"):
                self.assertEqual(path.stat().st_ino, inode)

    def test_checkpoint_rejects_truncation_duplicate_and_unterminated_without_mutation(self):
        settings = {"version": 1}
        record = json.dumps({"settings": settings, "key": "k", "value": {"row": 1}})
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "progress.jsonl"
            path.write_text(record + "\n")
            self.assertEqual(rm.Progress(path, settings).done, {"k": {"row": 1}})
            for bad in (record, record + "\n{", record + "\n" + record + "\n"):
                with self.subTest(bad=bad):
                    path.write_text(bad)
                    with self.assertRaisesRegex(SystemExit, "기존 파일을 보존"):
                        rm.Progress(path, settings)
                    self.assertEqual(path.read_text(), bad)

    def test_report_never_replaces_existing_or_publishes_partial_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "report.json"
            with self.assertRaises(TypeError):
                rm.publish_json(path, {"invalid": object()})
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(d).iterdir()), [])
            rm.publish_json(path, {"valid": True})
            with self.assertRaises(FileExistsError):
                rm.publish_json(path, {"valid": False})
            self.assertEqual(json.loads(path.read_text()), {"valid": True})
            self.assertEqual(list(Path(d).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
