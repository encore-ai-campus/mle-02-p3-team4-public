"""적재 실행 방식: 플래그가 없으면 쓰지 않고, 확인 값이 다르면 멈추며, 결과 파일을 덮어쓰지 않는다."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_modes  # noqa: E402


def parse(*argv):
    ap = argparse.ArgumentParser()
    run_modes.add_mode_args(ap, rebuild=True)
    return ap.parse_args(argv)


class RunModes(unittest.TestCase):
    def test_default_is_dry_run(self):
        self.assertEqual(run_modes.resolve_mode(parse()), "dry_run")
        self.assertEqual(run_modes.resolve_mode(parse("--execute")), "execute")
        self.assertEqual(run_modes.resolve_mode(parse("--rebuild")), "rebuild")

    def test_write_needs_matching_name(self):
        for confirm in (None, "other"):
            with self.assertRaises(SystemExit):
                run_modes.check_confirm(confirm, "neo4j")
        run_modes.check_confirm("neo4j", "neo4j")

    def test_compare_marks_difference(self):
        rows = run_modes.compare({"Paper": 2, "CITES": 1}, {"Paper": 2, "CITES": 0})
        self.assertEqual([r["ok"] for r in rows], [True, False])

    def test_result_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eval_main.json"
            self.assertEqual(run_modes.free_path(path), path)
            path.write_text("old")
            self.assertNotEqual(run_modes.free_path(path), path)
            first = run_modes.write_report("x", "dry_run", {}, root=Path(folder))
            self.assertNotEqual(first, run_modes.write_report("x", "dry_run", {}, root=Path(folder)))


if __name__ == "__main__":
    unittest.main()
