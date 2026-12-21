"""사람 검수 화면: 임시 CSV 로만 동작을 확인한다 (실제 data_private 의 검수표는 건드리지 않는다).

REVIEW_CSV 환경변수로 임시 파일을 가리키고, 처음 저장할 때 원본 백업·사람 판정 열 기록·이어하기를 본다.
"""
import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "scripts" / "label_review_app.py")
FIELDS = ["edge", "citing_pid", "citing_title", "cited_pid", "cited_title", "s2_intents", "llm_labels", "llm_reason",
          "evidence_sentence", "all_contexts", "human_label", "human_ok", "claude_label", "claude_agree"]


def row(edge, labels="USES", claude="", agree="", **extra):
    base = {"edge": str(edge), "citing_pid": f"c{edge}", "citing_title": f"인용 논문 {edge}", "cited_pid": f"d{edge}",
            "cited_title": f"피인용 논문 {edge}", "s2_intents": "", "llm_labels": labels, "llm_reason": "사유",
            "evidence_sentence": f"문장 {edge}", "all_contexts": f"문장 {edge}", "human_label": "", "human_ok": "",
            "claude_label": claude, "claude_agree": agree}
    return base | extra


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def button(screen, text):
    return next(b for b in screen.button if text in b.label)


class ReviewAppTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.csv = Path(self.dir.name) / "review.csv"
        write_csv(self.csv, [row(0), row(1, "CRITIQUES|USES", claude="CRITIQUES", agree="IMP"), row(2)])
        patcher = mock.patch.dict(os.environ, {"REVIEW_CSV": str(self.csv)})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.dir.cleanup)

    def start(self):
        screen = AppTest.from_file(APP, default_timeout=30).run()
        self.assertFalse(screen.exception)
        return screen

    def test_shows_priority_row_first_and_does_not_write_until_saved(self):
        before = self.csv.read_bytes()
        screen = self.start()
        self.assertIn("edge 1", screen.caption[0].value)                    # Claude 와 의견이 다른 행(핵심 라벨만 같음)이 먼저
        self.assertEqual(self.csv.read_bytes(), before)
        self.assertFalse(self.csv.with_name("review.orig.csv").exists())

    def test_yes_saves_llm_labels_backs_up_original_once_and_moves_on(self):
        original = self.csv.read_bytes()
        screen = self.start()
        button(screen, "맞음").click()
        screen = screen.run()
        self.assertFalse(screen.exception)
        saved = read_csv(self.csv)
        self.assertEqual((saved[1]["human_ok"], saved[1]["human_label"]), ("Y", "CRITIQUES|USES"))
        self.assertEqual((saved[0]["human_ok"], saved[2]["human_ok"]), ("", ""))              # 다른 행은 그대로
        backup = self.csv.with_name("review.orig.csv")
        self.assertEqual(backup.read_bytes(), original)                                         # 첫 저장 전 원본
        self.assertIn("edge 0", screen.caption[0].value)                                        # 저장한 행은 빠지고 다음 행
        button(screen, "맞음").click()
        screen.run()
        self.assertEqual(backup.read_bytes(), original)                                         # 백업은 덮어쓰지 않는다

    def test_adopt_claude_marks_N_when_labels_differ_and_edit_saves_picked(self):
        screen = self.start()
        button(screen, "Claude 판정 채택").click()
        screen = screen.run()
        saved = read_csv(self.csv)
        self.assertEqual((saved[1]["human_label"], saved[1]["human_ok"]), ("CRITIQUES", "N"))   # LLM 은 두 개, Claude 는 하나
        screen.multiselect[0].set_value(["EXTENDS"]).run()
        button(screen, "수정 저장").click()
        screen.run()
        saved = read_csv(self.csv)
        self.assertEqual((saved[0]["human_label"], saved[0]["human_ok"]), ("EXTENDS", "N"))

    def test_skip_does_not_write_and_resume_shows_only_unreviewed(self):
        screen = self.start()
        button(screen, "건너뛰기").click()
        screen.run()
        self.assertFalse(self.csv.with_name("review.orig.csv").exists())
        rows = read_csv(self.csv)
        rows[1]["human_ok"], rows[1]["human_label"] = "Y", "USES"
        write_csv(self.csv, rows)
        screen = self.start()                                                                    # 껐다 켜도 안 본 행부터
        self.assertNotIn("edge 1", screen.caption[0].value)

    def test_all_done_message(self):
        write_csv(self.csv, [row(0, human_ok="Y", human_label="USES")])
        screen = self.start()
        self.assertTrue(any("모두 끝났습니다" in s.value for s in screen.success))


if __name__ == "__main__":
    unittest.main()
