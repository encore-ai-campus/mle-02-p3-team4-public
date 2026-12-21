"""쿼리 로그와 실패 단계 기록. 검사 오류만 주입하고 실제 요청 로깅을 검사한다.

1. 답변 실행과 검색만 실행 모두 검사를 못 하면 실패 단계와 오류 종류를 남긴다.
2. 질문 밖의 문장(예외 메시지)은 남기지 않는다.
3. 요청 안의 쿼리는 값·건수와 함께 기록한다.
"""
import logging
import unittest
from unittest.mock import patch

from lineage import app, guardrails, query_log


class Lines(logging.Handler):
    def __init__(self):
        super().__init__()
        self.text = ""

    def emit(self, record):
        self.text += record.getMessage() + "\n"


class RequestLoggingTest(unittest.TestCase):
    def setUp(self):
        self.file = Lines()                              # 실제 파일 로거에 붙인 handler
        query_log.file_logger.addHandler(self.file)
        self.addCleanup(query_log.file_logger.removeHandler, self.file)

    def assert_failed_at_input_guard(self, run):
        with patch.object(guardrails, "check_input", side_effect=RuntimeError("guard_unavailable")) as check, \
                self.assertLogs("lineage.query_log", "ERROR") as captured, self.assertRaises(RuntimeError):
            run(None, "question")
        check.assert_called_once_with("question")
        self.assertNotIn("guard_unavailable", "\n".join(captured.output))
        self.assertIn("stage=input_guard type=RuntimeError", captured.output[0])
        self.assertIn("FAILED_STAGE : input_guard", self.file.text)
        self.assertNotIn("guard_unavailable", self.file.text)

    def test_answer_request_records_the_failed_stage(self):
        self.assert_failed_at_input_guard(app.run_question)

    def test_search_only_request_records_the_failed_stage(self):
        self.assert_failed_at_input_guard(app.run_search)

    def test_queries_in_a_request_are_logged(self):
        with query_log.request("논문 계보 탐색: test") as log:
            with query_log.record_query("lineage_papers", "RETURN $n", {"n": 1}) as entry:
                entry["rows"] = 1
            log["status"] = "browsed"
        for text in ("QUERY [lineage_papers]", "RETURN 1", "STATUS : browsed", "QUERY_COUNT : 1"):
            self.assertIn(text, self.file.text)


if __name__ == "__main__":
    unittest.main()
