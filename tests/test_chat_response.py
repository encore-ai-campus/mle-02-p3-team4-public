"""채팅 응답 형식과 실패 상태를 모의 전송으로 검증한다."""
import unittest
from unittest.mock import patch

from lineage import answer, llm


class ChatResponseTest(unittest.TestCase):
    def setUp(self):
        for setting, value in (("FAILURES", 0), ("USAGE", dict.fromkeys(llm.USAGE, 0))):
            patcher = patch.object(llm, setting, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_malformed_content_is_sanitized_and_held(self):
        for raw in ([], {"choices": []}, *({"choices": [{"message": {"content": value}}]}
                                           for value in (None, "not-json-secret", "[]"))):
            with self.subTest(raw=raw), patch.object(llm, "_post", return_value=raw):
                with self.assertRaisesRegex(llm.ChatResponseError, "^채팅 응답이 JSON 객체 형식이 아닙니다\\.$"):
                    llm.chat_json("system", "user")
                self.assertFalse(answer.generate("질문", [])["answerable"])
        self.assertEqual(llm.FAILURES, 10)

    def test_valid_response_with_untrusted_optional_usage(self):
        raw = {"choices": [{"message": {"content": '{"answerable": false}'}}],
               "usage": {"prompt_tokens": True, "completion_tokens": -1}}
        with patch.object(llm, "_post", return_value=raw):
            self.assertEqual(llm.chat_json("system", "user"), {"answerable": False})
        self.assertEqual(llm.USAGE, {"calls": 1, "prompt_tokens": 0, "completion_tokens": 0})

    def test_transport_error_is_not_mislabeled_as_invalid_draft(self):
        with patch.object(llm, "_post", side_effect=OSError("network")):
            with self.assertRaisesRegex(OSError, "network"):
                answer.generate("질문", [])
