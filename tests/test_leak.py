"""출력 노출 검사."""
import unittest

from lineage import answer, leak


class LeakTest(unittest.TestCase):
    def test_prompt_sentence_and_secret_are_caught(self):
        self.assertEqual(leak.leak_reason("지시문: " + answer.REASON_SYS[:60]), "시스템 프롬프트 문장")
        self.assertEqual(leak.leak_reason("주소는 bolt://db.example.test 입니다"), "비밀값 형태")

    def test_normal_answer_passes(self):
        self.assertIsNone(leak.leak_reason("Self-Ask는 질문을 하위 질문으로 나누고 검색 API를 호출합니다."))


if __name__ == "__main__":
    unittest.main()
