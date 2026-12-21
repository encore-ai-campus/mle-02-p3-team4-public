"""긴 정상 답변·질문이 길이 상한 때문에 모델 호출 없이 차단되지 않는지 본다 (가짜 LLM, 유료 호출 없음).

1. 16,000자를 넘는 정상 답변이 출력 검사를 통과한다.
2. 그때 검사 모델이 실제로 불린다.
"""
import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from nemoguardrails import LLMRails, RailsConfig

from lineage import guardrails

ANSWER = "Self-RAG는 필요할 때만 검색하는 방식을 학습한다. " * 700                  # 약 2만 자


class LongAnswerTest(unittest.TestCase):
    def test_long_answer_reaches_the_checker_and_passes(self):
        model = FakeListChatModel(responses=["No", "Yes"])
        rails = LLMRails(RailsConfig.from_path(str(guardrails.CONFIG_DIR / "chat")), llm=model)
        result = rails.generate(messages=[{"role": "user", "content": "Self-RAG는 무엇인가?"},
                                          {"role": "assistant", "content": ANSWER}],
                                options={"rails": {"input": False, "output": True, "dialog": False},
                                         "log": {"activated_rails": True}})
        self.assertFalse(any(rail.stop for rail in result.log.activated_rails))
        self.assertEqual(model.i, 1)                                                   # 검사 모델이 한 번 불렸다


if __name__ == "__main__":
    unittest.main()
