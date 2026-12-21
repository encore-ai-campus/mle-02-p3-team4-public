"""guardrails._check 의 fail-closed 경로와 result_view 의 순수 함수 (NeMo·OpenAI·DB 호출 없음)."""
import asyncio
import os
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lineage import guardrails, result_view  # noqa: E402


def result(stops=(), rail_type="input", response="ok", log=True):
    rails = [SimpleNamespace(
        type=rail_type, name=f"self check {rail_type}", stop=s,
        executed_actions=[SimpleNamespace(
            action_name=f"self_check_{rail_type}", finished_at=1,
            return_value=SimpleNamespace(decision="block" if s else "allow", failed=False),
            llm_calls=[SimpleNamespace(finished_at=1, completion="Yes" if s else "No")],
        )],
    ) for s in stops]
    return SimpleNamespace(log=SimpleNamespace(activated_rails=rails) if log else None, response=response)


def patched(run):
    """_generate 는 코루틴을 만들므로 모의로 바꾸고, 전용 루프 실행도 모의로 바꾼다."""
    return mock.patch.multiple(guardrails, _generate=mock.Mock(return_value=None), run_in_background_loop=run)


class CheckTest(unittest.TestCase):
    def msgs(self, text="질문"):
        return [{"role": "user", "content": text}]

    def test_pass_and_stop(self):
        with patched(mock.Mock(return_value=result([False]))):
            self.assertEqual(guardrails._check("chat", self.msgs(), "input"), (True, "ok"))
        with patched(mock.Mock(return_value=result([True], response="차단 문구"))):
            self.assertEqual(guardrails._check("chat", self.msgs(), "input"), (False, "차단 문구"))

    def test_invalid_rail_evidence_is_unavailable(self):
        unfinished = result([True])
        unfinished.log.activated_rails[0].executed_actions[0].finished_at = None
        wrong_flow = result([True])
        wrong_flow.log.activated_rails[0].name = "wrong flow"
        conflicting = result([True])
        conflicting.log.activated_rails[0].stop = False
        cases = (result(), result([True], rail_type="output"), result([False, True]),
                 unfinished, wrong_flow, conflicting)
        for evidence in cases:
            with patched(mock.Mock(return_value=evidence)):
                with self.assertRaisesRegex(RuntimeError, "guard_unavailable"):
                    guardrails._check("chat", self.msgs(), "input")

    def test_list_response_uses_first_content(self):
        with patched(mock.Mock(return_value=result([False], response=[{"content": "첫 응답"}]))):
            self.assertEqual(guardrails._check("chat", self.msgs(), "input")[1], "첫 응답")

    def test_fail_closed_cases(self):
        cases = {
            "too long": (mock.Mock(return_value=result()), self.msgs("가" * (guardrails.MAX_CHECK_CHARS + 1))),
            "exception": (mock.Mock(side_effect=TimeoutError("t")), self.msgs()),
            "no log": (mock.Mock(return_value=result(log=False)), self.msgs()),
        }
        for name, (run, messages) in cases.items():
            with patched(run):
                with self.assertRaisesRegex(RuntimeError, "guard_unavailable", msg=name):
                    guardrails._check("chat", messages, "input")

    def test_output_leak_is_blocked_before_any_llm_check(self):
        with patched(mock.Mock(side_effect=AssertionError("LLM 검사 금지"))):
            ok, msg = guardrails.check_output("질문", ("키는 " + "sk-" + "0123456789" * 3 + " 입니다"))
        self.assertFalse(ok)
        self.assertIn("비밀값", msg)


class PinnedNemoTest(unittest.TestCase):
    def test_configured_rails_decide_with_fake_model(self):
        from importlib.metadata import version
        from langchain_core.language_models.fake_chat_models import FakeListChatModel
        from nemoguardrails import LLMRails, RailsConfig

        self.assertEqual(version("nemoguardrails"), "0.25.0")
        cases = (
            ("chat", lambda: guardrails.check_input("example")),
            ("documents", lambda: guardrails.check_documents("example", "example source")),
            ("chat", lambda: guardrails.check_output("example", "example answer")),
        )
        for config, check in cases:
            for completion, expected in (("No", True), ("Yes", False), ("Uncertain", None)):
                with self.subTest(config=config, completion=completion):
                    rails = LLMRails(RailsConfig.from_path(str(guardrails.CONFIG_DIR / config)),
                                     llm=FakeListChatModel(responses=[completion]))
                    with mock.patch.dict(guardrails._rails, {config: rails}, clear=True), \
                            mock.patch.object(guardrails, "run_in_background_loop",
                                              side_effect=lambda coroutine, _timeout: asyncio.run(coroutine)):
                        if expected is None:
                            with self.assertRaisesRegex(RuntimeError, "guard_unavailable"):
                                check()
                        else:
                            self.assertIs(check()[0], expected)


class ViewTest(unittest.TestCase):
    def test_labels_ko(self):
        self.assertEqual(result_view.labels_ko(["CRITIQUES", "USES", "NEW"]), "한계 지적, 사용, NEW")
        self.assertEqual(result_view.labels_ko(None), "")

    def test_estimated_cost_known_and_unknown_model(self):
        used = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
        old = os.environ.pop("OPENAI_CHAT_MODEL", None)
        try:
            self.assertAlmostEqual(result_view.estimated_cost(used), 0.75 + 4.50)       # gpt-5.4-mini 단가
            os.environ["OPENAI_CHAT_MODEL"] = "some-unpriced-model"
            self.assertIsNone(result_view.estimated_cost(used))
        finally:
            os.environ.pop("OPENAI_CHAT_MODEL", None)
            if old is not None:
                os.environ["OPENAI_CHAT_MODEL"] = old

    def test_paper_urls_splits_edge_ids(self):
        calls = {}

        class Sess:
            def execute_read(self, fn):
                return fn(self)

            def run(self, query, ids, project):
                calls.update(ids=sorted(ids), query=query, project=project)
                return SimpleNamespace(data=lambda: [{"pid": "A", "url": "u"}])
        out = result_view.paper_urls(Sess(), ["E:A>B", "E:A>C"])
        self.assertEqual(out, {"A": "u"})
        self.assertEqual(calls["ids"], ["A", "B", "C"])
        self.assertEqual(calls["project"], result_view.config.PROJECT_TAG)
        self.assertIn("Paper {project:$project}", calls["query"])
        self.assertEqual(result_view.paper_urls(None, []), {})


if __name__ == "__main__":
    unittest.main()
