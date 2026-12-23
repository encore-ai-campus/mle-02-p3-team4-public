"""Public Streamlit guidance regression, with synthetic fixtures and no egress."""

import os
from pathlib import Path
import socket
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]


def _no_io(event, args):
    if (event == "socket.__new__" and args[1] != socket.AF_UNIX) or (
        event.startswith("socket.") and event != "socket.__new__"
    ):
        raise PermissionError("Network use forbidden in public UI test")
    if event == "open" and isinstance(args[0], (str, bytes)) and Path(os.fsdecode(args[0])).name == ".env":
        raise PermissionError("Dotenv forbidden in public UI test")


class LocalGuidanceAppTest(unittest.TestCase):
    def test_guidance_and_existing_graph_route(self):
        # A subprocess makes the audit hook, namespace stubs and Streamlit
        # globals local to this test instead of mutating unittest discovery.
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("OPENAI_", "NEO4J_", "LANGFUSE_", "LINEAGE_"))}
        completed = subprocess.run(
            [sys.executable, "-B", str(Path(__file__).resolve()), "--ui-child"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertIn("7 local UI controls passed", completed.stdout)


def _ui_child():
    sys.addaudithook(_no_io)
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    sys.path.insert(0, str(ROOT / "src"))
    demo, supplement, catalog, view = [ModuleType("synthetic") for _ in range(4)]
    demo.DEMO_QUESTION = "[Paper-A → Paper-B → Paper-C]"
    demo.load_paths = Mock(return_value=([], {}))
    supplement.load_supplement = Mock(return_value=([], {}))
    catalog.load_user_questions = Mock(return_value=[])
    view.render_paths = Mock()
    mocks = {
        "lineage.local_path_demo": demo,
        "lineage.local_path_supplement": supplement,
        "lineage.user_questions": catalog,
        "lineage.local_path_view": view,
    }
    app_path = str(ROOT / "src/lineage/local_path_app.py")
    original = st.get_option

    def server_option(address):
        return lambda name: address if name == "server.address" else original(name)

    with patch.dict(sys.modules, mocks), patch.dict(os.environ), patch.object(
        st, "get_option", side_effect=server_option("127.0.0.1"),
    ):
        app = AppTest.from_file(app_path, default_timeout=10).run()
        checks = (
            ("Paper-A 논문에서 청크 추출 비용은 어떻게 달라지나요?", "PDF를 선택하거나 검색하지 않습니다"),
            ("Paper-A 논문에서 날씨 데이터셋을 어떻게 사용했나요?", "PDF를 선택하거나 검색하지 않습니다"),
            ("Paper-A 논문에서 청크 비용이 얼마나 드나요? 그리고 내일 날씨도 알려줘.", "별개의 요청"),
            ("Paper-A가 Paper-B를 직접 인용했나요? 그리고 내일 날씨도 알려줘.", "별개의 요청"),
        )
        for question, expected in checks:
            app.text_input[0].set_value(question)
            app.checkbox[0].set_value(True)
            app.button[0].click().run()
            if app.exception or app.error or not any(expected in box.value for box in app.info):
                raise AssertionError(f"wrong synthetic guidance: {question}")
        demo.load_paths.assert_not_called()
        supplement.load_supplement.assert_not_called()

        app.text_input[0].set_value(demo.DEMO_QUESTION)
        app.button[0].click().run()
        if app.exception or not any("연결 파일" in box.value for box in app.error):
            raise AssertionError("graph lane did not require a configured connection")
        demo.load_paths.assert_not_called()
        supplement.load_supplement.assert_not_called()

        os.environ["LINEAGE_LOCAL_PATH_CONNECTION"] = "synthetic-placeholder"
        app.button[0].click().run()
        if app.exception or app.error or not any("인용 경로를 찾지 못했습니다" in box.value for box in app.warning):
            raise AssertionError("ordinary graph and supplement lane did not run")
        demo.load_paths.assert_called_once()
        supplement.load_supplement.assert_called_once()

    with patch.dict(sys.modules, mocks), patch.object(st, "get_option", side_effect=server_option("0.0.0.0")):
        app = AppTest.from_file(app_path, default_timeout=10).run()
        if app.exception or not app.error or app.button:
            raise AssertionError("non-loopback screen did not refuse input")
        demo.load_paths.assert_called_once()
        supplement.load_supplement.assert_called_once()

    print("7 local UI controls passed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--ui-child"]:
        _ui_child()
    else:
        unittest.main()
