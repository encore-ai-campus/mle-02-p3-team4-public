import os
from pathlib import Path
import runpy
import sys
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

from lineage.local_body_guidance import body_guidance

DEFAULT = Path(__file__).resolve().parents[1] / "src/lineage/local_path_app.py"
BODY = "Paper-A 논문에서 청크 추출 비용은 어떻게 달라지나요?"


class Guidance(unittest.TestCase):
    def test_only_explicit_single_paper_body_requests(self):
        self.assertIn("PDF를 선택하거나 검색하지 않습니다", body_guidance(BODY))
        for q in ("Paper-A", "Paper-A가 Paper-B를 직접 인용했나요?",
                  "Paper-A와 Paper-B 논문에서 정확도를 비교해줘."):
            self.assertIsNone(body_guidance(q))

    def test_mixed_requests_get_guidance_and_weather_dataset_remains_scholarly(self):
        for q in (BODY + " 그리고 내일 날씨도 알려줘.",
                  "Paper-A가 Paper-B를 직접 인용했나요? 그리고 내일 날씨도 알려줘."):
            self.assertIn("별개의 요청", body_guidance(q))
        self.assertIn("PDF를 선택하거나 검색하지 않습니다",
                      body_guidance("Paper-A 논문에서 날씨 데이터셋을 어떻게 사용했나요?"))

    def test_standalone_integration_with_streamlit_stub(self):
        ui = ModuleType("streamlit")
        ui.get_option = Mock(return_value="127.0.0.1")
        ui.set_page_config, ui.title, ui.info, ui.error, ui.caption, ui.warning = [Mock() for _ in range(6)]
        ui.subheader = Mock()
        ui.session_state = {}
        ui.text_input, ui.checkbox, ui.button = Mock(return_value=BODY), Mock(return_value=True), Mock(return_value=True)
        demo, supplement, catalog, view = [ModuleType("stub") for _ in range(4)]
        demo.DEMO_QUESTION = "[Paper-A → Paper-B → Paper-C]"
        demo.load_paths = Mock(return_value=([], {}))
        supplement.load_supplement = Mock(return_value=([], {}))
        catalog.load_user_questions, view.render_paths = Mock(return_value=[]), Mock()
        modules = {"streamlit": ui, "lineage.local_path_demo": demo, "lineage.local_path_supplement": supplement,
                   "lineage.user_questions": catalog, "lineage.local_path_view": view}
        with patch.dict(sys.modules, modules), patch.dict(os.environ, {}, clear=True):
            app = runpy.run_path(str(DEFAULT))
            app["main"]()
            self.assertTrue(any("PDF를 선택하거나 검색하지 않습니다" in c.args[0] for c in ui.info.call_args_list))
            demo.load_paths.assert_not_called()
            supplement.load_supplement.assert_not_called()
            ui.error.assert_not_called()
            ui.text_input.return_value = demo.DEMO_QUESTION
            with patch.dict(os.environ, {"LINEAGE_LOCAL_PATH_CONNECTION": "placeholder"}):
                app["main"]()
            demo.load_paths.assert_called_once()
            supplement.load_supplement.assert_called_once()


if __name__ == "__main__":
    unittest.main()
