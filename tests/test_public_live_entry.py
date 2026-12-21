from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]

class OptionalLiveEntryTest(unittest.TestCase):
    def test_public_default_fails_closed_to_synthetic_demo(self):
        with patch.dict("os.environ",{"LINEAGE_ENABLE_LIVE":"0"}), patch(
             "lineage.graph.connect",side_effect=AssertionError("no DB")), patch(
             "lineage.llm._post",side_effect=AssertionError("no model")):
            app=AppTest.from_file(str(ROOT/"src/lineage/streamlit_app.py")).run()
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any("가상 최신 연구" in i.value and "가상 기초 연구" in i.value for i in app.subheader))
