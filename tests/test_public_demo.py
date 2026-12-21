from pathlib import Path
import unittest
from streamlit.testing.v1 import AppTest
class PublicDemo(unittest.TestCase):
    def test_forward_graph_and_sources(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/"demo.py")).run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(any(v.value=="가상 최신 연구 → 가상 중간 연구 → 가상 기초 연구" for v in app.subheader))
        self.assertEqual(sum("합성 예시:" in v.value for v in app.markdown),2)
        app.selectbox[0].select("root").run()
        app.selectbox[1].select("seed").run()
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertTrue(app.warning)
