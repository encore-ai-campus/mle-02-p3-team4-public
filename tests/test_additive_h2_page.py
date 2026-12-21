"""Independent page-level regression for the opt-in H2 lane, no provider."""
from contextlib import ExitStack
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src/lineage/local_path_app.py"

def path(ids):
    hops = [{"id": f"E:{a}>{b}", "citing": a, "cited": b, "context_status": "linked",
             "traversed_with_citation": True, "sentences": [{"cid": f"{a}>{b}#0", "text": "source"}]}
            for a, b in zip(ids, ids[1:])]
    return {"paper_ids": ids, "hops": hops}

def cards(app):
    return [(x.label, tuple(t.value for t in x.text), len(x.get("link_button"))) for x in app.expander]


class AdditiveH2PageTest(unittest.TestCase):
    def setUp(self):
        self.stack = self.enterContext(ExitStack())
        get_option = st.get_option
        self.stack.enter_context(patch.object(st, "get_option", side_effect=lambda n:
                                             "127.0.0.1" if n == "server.address" else get_option(n)))
        self.stack.enter_context(patch("lineage.llm._post", side_effect=AssertionError("provider forbidden")))

    def run_page(self, enabled, question="일반 논문 질문"):
        a = AppTest.from_file(str(APP), default_timeout=35).run()
        a.text_input[0].set_value(question)
        option = next(c for c in a.checkbox if c.key == "local_path_show_supplement")
        option.set_value(enabled)
        a.button[0].click().run()
        self.assertFalse(a.exception)
        return a

    def test_opt_in_and_unavailable_leave_base_source_links_unchanged(self):
        self.stack.enter_context(patch.dict(os.environ, {"LINEAGE_LOCAL_PATH_CONNECTION":"fixture"}))
        base = path(["2401.00001","2401.00002"])
        extra = path(["2401.00001","2401.00002","2401.00003"])
        self.stack.enter_context(patch("lineage.local_path_demo.load_paths", return_value=([base], {})))
        loader = self.stack.enter_context(patch("lineage.local_path_supplement.load_supplement",
                                               return_value=([extra], {})))
        before = cards(self.run_page(False))
        loader.assert_not_called()
        after = cards(self.run_page(True))
        self.assertEqual(after[:len(before)], before)
        self.assertGreater(len(after), len(before))
        self.assertEqual(after[-1][-1], 2)
        loader.return_value = ([base, base], {})
        duplicate = self.run_page(True)
        self.assertEqual(cards(duplicate), before)
        self.assertTrue(any("이미 표시" in info.value for info in duplicate.info))
        loader.side_effect = RuntimeError("private temporary error")
        fail = self.run_page(True)
        self.assertEqual(cards(fail), before)
        self.assertNotIn("private temporary error", "\n".join(w.value for w in fail.warning))
