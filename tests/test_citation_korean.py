import unittest
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from lineage import result_view


class CitationKorean(unittest.TestCase):
    def test_korean_first_english_kept(self):
        with patch.object(result_view, "st") as st:
            result_view.show_sentences([dict(cid="a>b>0", text="We use DPR.", ko="DPR을 사용한다.")], {})
        self.assertEqual([c.args[0] for c in st.text.call_args_list], ["DPR을 사용한다.", "We use DPR."])

    def test_missing_translation_shows_english(self):
        with patch.object(result_view, "st") as st:
            result_view.show_sentences([dict(cid="a>b>0", text="We use DPR.")], {})
        st.text.assert_not_called()
        self.assertIn("We use DPR.", st.caption.call_args.args[0])

    def test_attach_needs_same_english(self):
        same, other = dict(cid="a>b#0", text="We use  DPR."), dict(cid="a>b#1", text="Changed.")
        sess = MagicMock()
        sess.run.return_value = [dict(cid="a>b#0", text="We use DPR.", ko="가"),
                                 dict(cid="a>b#1", text="Old.", ko="나")]
        result_view.attach_citation_korean(sess, {"status": "answered", "evidence": [{"sentences": [same, other]}]})
        self.assertEqual((same.get("ko"), other.get("ko")), ("가", None))

    def test_korean_body_inside_collapsed_list_renders(self):
        def app():
            import streamlit as st

            from lineage import result_view

            with st.expander("검색된 근거 전체"):
                result_view.show_preview(dict(kind="body", source="body", id="C:x", text="english", ko="한글"))

        run = AppTest.from_function(app).run()
        self.assertEqual([e.message for e in run.exception], [])


if __name__ == "__main__":
    unittest.main()
