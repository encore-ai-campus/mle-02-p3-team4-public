""""검색만" 에서 보이면 안 되는 결과 (API·DB 없음, 실제 화면 함수).

1. 그래프에 없는 이름이나 관련 없는 질문은 검사 호출 없이 out_of_scope 다.
2. 범위 밖·차단 결과는 화면과 계약에 검색 자료가 없다.
"""
import unittest

from streamlit.testing.v1 import AppTest

from lineage import app

BASE = {"evidence": [], "linked": [], "authors": [], "route": "hybrid", "route_reason": "r", "ranking": "rrf"}


def screen(status: str):
    from lineage.result_view import show_search
    show_search({"status": status, "result": None, "request_id": "r"})


class SearchOnlyTest(unittest.TestCase):
    def test_out_of_scope_is_decided_without_a_model_call(self):
        unknown = BASE | {"unknown": ["Mamba"], "linked": ["p"]}
        unrelated = BASE | {"evidence": [{"id": "x", "source": "vector", "score": 0.0}]}
        for result in (unknown, unrelated):
            self.assertEqual(app.search_status("q", result), "out_of_scope")

    def test_hidden_results_are_not_shown(self):
        for status, box in (("out_of_scope", "info"), ("blocked_document", "warning")):
            at = AppTest.from_function(screen, args=(status,)).run()
            self.assertFalse(at.exception)
            self.assertEqual((len(getattr(at, box)), len(at.text), len(at.markdown)), (1, 0, 0))
            out = app.to_contract({"status": status, "result": None, "request_id": "r",
                                   "withheld_reason": "out_of_scope" if status == "out_of_scope" else None}, True)
            self.assertEqual((out["status"] in ("WITHHELD", "BLOCKED"), out["ranked_evidence"]), (True, []))


if __name__ == "__main__":
    unittest.main()
