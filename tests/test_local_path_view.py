from unittest import TestCase
from unittest.mock import patch

from lineage import local_path_view as view


class LocalPathViewTest(TestCase):
    def test_distinct_quotes_for_two_and_three_hops(self):
        for n in (2, 3):
            ids = [f"2401.0000{i}" for i in range(n + 1)]
            hops = [{"citing": a, "cited": b, "context_status": "linked",
                     "sentences": [{"cid": f"{a}>{b}#0", "text": f"Excerpt {a}"}]}
                    for a, b in zip(ids, ids[1:])]
            with self.subTest(n=n), patch.object(view, "st") as ui:
                view.render_paths([{"hops": hops}])
                for a,b in zip(ids,ids[1:]):
                    ui.text.assert_any_call(f"{a}>{b}#0 · Excerpt {a}")
                self.assertEqual(ui.link_button.call_count, n)
                ui.warning.assert_not_called()

    def test_partial_path_never_reuses_another_pairs_quote(self):
        hop = {"citing": "b", "cited": "c", "context_status": "linked",
               "sentences": [{"cid": "a>b#0", "text": "First hop"}]}
        with patch.object(view, "st") as ui:
            view.render_paths([{"hops": [hop, dict(hop, context_status="unverified")]}])
        self.assertEqual(ui.warning.call_count, 2)
        ui.link_button.assert_not_called()
        self.assertFalse(any("First hop" in call.args[0] for call in ui.text.call_args_list))

    def test_minimal_pair_distinguishes_reverse_step_and_missing_quote(self):
        a = {"citing": "a", "cited": "b", "traversed_with_citation": True,
             "context_status": "linked", "sentences": [{"cid": "a>b#0", "text": "First"}]}
        b = {"citing": "b", "cited": "c", "traversed_with_citation": True,
             "context_status": "linked", "sentences": [{"cid": "b>c#0", "text": "Second"}]}
        cases = [
            (b, "정방향 경로", 0),
            (dict(b, traversed_with_citation=False), "역방향 탐색 포함", 0),
            (dict(b, sentences=a["sentences"]), "부분 경로", 1),
            (dict(b, traversed_with_citation=None), "탐색 방향 기록", 0),
        ]
        for second, expected, warnings in cases:
            with self.subTest(expected=expected), patch.object(view, "st") as ui:
                view.render_paths([{"hops": [a, second]}])
                self.assertTrue(any(expected in call.args[0]
                                    for call in ui.caption.call_args_list))
                self.assertEqual(ui.warning.call_count, warnings)
