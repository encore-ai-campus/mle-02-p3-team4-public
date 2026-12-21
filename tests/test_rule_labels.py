import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from load_neo4j import build_rows, split_labels  # noqa: E402
from rule_labels import DEFAULT_LEVEL, LEVELS, aliases, label_edge, mentions, target_info  # noqa: E402

KE = target_info("Bridging the Preference Gap between Retrievers and LLMs", [["Zixuan Ke", "1"], ["Weize Kong", "2"]], 2024)
FID = target_info("Leveraging Passage Retrieval with Generative Models", [["Gautier Izacard", "1"], ["Edouard Grave", "2"]], 2020)
GPT4 = target_info("GPT-4 Technical Report", [["OpenAI", "1"]], 2023)
SELF = target_info("Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection",
                   [["Akari Asai", "1"], ["Zeqiu Wu", "2"], ["Yizhong Wang", "3"]], 2023)


class DefaultIsUnchangedTest(unittest.TestCase):
    def test_default_level_is_r0_and_listed(self):
        self.assertEqual(DEFAULT_LEVEL, "R0")
        self.assertEqual(LEVELS, ("R0", "R1", "R2", "R3"))

    def test_old_call_signature_still_works(self):
        al = ["Izacard"]
        self.assertEqual(label_edge(["We follow Izacard et al."], al), ["USES"])
        self.assertEqual(label_edge(["Some other work."], al), ["UNCLEAR_TARGET"])
        self.assertEqual(label_edge([], al), ["NO_CONTEXT"])
        self.assertEqual(label_edge(["See [12]."], al), ["BACKGROUND"])

    def test_r0_ignores_everything_new(self):
        al = aliases(KE["title"], [["Zixuan Ke", "1"]])                         # 'Ke' 는 2글자라 별칭에서 빠진다
        self.assertEqual(al, [])
        self.assertFalse(mentions("Fine-tuning is popular (Ke et al., 2024).", al))
        self.assertEqual(label_edge(["Fine-tuning is popular (Ke et al., 2024)."], al), ["UNCLEAR_TARGET"])

    def test_split_labels_default(self):
        got = split_labels({}, ["Fine-tuning is popular (Ke et al., 2024)."], [])
        self.assertEqual(got["labels"], ["UNCLEAR_TARGET"])


class LevelsTest(unittest.TestCase):
    def test_r1_two_letter_surname_on_word_boundary(self):
        s = "Fine-tuning is popular (Ke et al., 2024)."
        self.assertFalse(mentions(s, [], KE, "R0"))
        self.assertTrue(mentions(s, [], KE, "R1"))
        self.assertFalse(mentions("Keywords and keys were extracted.", [], KE, "R1"))      # 낱말 일부는 아님
        self.assertFalse(mentions("Kea is a bird.", [], KE, "R1"))

    def test_r2_author_year_pattern(self):
        self.assertFalse(mentions("retrieval, e.g. Grave et al., 2021 show", [], FID, "R1"))
        self.assertTrue(mentions("retrieval, e.g. Grave et al., 2021 show", [], FID, "R2"))
        self.assertTrue(mentions("see (Izacard and Grave 2021)", [], FID, "R2"))
        self.assertTrue(mentions("Grave & Izacard (2021) propose", [], FID, "R2"))

    def test_r2_needs_matching_year(self):
        self.assertFalse(mentions("Wang et al., 2019 propose", [], SELF, "R2"))           # Self-RAG(2023)와 연도가 안 맞음
        self.assertTrue(mentions("Wang et al., 2023 propose", [], SELF, "R2"))            # 한계: 같은 성·연도의 다른 논문과 구분 못 함
        self.assertTrue(mentions("Wang et al., 2024 propose", [], SELF, "R2"))            # 다음 해까지 허용

    def test_r2_without_year_does_nothing(self):
        t = target_info("Some Paper", [["Ann Wang", "1"]], None)
        self.assertFalse(mentions("Wang et al., 2023", [], t, "R2"))

    def test_r3_title_name(self):
        s = "GPT-4 achieves 40.3 on NQ."
        self.assertFalse(mentions(s, [], GPT4, "R2"))
        self.assertTrue(mentions(s, [], GPT4, "R3"))
        self.assertFalse(mentions("GPT-4o is cheaper.", [], GPT4, "R3"))                  # GPT-4o 는 다른 이름
        self.assertFalse(mentions("RAG and LLM pipelines.", [], SELF, "R3"))              # 흔한 약어는 제외

    def test_levels_only_add(self):
        samples = ["Fine-tuning (Ke et al., 2024).", "Grave et al., 2021", "GPT-4 is strong.", "unrelated text", "[3]"]
        for t in (KE, FID, GPT4, SELF):
            for s in samples:
                hit = [mentions(s, [], t, lv) for lv in LEVELS]
                self.assertEqual(hit, sorted(hit), (t["title"], s, hit))                   # 단계가 올라가면 언급이 줄지 않는다

    def test_numbered_citation_counts_at_every_level(self):
        for lv in LEVELS:
            self.assertTrue(mentions("as in prior work [12, 13].", [], KE, lv))

    def test_level_needs_target(self):
        with self.assertRaises(ValueError):
            mentions("text", [], None, "R2")
        with self.assertRaises(ValueError):
            mentions("text", [], KE, "R9")

    def test_label_edge_keeps_other_labels(self):
        ctx = ["We follow (Ke et al., 2024) and it is costly.", "An unrelated sentence."]
        self.assertEqual(label_edge(ctx, [], "R1", KE), ["CRITIQUES", "USES", "UNCLEAR_TARGET"])   # 둘째 문장은 계속 UNCLEAR
        self.assertEqual(label_edge(ctx[:1], [], "R1", KE), ["CRITIQUES", "USES"])
        self.assertEqual(label_edge(ctx[:1], [], "R0"), ["UNCLEAR_TARGET"])


class BuildRowsTest(unittest.TestCase):
    def rows(self):
        rows = [{"pid": "2001.00001", "title": "Citing", "year": 2024, "authors": [["A B", "a1"]], "refs_internal": [], "role": "x"},
                {"pid": "2402.00002", "title": "Bridging the Preference Gap", "year": 2024, "authors": [["Zixuan Ke", "k1"]],
                 "refs_internal": [], "role": "x"}]
        s2 = {"papers": [], "edges": [{"citing": "2001.00001", "cited": "2402.00002", "intents": [], "influential": False,
                                       "contexts": ["Fine-tuning is popular (Ke et al., 2024)."]}]}
        return rows, s2

    def test_default_and_option_through_build_rows(self):
        rows, s2 = self.rows()
        default = build_rows(rows, s2, {})[2][0]
        self.assertEqual((default["labels"], default["label_source"]), (["UNCLEAR_TARGET"], "rule"))
        self.assertEqual(build_rows(rows, s2, {}, "R0")[2][0], default)
        r1 = build_rows(rows, s2, {}, "R1")[2][0]
        self.assertEqual(r1["labels"], ["BACKGROUND"])
        self.assertEqual(r1["labels_rule"], ["BACKGROUND"])

    def test_option_does_not_touch_human_or_claude_labels(self):
        rows, s2 = self.rows()
        lab = {("2001.00001", "2402.00002"): {"claude_checked": "Y", "claude_labels": "USES", "rule_labels": "UNCLEAR_TARGET",
                                              "human_label": "CRITIQUES"}}
        for lv in LEVELS:
            c = build_rows(rows, s2, lab, lv)[2][0]
            self.assertEqual((c["labels"], c["label_source"]), (["CRITIQUES"], "human"))
            self.assertEqual(c["labels_claude"], ["USES"])


if __name__ == "__main__":
    unittest.main()
