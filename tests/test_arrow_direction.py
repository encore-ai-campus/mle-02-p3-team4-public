import unittest

from lineage import verify

REALM, ORQA, PATHS = "2002.08909", "1906.00300", "1911.10470"
T = {REALM: "REALM: Retrieval-Augmented Language Model Pre-Training",
     ORQA: "Latent Retrieval for Weakly Supervised Open Domain Question Answering",
     PATHS: "Learning to Retrieve Reasoning Paths over Wikipedia Graph for Question Answering"}
EVIDENCE = [{"id": f"E:{a}>{b}", "kind": "citation_edge", "citing": T[a], "cited": T[b]}
            for a, b in ((REALM, ORQA), (REALM, PATHS), (PATHS, ORQA))]


def check(answer):
    return verify.check_direction({"answerable": True, "answer": answer, "claims": []}, EVIDENCE)


class ArrowDirectionTest(unittest.TestCase):
    def test_reversed_link_in_a_chain_is_reported(self):
        out = check(f"경로: {T[REALM]} → {T[ORQA]} → {T[PATHS]}이라는 인용 연결이 있습니다.")
        self.assertEqual(len(out), 1)
        self.assertIn("방향이 반대임", out[0])

    def test_chain_in_citation_direction_passes(self):
        self.assertEqual(check(f"경로: {T[REALM]} → {T[PATHS]} → {T[ORQA]}입니다."), [])
        self.assertEqual(check("REALM 논문 → 'Latent Retrieval for Weakly Supervised Open Domain Question Answering'."), [])

    def test_link_absent_from_the_evidence_is_reported(self):
        out = verify.check_direction({"answerable": True, "answer": "", "claims": [{"text": "REALM → Atlas"}]}, EVIDENCE)
        self.assertIn("근거에 없는 인용임", out[0])

    def test_reading_order_is_not_a_citation_direction(self):
        self.assertEqual(check(f"읽기 순서는 {T[ORQA]} → {T[REALM]}입니다."), [])

    def test_arrow_without_a_paper_name_beside_it_is_ignored(self):
        self.assertEqual(check(f"첫 인용(REALM → 추천 논문): 이어서 {T[PATHS]}를 봅니다."), [])
        self.assertEqual(check("검색 → 생성 순서로 동작합니다."), [])

    def test_denied_arrow_passes_and_the_split_sentence_is_still_checked(self):
        self.assertEqual(check("인용은 Atlas → REALM이 아니라 REALM → Latent Retrieval for Weakly Supervised Open Domain Question Answering입니다."), [])
        self.assertEqual(len(check(f"읽기 순서는 {T[ORQA]} → {T[REALM]}이고, 인용 방향도 {T[ORQA]} → {T[REALM]}입니다.")), 1)

    def test_path_broken_over_lines_is_checked(self):
        self.assertEqual(len(check(f"인용 경로:\n{T[ORQA]}\n→ {T[REALM]}")), 1)

    def test_reversed_direction_in_words_is_reported(self):
        long_orqa, long_paths = T[ORQA], T[PATHS]
        for wrong in (f"{long_orqa} 논문은 REALM을 인용합니다.", f"{long_paths}를 {long_orqa}이 인용한 것은 아니고, {long_orqa}이 {long_paths}를 인용합니다.",
                      f"REALM을 인용한 {long_orqa}도 있습니다.", f"REALM은 {long_orqa}에서 인용됩니다.",
                      f"{long_orqa}는 REALM과 {long_paths}를 인용했습니다."):
            self.assertTrue(check(wrong), wrong)

    def test_correct_or_undecided_wording_passes(self):
        for right in (f"REALM은 {T[ORQA]}을 인용하고, {T[PATHS]}도 {T[ORQA]}을 인용합니다.",
                      f"{T[ORQA]}을 인용한 REALM입니다.", f"{T[ORQA]}은 REALM에 인용됩니다.",
                      f"REALM은 {T[PATHS]}와 {T[ORQA]}을 직접 인용합니다.",
                      f"{T[ORQA]}은 REALM을 인용하지 않습니다.", f"{T[ORQA]}이 REALM을 인용했는지는 확인되지 않습니다.",
                      "REALM은 검색기를 함께 학습한다고 설명합니다."):
            self.assertEqual(check(right), [], right)

    def test_review_cases(self):
        o, r, p = T[ORQA], T[REALM], T[PATHS]
        for right in (f"{o} → 어떤 후속 → {r}", f"{o}는 {p}를 인용한 {r}의 선행 연구입니다.", f"{o} → {r}인가요?"):
            self.assertEqual(check(right), [], right)
        self.assertTrue(check(f"읽기 순서와 달리 실제 인용 방향은 {o} → {r}입니다."))


if __name__ == "__main__":
    unittest.main()
