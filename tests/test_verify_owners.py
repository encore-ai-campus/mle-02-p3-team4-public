"""근거의 주인 검사: 누가 쓴 인용 문장인가, 남는 근거가 없으면 무엇을 쓰라고 하는가."""
import unittest
from unittest.mock import patch

from lineage import config, verify

FLARE, IRCOT, SURVEY = "2305.06983", "2212.10509", "2407.09417"


def edge(a, b, citing="FLARE: Active Retrieval", cited="IRCoT"):
    return {"id": f"E:{a}>{b}", "kind": "citation_edge", "source": "graph_hop1", "citing": citing, "cited": cited,
            "labels": [], "text": ""}


BODY = {"id": f"C:{IRCOT}#p3#c0", "kind": "body", "source": "body", "pid": IRCOT, "title": "Interleaving Retrieval",
        "page": 3, "end_page": 3, "section": "Method", "text": "IRCoT retrieves at each step"}
OWN, OTHER = f"E:{FLARE}>{IRCOT}", f"E:{SURVEY}>{IRCOT}"
EVIDENCE = [edge(FLARE, IRCOT), edge(SURVEY, IRCOT, citing="A Survey"), BODY]


def claim(text, *ids):
    return {"text": text, "evidence_ids": list(ids), "sentences": [{"cid": x, "text": "", "evidence_id": x} for x in ids]}


class OwnerTest(unittest.TestCase):
    def test_other_papers_sentence_is_removed_from_relation_claim(self):
        fixed, lost, _ = verify.check_owners([claim("FLARE와 IRCoT는 검색을 쓴다", OWN, OTHER)], EVIDENCE)
        self.assertEqual(fixed[0]["evidence_ids"], [OWN])
        self.assertEqual([s["evidence_id"] for s in fixed[0]["sentences"]], [OWN])
        self.assertEqual(lost, {})

    def test_relation_claim_with_only_other_sentences_is_lost(self):
        _, lost, _ = verify.check_owners([claim("FLARE와 IRCoT는 검색을 쓴다", OTHER)], EVIDENCE)
        self.assertIn("'인용: FLARE: Active Retrieval → IRCoT'", lost[0])
        self.assertIn("'본문: Interleaving Retrieval'", lost[0])
        self.assertNotIn("A Survey", lost[0])

    def test_single_paper_claim_may_use_another_papers_description(self):
        fixed, lost, _ = verify.check_owners([claim("IRCoT는 단계마다 검색한다", OTHER)], EVIDENCE)
        self.assertEqual((fixed[0]["evidence_ids"], lost), ([OTHER], {}))

    def test_generic_name_is_not_a_paper(self):
        self.assertEqual(verify.named_papers("IRCoT는 RAG 방식이다", EVIDENCE), {IRCOT})


JUDGED = "FLARE는 IRCoT를 이전 문장 방식으로 평가했다"
OWN_BODY = dict(BODY, id=f"C:{FLARE}#p5#c0", pid=FLARE, title="Active Retrieval",
                text="Previous-sentence approaches such as IRCoT trigger retrieval every sentence")
SILENT_BODY = dict(OWN_BODY, id=f"C:{FLARE}#p1#c0", text="We retrieve when tokens have low confidence")
AUTHOR_YEAR = ("An invented earlier study (Jiang et al., 2023) lets a prompt decide when to look things up, "
               "but in this made-up example a trained choice works better")


class JudgingClaimTest(unittest.TestCase):
    def kept(self, text, evidence, *ids):
        return verify.check_owners([claim(text, *ids)], evidence)[0][0]["evidence_ids"]

    def evidence(self):
        own = dict(edge(FLARE, IRCOT), text="IRCoT belongs to this category")
        other_target = dict(edge(FLARE, "1911.00172", cited="kNN-LM"), text="passive retrieval")
        return [own, other_target, dict(edge(SURVEY, IRCOT, citing="A Survey"), text="x"), BODY, OWN_BODY, SILENT_BODY]

    def test_only_the_authors_words_about_the_target(self):
        ids = [OWN, f"E:{FLARE}>1911.00172", OTHER, BODY["id"], OWN_BODY["id"], SILENT_BODY["id"]]
        self.assertEqual(self.kept(JUDGED, self.evidence(), *ids), [OWN, OWN_BODY["id"]])

    def test_subject_particle_decides_the_author(self):
        self.assertEqual(self.kept("IRCoT를 FLARE는 한계가 있다고 지적했다", self.evidence(), OWN, BODY["id"]), [OWN])

    def test_edge_without_a_sentence_is_not_enough(self):
        _, lost, judged = verify.check_owners([claim(JUDGED, OWN)], [edge(FLARE, IRCOT), BODY])
        self.assertEqual(judged, {0})
        self.assertIn("없음", lost[0])

    def test_body_that_cites_by_author_year_counts(self):
        selfrag = "2310.11511"
        told = dict(edge(selfrag, FLARE, citing="Self-RAG", cited="Active Retrieval"), text=AUTHOR_YEAR,
                    sentences=[{"cid": "c", "text": AUTHOR_YEAR}])
        chunk = dict(BODY, id=f"C:{selfrag}#p3#c0", pid=selfrag, title="Self-RAG", text="... " + AUTHOR_YEAR + " ...")
        self.assertEqual(self.kept("Self-RAG는 FLARE를 프롬프트 방식이라고 지적했다", [told, chunk], chunk["id"]), [chunk["id"]])


class NodeTest(unittest.TestCase):
    def state(self, attempts, text):
        draft = {"answerable": True, "answer": "a", "claims": [claim(text, OTHER),
                                                               claim("IRCoT는 단계마다 검색한다", BODY["id"])]}
        return {"question": "q", "draft": draft, "evidence": EVIDENCE, "attempts": attempts, "trace": []}

    def test_first_attempt_retries_without_calling_the_judge(self):
        with patch.object(verify, "judge") as judge:
            out = verify.verification_node(self.state(1, JUDGED))
        judge.assert_not_called()
        self.assertFalse(out["check"]["ok"])

    def test_last_attempt_holds_a_judging_claim_without_support(self):
        with patch.object(verify, "judge") as judge:
            out = verify.verification_node(self.state(config.MAX_REASON_ATTEMPTS, JUDGED))
        judge.assert_not_called()
        self.assertEqual(out["status"], "held")

    def test_last_attempt_drops_other_relation_claims(self):
        both = {"results": [{"i": i, "verdict": "supported"} for i in range(2)], "answers_question": True}
        remaining = {"results": [{"i": 0, "verdict": "supported"}], "answers_question": True}
        with patch.object(verify, "judge", side_effect=[both, remaining]):
            out = verify.verification_node(self.state(config.MAX_REASON_ATTEMPTS, "FLARE와 IRCoT는 검색을 쓴다"))
        self.assertEqual(out["status"], "answered")
        self.assertEqual([c["text"] for c in out["draft"]["claims"]], ["IRCoT는 단계마다 검색한다"])


if __name__ == "__main__":
    unittest.main()
