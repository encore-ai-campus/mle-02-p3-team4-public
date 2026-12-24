import unittest

from lineage.verify import check_owners

RAG, DPR, REALM = "2005.11401", "2004.04906", "2002.08909"


def edge(a, b):
    return {"id": f"E:{a}>{b}", "kind": "citation_edge", "citing": a, "cited": b, "labels": [], "text": "x", "sentences": []}


class GenericOwnerTest(unittest.TestCase):
    def test_rag_papers_own_citation_is_kept(self):
        evidence = [edge(RAG, DPR), edge(DPR, REALM)]
        for half, e in enumerate(evidence, 1):
            e["chain"] = [(1, RAG, DPR, REALM, "RAG", "DPR", "REALM", half)]
        claim = {"text": "RAG에서 REALM으로 이어지는 중간 논문은 DPR입니다.", "evidence_ids": [e["id"] for e in evidence]}
        claims, lost, _ = check_owners([claim], evidence)
        self.assertEqual((claims[0]["evidence_ids"], lost), ([e["id"] for e in evidence], {}))

    def test_method_word_outside_a_path_is_not_a_paper(self):
        evidence = [edge(RAG, DPR)]
        claim = {"text": "RAG 방식에서 REALM은 DPR을 사용합니다.", "evidence_ids": [evidence[0]["id"]]}
        claims, lost, _ = check_owners([claim], evidence)
        self.assertEqual((claims[0]["evidence_ids"], list(lost)), ([], [0]))

    def test_third_papers_sentence_is_still_dropped(self):
        evidence = [edge(RAG, DPR)]
        claim = {"text": "REALM은 DPR을 사용합니다.", "evidence_ids": [evidence[0]["id"]]}
        claims, lost, _ = check_owners([claim], evidence)
        self.assertEqual((claims[0]["evidence_ids"], list(lost)), ([], [0]))


if __name__ == "__main__":
    unittest.main()
