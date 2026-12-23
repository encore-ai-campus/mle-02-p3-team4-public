import unittest
from unittest.mock import patch

from lineage import config, evidence, graph, search


def row(mid):
    s = lambda a, b: [dict(cid=f"{a}>{b}#0", text=f"{a} cites {b}")]
    return dict(start_id="A", start="A", mid_id=mid, mid=mid, end_id="Z", end="Z", labels1=[], source1="s",
                sentences1=s("A", mid), labels2=[], source2="s", sentences2=s(mid, "Z"))


class BetweenPathsTest(unittest.TestCase):
    def fetch(self, session, stage, query, **params):
        self.assertIs(query, graph.PATHS_BETWEEN)
        return [row("M1"), row("M2")] if (params["start"], params["end"]) == ("A", "Z") else []

    def test_two_edges_per_path_in_order(self):
        with patch.object(search.db, "fetch", self.fetch):
            items = search.between_evidence(None, ["Z", "A"])
        self.assertEqual([e["id"] for e in items], ["E:A>M1", "E:M1>Z", "E:A>M2", "E:M2>Z"])

    def test_both_halves_survive_the_evidence_limit(self):
        with patch.object(search.db, "fetch", self.fetch):
            between = search.between_evidence(None, ["A", "Z"])
        noise = [dict(id=f"E:x>{i}", kind="citation_edge", source="graph_hop1", citing="x", cited=str(i),
                      labels=[], text="noise", sentences=[]) for i in range(config.EVIDENCE_LIMIT * 2)]
        ranked = search._paths_first(noise + between, between)
        shown = [e["id"] for e in evidence.select(ranked)]
        self.assertEqual(shown[:4], ["E:A>M1", "E:M1>Z", "E:A>M2", "E:M2>Z"])
        for e in evidence.select(ranked)[:4]:
            self.assertTrue(evidence.shown_sentences(e))

    def test_named_middle_paper_kept_and_pairs_take_turns(self):
        def fetch(session, stage, query, **params):
            if (params["start"], params["end"]) == ("A", "Z"):
                return [row(f"M{i}") for i in range(10)]
            return [row("A")] if (params["start"], params["end"]) == ("Z", "M9") else []

        with patch.object(search.db, "fetch", fetch):
            ids = [e["id"] for e in search.between_evidence(None, ["A", "Z", "M9"])]
        self.assertEqual(len(ids), 2 * config.BETWEEN_PATHS)
        self.assertEqual(ids[:2], ["E:A>A", "E:A>Z"])          # 다른 쌍의 경로도 자리를 얻는다

    def test_cue(self):
        for question in ("어떤 중간 논문을 통해 인용하나", "두 단계 참고문헌", "A에서 거슬러 읽을 때",
                         "Atlas를 거치는 읽기 경로", "둘을 이어 주는 선행 논문", "Atlas까지 이어지는 인용 기록"):
            self.assertTrue(search.PATH_CUE.search(question), question)
        for question in ("RAG는 REALM의 어떤 점을 비용 문제로 지적하나?", "Self-RAG는 검색을 통해 REALM의 어떤 점을 보완하나?",
                         "IRCoT가 DPR을 쓸 때 중간 추론 단계는?",
                         "REALM과 RAG는 검색 단계를 거치나?", "REALM은 검색과 생성이 이어지는 구조인가?"):
            self.assertIsNone(search.PATH_CUE.search(question), question)


if __name__ == "__main__":
    unittest.main()
