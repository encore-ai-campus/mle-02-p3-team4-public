"""추론기 근거 목록의 '누가 누구에 대해' 표시."""
import unittest
from unittest.mock import patch

from lineage import answer, evidence, owners

IRCOT, REACT = "2212.10509", "2210.03629"
SENTENCE = "Recently proposed ReAct system frames the problem as generating a sequence of reasoning and action steps."


def edge():
    return {"id": f"E:{IRCOT}>{REACT}", "kind": "citation_edge", "source": "graph_hop1", "citing": "IRCoT: x",
            "cited": "ReAct: y", "labels": [], "text": SENTENCE, "sentences": [{"cid": "c0", "text": SENTENCE}]}


def chunk(text, pid=IRCOT):
    return {"id": f"C:{pid}#p1#c0", "kind": "body", "source": "body", "pid": pid, "title": "IRCoT: x", "page": 1,
            "end_page": 1, "section": "Method", "text": text}


class OwnerTagTest(unittest.TestCase):
    def tag(self, item, found=None):
        found = found or [edge(), item]
        return owners.owner_tag(item, found, owners.short_names(found))

    def test_citation_sentence_names_writer_and_target(self):
        self.assertEqual(self.tag(edge()), "〔IRCoT가 ReAct에 대해 쓴 문장〕 ")

    def test_body_lists_mentioned_papers(self):
        self.assertIn("언급 대상: ReAct.", self.tag(chunk("Unlike REACT, we interleave retrieval.")))

    def test_name_without_hyphen_is_found(self):
        self.assertIn("언급 대상: Self-Ask.", self.tag(chunk("SelfAsk (Press et al., 2022) calls a search API.")))

    def test_body_finds_target_by_citation_sentence(self):
        text = "Recently proposed ReAct-\nstyle. " + SENTENCE.replace("ReAct", "Re-\nAct")
        self.assertIn("언급 대상: ReAct.", self.tag(chunk(text)))

    def test_body_about_itself(self):
        text = "IRCoT makes a separate call for each sentence, an additional computational cost."
        self.assertEqual(self.tag(chunk(text)), "〔IRCoT 본문. IRCoT 자신에 대한 서술〕 ")

    def test_unknown_target_is_not_called_self(self):
        self.assertIn("확인 안 됨", self.tag(chunk("We follow Doe et al. (2020).")))

    def test_only_the_reasoner_table_is_tagged(self):
        self.assertNotIn("〔", evidence.describe(edge()))
        with patch.object(answer, "chat_json", return_value={"claims": []}) as chat:
            answer.generate("q", [edge()])
        self.assertIn("[1] 〔IRCoT가 ReAct에 대해 쓴 문장〕 인용:", chat.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
