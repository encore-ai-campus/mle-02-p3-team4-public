import json
import unittest

from scripts.check_eval_questions import PATH, problems


class EvalQuestionsTest(unittest.TestCase):
    def test_approved_list_is_complete(self):
        self.assertEqual(problems(json.loads(PATH.read_text(encoding="utf-8"))), [])

    def test_duplicates_and_missing_are_reported(self):
        row = {"id": "A", "type": "1-hop", "question": " "}
        self.assertEqual(len(problems({"questions": [row, row]})), 3)


if __name__ == "__main__":
    unittest.main()
