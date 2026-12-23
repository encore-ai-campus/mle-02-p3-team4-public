import unittest

from scripts.ragas_eval import local_judge_settings


class LocalJudgeTest(unittest.TestCase):
    def test_missing_names_are_reported_without_values(self):
        with self.assertRaises(SystemExit) as caught:
            local_judge_settings({"HYEMI_API_KEY": "secret-value"})
        self.assertIn("HYEMI_BASE_URL", str(caught.exception))
        self.assertNotIn("secret-value", str(caught.exception))

    def test_embedding_is_optional(self):
        found = local_judge_settings({"HYEMI_BASE_URL": "http://x/v1", "HYEMI_MODEL": "m"})
        self.assertIsNone(found["embed_model"])
        self.assertEqual(found["api_key"], "none")

if __name__ == "__main__":
    unittest.main()
