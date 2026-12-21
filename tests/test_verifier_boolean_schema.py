"""문자열·숫자가 답변 여부나 검증 결과를 바꾸지 못하게 한다."""
import unittest

from lineage import schemas


class DecisionBooleanTest(unittest.TestCase):
    def test_decision_fields_reject_coercion(self):
        for schema, field, defaults in [
            (schemas.Draft, "answerable", {}),
            (schemas.Verdict, "answers_question", {"results": []}),
            (schemas.Verdict, "conflicting", {"results": [], "answers_question": True}),
        ]:
            for invalid in ("false", "true", 0, 1):
                with self.subTest(field=field, invalid=invalid):
                    with self.assertRaises(ValueError):
                        schemas.check(schema, {**defaults, field: invalid})
            for valid in (False, True):
                data = {**defaults, field: valid}
                self.assertIs(schemas.check(schema, data), data)

    def test_omitting_optional_conflict_still_works(self):
        data = {"results": [], "answers_question": False}
        self.assertIs(schemas.check(schemas.Verdict, data), data)
