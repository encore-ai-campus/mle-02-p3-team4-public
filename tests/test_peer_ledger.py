import json, subprocess, sys, tempfile, unittest
from pathlib import Path
from scripts.peer_ledger import audit
def run(rows, gold={}):
    return audit(json.dumps({"usage":{"calls":123},"runs":[{"rows":rows}]}).encode(),json.dumps(gold).encode())
class TestAudit(unittest.TestCase):
    def test_wrong_reason(self):
        r=run([dict(id="NE-08",status="held",ok=True,reason_code="scope")],{"NE-08":{"status":"held","reason_code":"no_support"}})["rows"][0]
        self.assertIs(r["status_match"],True);self.assertIs(r["reason_match"],False)
    def test_unknown_not_zero_or_ok(self):
        r=run([dict(id="A",ok=True,question="secret",answer="secret",request_id="secret")])["rows"][0]
        for k in ("calls","elapsed_ms","reason_match","status_match"):self.assertIsNone(r[k])
        self.assertNotIn("secret",str(r))
    def test_route_and_explicit_fallback(self):
        row=run([dict(id="A",route="graph",fallback=False)],[dict(id="A",expected_route="vector",expected_fallback=False)])["rows"][0]
        self.assertIs(row["route_match"],False)
        self.assertIs(row["fallback_match"],True)
        row=run([dict(id="A",route="graph",fallback="true",answer="retry")],{"A":{"route":"graph","fallback":True}})["rows"][0]
        self.assertIs(row["route_match"],True)
        self.assertIsNone(row["fallback_match"])
        self.assertIsNone(row["fallback"])
        with self.assertRaises(ValueError):
            run([],{"A":{"fallback":"false"}})
    def test_actual_status_aliases(self):
        for obs, expected, match in (
            ("held", "WITHHELD", True),
            ("out_of_scope", "WITHHELD", True),
            ("withheld", "out_of_scope", False),
            ("out_of_scope", "out_of_scope", True),
            ("blocked_input", "WITHHELD", False),
            ("answered", "ANSWERED", True),
        ):
            with self.subTest(obs=obs, expected=expected):
                r=run([dict(id="A",status=obs)],[dict(id="A",expected_status=expected)])["rows"][0]
                self.assertIs(r["status_match"],match)
    def test_conflicting_reason_is_unknown(self):
        r=run([dict(id="A",reason_code="wrong",withheld_reason="right")],{"A":{"reason_code":"right"}})["rows"][0]
        self.assertIsNone(r["reason_match"]);self.assertTrue(r["reason_conflict"])
    def test_native_contract(self):
        r=run([dict(id="A",status="held",withheld_reason="wrong")],[dict(id="A",expected_status="held",expected_reason="right",question="private")])["rows"][0]
        self.assertTrue(r["status_match"]);self.assertFalse(r["reason_match"])
    def test_native_no_reason(self):
        r=run([dict(id="A",status="held",withheld_reason="wrong")],[dict(id="A",expected_status="held")])["rows"][0]
        self.assertTrue(r["status_match"]);self.assertIsNone(r["reason_match"])
    def test_modern(self):
        r=run([dict(id="A",withheld_reason="conflicting_evidence",seconds=0.2,embedding_calls=1,shown_evidence_ids=[],verified=False)])["rows"][0]
        self.assertEqual((r["reason_code"],r["elapsed_ms"],r["embedding_calls"],r["shown_count"],r["verified"]),("conflicting_evidence",200,1,0,False))
    def test_zero(self):
        r=run([dict(id="B",calls=0,elapsed_ms=0)])["rows"][0];self.assertEqual(r["calls"],0);self.assertEqual(r["elapsed_ms"],0)
    def test_duplicate(self):
        with self.assertRaises(ValueError):run([dict(id="A"),dict(id="A")])
    def test_missing(self): self.assertEqual(run([],{"K":{"status":"held"}})["unobserved_contract_ids"],["K"])
    def test_cli(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); (p/"a").write_text('{"runs":[{"rows":[{"id":"A"}]}]}');(p/"b").write_text('{}')
            x=subprocess.check_output([sys.executable,str(Path(__file__).resolve().parents[1]/"scripts"/"peer_ledger.py"),p/"a",p/"b"])
            self.assertEqual(json.loads(x)["rows"][0]["id"],"A")
