import hashlib
import json
import unittest

from scripts.audit_body_scope import audit

class TestBodyScope(unittest.TestCase):
    def sample(self):
        row=dict(chunk_id="a#p2#c0",pid="a",page=2,chunk_no=0,text="Example \u00a0 words")
        raw=json.dumps(row).encode()
        m={"policy":"v4","files":{"chunks.jsonl":{"sha256":hashlib.sha256(raw).hexdigest(),"rows":1}}}
        q={"id":"B","chunk_policy":"v4","evidence":{"pid":"a","page":2,"chunk_ids":["a#p2#c0"],"quote":"example words"}}
        return raw,m,[q]

    def test_absent_and_quote_separated(self):
        a=audit(*self.sample(),{"b"})
        self.assertEqual(a["totals"]["core"]["page_linked"],0)
        self.assertEqual(a["totals"]["export"]["quote_linked"],1)

    def test_wrong_page(self):
        args=self.sample();args[2][0]["evidence"]["page"]=3
        self.assertEqual(audit(*args,{"a"})["totals"]["core"]["page_linked"],0)

    def test_bad_checksum(self):
        raw,m,q=self.sample()
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            audit(raw+b" ",m,q,{"a"})

    def test_wrong_policy(self):
        args=self.sample();args[2][0]["chunk_policy"]="v3"
        with self.assertRaisesRegex(ValueError,"policy mismatch"):
            audit(*args,{"a"})
