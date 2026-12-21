import hashlib
from pathlib import Path
import sys

import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_replug_editions as audit


def samples():
    old = ["arXiv:2301.12652v4"] + [""] * 11
    new = [""] * 14
    new[5] = "A baseline is LLaMA (Touvron\net al., 2023)."
    new[10] = (
        "Hugo Touvron, Many Authors. 2023. Llama 2: "
        "Open foundation and fine-\ntuned chat models."
    )
    return old, new


class AuditReplugEditionsTest(unittest.TestCase):
    def audit_with_pages(self, old, new):
        with mock.patch.object(audit, "read_pinned", side_effect=[old, new]), \
                mock.patch.object(audit, "locate", return_value={"status": "bibliography_entry_unverified"}):
            return audit.audit(Path("older.pdf"), Path("later.pdf"))

    def test_paired_edition_proof(self):
        old, new = samples()
        result = self.audit_with_pages(old, new)
        self.assertFalse(result["eligible_for_ranking"])
        self.assertEqual(result["preprint"]["status"], "not_verified_in_pinned_preprint")
        self.assertEqual(result["publication"]["status"], "citation_resolved")
        for name in ("inline", "bibliography"):
            proof = result["publication"][name]
            extracted = new[proof["page"] - 1][proof["start"]:proof["end"]]
            self.assertEqual(hashlib.sha256(extracted.encode()).hexdigest(), proof["text_sha256"])

    def test_missing_marker_declined(self):
        old, new = samples()
        new[5] = "LLaMA, no reference marker"
        with self.assertRaises(ValueError):
            self.audit_with_pages(old, new)

    def test_duplicate_marker_declined(self):
        old, new = samples()
        new[5] *= 2
        with self.assertRaises(ValueError):
            self.audit_with_pages(old, new)

    def test_wrong_reference_declined(self):
        old, new = samples()
        new[10] = new[10].replace("Llama 2", "Llama 3")
        with self.assertRaises(ValueError):
            self.audit_with_pages(old, new)

    def test_wrong_preprint_declined(self):
        old, new = samples()
        old[0] = old[0].replace("v4", "v3")
        with self.assertRaises(ValueError):
            self.audit_with_pages(old, new)

    def test_hash_checked_before_parser(self):
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "wrong.pdf"
            pdf.write_bytes(b"arbitrary content")
            with mock.patch.object(audit, "PdfReader") as reader:
                with self.assertRaisesRegex(ValueError, "pinned edition"):
                    audit.read_pinned(pdf, audit.PUBLISHED_SHA, 14)
                reader.assert_not_called()
