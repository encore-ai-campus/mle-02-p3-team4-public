import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from scripts.preflight import NG, OK, check_offline, check_public_offline, main

ROOT = Path(__file__).resolve().parents[1]

class PublicPreflightTest(unittest.TestCase):
    def test_real_public_fixture_passes_and_legacy_is_not_green(self):
        rows=check_public_offline(ROOT)
        self.assertEqual([row[1] for row in rows],[OK,OK])
        self.assertEqual(check_offline(ROOT)[0][1],NG)

    def test_missing_and_symlink_are_not_ready(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.assertEqual(check_public_offline(root)[0][1],NG)
            (root/"fixtures").symlink_to(ROOT/"fixtures")
            self.assertEqual(check_public_offline(root)[0][1],NG)

    def test_chain_missing_its_source_fails_even_when_schema_valid(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            out=root/"fixtures"/"synthetic_graph.json"
            out.parent.mkdir()
            fixture=json.loads((ROOT/"fixtures"/out.name).read_text())
            fixture["edges"][0]["sentences"]=[]
            out.write_text(json.dumps(fixture))
            rows=check_public_offline(root)
            self.assertEqual(rows[0][1],OK)
            self.assertEqual(rows[1][1],NG)

    def test_modes_do_not_read_credentials_or_connect_without_legacy(self):
        with patch("lineage.config.load_env",side_effect=AssertionError("do not read env")), patch(
             "lineage.graph.connect",side_effect=AssertionError("do not connect")):
            self.assertEqual(main(["--offline"]),0)
            self.assertEqual(main(["--no-db"]),1)
            self.assertEqual(main(["--require-body"]),1)
