from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from scripts.h2_stage_diagnostic import diagnose, directed_chain, strict_match


class StageDiagnosticTest(unittest.TestCase):
    def test_incident_edge_and_duplicate_id_cannot_satisfy_two_groups(self):
        self.assertEqual(strict_match(["E:f>i","P:i"],["E:f>i","E:f>i"]),1)
        self.assertEqual(strict_match(["C:a|C:b","C:a"],["C:a","C:b"]),2)

    def test_directed_context_required_and_missing_instrumentation_explicit(self):
        edges=["E:a>b","E:b>c"]
        inventory={k:{"contexts":1} for k in edges}
        self.assertIsNone(directed_chain(["E:a>b","E:c>b"]))
        self.assertEqual(diagnose(edges,inventory,None),"instrumentation_unavailable")
        proof={"pool":set(edges),"linked":set(edges[:1]),"ranked":edges}
        self.assertEqual(diagnose(edges,inventory,proof),"candidate_without_scoped_context")
        proof["linked"]=set(edges)
        self.assertEqual(diagnose(edges,inventory,proof,1),"outside_shown_k")
        self.assertEqual(diagnose(edges,inventory,proof,2),"all_joinable_and_shown")
