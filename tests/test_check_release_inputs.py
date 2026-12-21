from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.check_release_inputs import check

class TestReleaseInputs(unittest.TestCase):
    def setUp(self):
        td=tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.repo=Path(td.name)
        self.git("init","-q")
        self.root=self.repo/"app"
        self.root.mkdir()
        for name in ("good","edit","gone"):
            (self.root/name).write_text("original")
        (self.root/".gitignore").write_text("hidden\n")
        self.git("add",".")
        self.git("-c","user.name=Fixture","-c","user.email=fixture@example.invalid","-c","commit.gpgsign=false","commit","-qm","fixture")

    def git(self,*args):
        subprocess.run(["git",*args],cwd=self.repo,check=True,capture_output=True)

    def test_clean_nested_root(self):
        self.assertTrue(check(self.root,["good"])["all_selected_in_clean_local_head"])

    def test_distinguishes_release_gaps(self):
        (self.root/"edit").write_text("changed")
        (self.root/"gone").unlink()
        for n in ("new","stage","hidden"):
            (self.root/n).write_text("private payload")
        self.git("add","app/stage")
        got=check(self.root,["good","edit","gone","new","stage","hidden"])
        self.assertEqual([r["state"] for r in got["artifacts"]],[
            "clean_in_head","changed","missing","untracked","not_in_head","ignored"])
        self.assertFalse(got["all_selected_in_clean_local_head"])
        self.assertNotIn("private payload",str(got))

    def test_rejects_external_path(self):
        with self.assertRaises(ValueError):
            check(self.root,["../.git/config"])
