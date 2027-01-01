"""History checks cover deleted file versions and identity metadata."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_git_history import audit


class Tests(unittest.TestCase):
    def repository(self, directory):
        root = Path(directory)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        subprocess.run(["git", "config", "user.name", "Fixture"], cwd=root, check=True)
        subprocess.run(["git", "config", "user.email", "1+fixture@" + "users.noreply.github.com"], cwd=root, check=True)
        return root

    def commit(self, root):
        subprocess.run(["git", "add", "--all"], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "Fixture revision"], cwd=root, check=True)

    def test_clean_complete_history_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.repository(folder)
            (root / "README.md").write_text("Public fixture\n")
            self.commit(root)
            result = audit(root)
            self.assertEqual(result["commits"], 1)
            self.assertEqual(result["findings"], [])

    def test_clean_tip_cannot_hide_deleted_private_content_or_old_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            root = self.repository(folder)
            subprocess.run(["git", "config", "user.email", "fixture@" + "mail.invalid"], cwd=root, check=True)
            private = "/" + "home/" + "sample-person/file"
            (root / "old.txt").write_text(private)
            self.commit(root)
            (root / "old.txt").unlink()
            (root / "README.md").write_text("Clean tip\n")
            subprocess.run(["git", "config", "user.email", "1+fixture@" + "users.noreply.github.com"], cwd=root, check=True)
            self.commit(root)
            result = audit(root)
            self.assertEqual(result["commits"], 2)
            self.assertEqual(result["findings_by_rule"]["home-directory path"], 1)
            self.assertEqual(result["findings_by_rule"]["non-noreply author"], 1)
            self.assertEqual(result["findings_by_rule"]["non-noreply committer"], 1)
            self.assertNotIn(private, repr(result))


if __name__ == "__main__":
    unittest.main()
