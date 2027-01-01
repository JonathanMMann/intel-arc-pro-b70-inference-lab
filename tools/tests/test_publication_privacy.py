"""Negative controls for publication checks without real credentials or services."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from publication_privacy import findings, publication_paths


class Tests(unittest.TestCase):
    def test_blocks_credentials_paths_and_private_urls_without_returning_values(self):
        token = "hf_" + "a" * 32
        home = "/" + "home/" + "sample-person/file"
        private_url = "http://" + "10." + "77.8.9:8799/view"
        results = findings(token + "\n" + home + "\n" + private_url, "artifacts/example.json")
        self.assertEqual({r[0] for r in results}, {"credential token", "home-directory path", "private service URL", "private network literal in public artifact"})
        self.assertNotIn(token, repr(results))
        self.assertNotIn(private_url, repr(results))
        self.assertEqual(results[0][1], 1)

    def test_loopback_public_attribution_and_explicit_fake_fixtures_are_allowed(self):
        text = "http://127.0.0.1:8000/v1 http://[::1]:8000/v1 " + "owner@" + "users.noreply.github.com"
        self.assertEqual(findings(text, "README.md"), [])
        self.assertEqual(findings("noreply@" + "github.com", "README.md"), [])
        fixture = "http://" + "user:pass@127.0.0.1:8000/v1 Bearer " + "offline-secret"
        self.assertEqual(findings(fixture, "benchmarks/tests/test_transport.py"), [])
        self.assertEqual(findings("Bearer " + "local-test-secret", "benchmarks/tests/test_transport.py"), [])
        self.assertEqual({r[0] for r in findings(fixture, "artifacts/receipt.json")}, {"credential in URL", "bearer credential"})

    def test_git_ignored_cache_is_not_published_but_force_tracked_files_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / ".gitignore").write_text("private/\n__pycache__/\n")
            (root / "private").mkdir()
            private = root / "private/credentials.json"
            private.write_text("{}")
            self.assertNotIn(private, publication_paths(root))
            subprocess.run(["git", "add", "--force", "private/credentials.json"], cwd=root, check=True)
            self.assertIn(private, publication_paths(root))

    def test_artifact_container_metadata_is_blocked(self):
        text = '{"container_' + 'id":"fixture","id":"' + 'a' * 64 + '"}'
        rules = {rule for rule, _ in findings(text, "artifacts/state.json")}
        self.assertEqual(rules, {"operational metadata in public artifact", "container identity in public artifact"})


if __name__ == "__main__":
    unittest.main()
