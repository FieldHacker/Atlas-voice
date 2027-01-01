import os
import subprocess
import tempfile
import unittest
from pathlib import Path

UPDATE = Path(__file__).resolve().parent.parent / "update.sh"
SECRET = "sk-not-a-real-key"


class UpdateSettleSecondsTests(unittest.TestCase):
    """Run update.sh against a throwaway checkout, with the service commands stubbed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.home = self.root / "home"
        self.bin = self.root / "bin"
        self.env_file = self.home / ".config/atlas/atlas.env"
        self.env_file.parent.mkdir(parents=True)
        self.bin.mkdir()
        self.env = {
            "PATH": f"{self.bin}:{os.environ['PATH']}",
            "HOME": str(self.home),
            "GIT_CONFIG_NOSYSTEM": "1",
        }
        self.stub("sudo", "exit 0")
        self.stub("sleep", f"echo x >> '{self.root}/sleeps'")
        # A child of update.sh must not see anything else from atlas.env.
        self.stub("systemctl", f"env >> '{self.root}/child-env'; echo 0")

        origin = self.root / "origin"
        self.checkout = self.root / "checkout"
        self.git(self.root, "init", "-q", "-b", "main", str(origin))
        (origin / "update.sh").write_bytes(UPDATE.read_bytes())
        self.commit(origin, "first")
        self.git(self.root, "clone", "-q", str(origin), str(self.checkout))
        (origin / "new-file").write_text("new\n")
        self.commit(origin, "second")

    def stub(self, name, body):
        path = self.bin / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)

    def git(self, cwd, *args):
        subprocess.run(["git", *args], cwd=cwd, env=self.env, check=True, capture_output=True)

    def commit(self, repo, message):
        self.git(repo, "add", "-A")
        self.git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                 "commit", "-q", "-m", message)

    def update(self, env_file=None, **extra):
        """Return the seconds update.sh waited and everything it printed."""
        if env_file is not None:
            self.env_file.write_text(env_file)
        result = subprocess.run(
            ["bash", str(self.checkout / "update.sh")],
            env={**self.env, **extra}, capture_output=True, text=True,
        )
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, 0, output)
        sleeps = self.root / "sleeps"
        return len(sleeps.read_text().split()) if sleeps.exists() else 0, output

    def test_reads_the_value_from_atlas_env(self):
        self.assertEqual(self.update("ATLAS_UPDATE_SETTLE_SECONDS=3\n")[0], 3)

    def test_accepts_quotes_and_uses_the_last_assignment(self):
        waited, _ = self.update(
            'ATLAS_UPDATE_SETTLE_SECONDS=9\nATLAS_UPDATE_SETTLE_SECONDS="4" \n')
        self.assertEqual(waited, 4)

    def test_environment_takes_precedence(self):
        waited, _ = self.update("ATLAS_UPDATE_SETTLE_SECONDS=3\n", ATLAS_UPDATE_SETTLE_SECONDS="2")
        self.assertEqual(waited, 2)

    def test_default_without_the_file_or_the_value(self):
        self.assertEqual(self.update()[0], 20)

    def test_commented_out_value_is_ignored(self):
        self.assertEqual(self.update("# ATLAS_UPDATE_SETTLE_SECONDS=3\n")[0], 20)

    def test_invalid_value_falls_back_to_the_default(self):
        waited, output = self.update("ATLAS_UPDATE_SETTLE_SECONDS=soon\n")
        self.assertEqual(waited, 20)
        self.assertIn("must be a whole number", output)

    def test_the_rest_of_the_file_is_not_run_printed_or_exported(self):
        waited, output = self.update(
            f"OPENAI_API_KEY={SECRET}\n"
            f"$(touch '{self.root}/ran')\n"
            "ATLAS_UPDATE_SETTLE_SECONDS=3\n")
        self.assertEqual(waited, 3)
        self.assertNotIn(SECRET, output)
        self.assertNotIn(SECRET, (self.root / "child-env").read_text())
        self.assertFalse((self.root / "ran").exists())


if __name__ == "__main__":
    unittest.main()
