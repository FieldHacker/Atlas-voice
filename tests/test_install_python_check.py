import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_install(python3=None):
    """Run a copy of install.sh with stub commands only, so nothing is installed.

    The sudo stub stops the run, which shows that the Python check let it through.
    """
    with tempfile.TemporaryDirectory() as tmp:
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir()
        (bin_dir / "dirname").symlink_to("/usr/bin/dirname")
        stubs = {"sudo": '#!/bin/sh\necho "sudo $*" >&2\nexit 99\n'}
        if python3 is not None:
            stubs["python3"] = python3
        for name, text in stubs.items():
            (bin_dir / name).write_text(text)
            (bin_dir / name).chmod(0o755)
        script = Path(tmp) / "install.sh"
        script.write_text((ROOT / "install.sh").read_text())
        env = {**os.environ, "PATH": str(bin_dir), "HOME": tmp}
        return subprocess.run(["/bin/bash", str(script)], env=env, capture_output=True, text=True)


class InstallPythonCheckTest(unittest.TestCase):
    def test_stops_before_installing_when_python_is_missing(self):
        result = run_install()
        self.assertEqual(result.returncode, 1)
        self.assertIn("python3 was not found", result.stderr)
        self.assertNotIn("sudo", result.stderr)

    def test_stops_before_installing_when_python_is_too_old(self):
        # Answers the version check like 3.11 does, and prints its version for -V.
        result = run_install('#!/bin/sh\n[ "$1" = "-V" ] && echo "Python 3.11.2" && exit 0\nexit 1\n')
        self.assertEqual(result.returncode, 1)
        self.assertIn("found Python 3.11.2", result.stderr)
        self.assertNotIn("sudo", result.stderr)

    def test_carries_on_when_python_is_new_enough(self):
        result = run_install("#!/bin/sh\nexit 0\n")
        self.assertEqual(result.returncode, 99)
        self.assertIn("sudo apt-get update", result.stderr)


if __name__ == "__main__":
    unittest.main()
