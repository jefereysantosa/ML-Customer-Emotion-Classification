import subprocess
import sys
import unittest
from pathlib import Path


class EntrypointSmokeTest(unittest.TestCase):
    def test_cli_help_loads_all_entrypoints(self) -> None:
        root = Path(__file__).resolve().parents[2]
        scripts = (
            "run_audit.py",
            "prepare_data.py",
            "train.py",
            "evaluate.py",
            "register_model.py",
            "monitor_drift.py",
        )
        for script in scripts:
            with self.subTest(script=script):
                result = subprocess.run(
                    [sys.executable, str(root / "scripts" / script), "--help"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
