"""Exercise installer routing and failure handling without installing packages."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


BOOTSTRAP = Path(__file__).resolve().parents[1] / "scripts" / "bootstrap.sh"


class BootstrapTests(unittest.TestCase):
    def run_installer(self, *arguments, extra_env=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "calls.jsonl"
            conda = root / "conda"
            conda.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['BOOTSTRAP_TEST_LOG'], 'a') as stream:\n"
                "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if os.environ.get('BOOTSTRAP_TEST_FAIL_TORCH') and "
                "'torch==2.8.0+cu128' in sys.argv:\n"
                "    print('simulated PyTorch download failure', file=sys.stderr)\n"
                "    sys.exit(7)\n",
                encoding="utf-8",
            )
            conda.chmod(0o755)
            environment = dict(os.environ)
            environment.pop("PIP_INDEX_URL", None)
            environment.pop("TORCH_INDEX_URL", None)
            environment.update({
                "PATH": f"{root}{os.pathsep}{environment['PATH']}",
                "BOOTSTRAP_TEST_LOG": str(log),
            })
            environment.update(extra_env or {})
            result = subprocess.run(
                ["bash", str(BOOTSTRAP), *arguments],
                capture_output=True, text=True, env=environment, timeout=15,
            )
            calls = [
                json.loads(line) for line in log.read_text().splitlines()
            ] if log.exists() else []
            return result, calls

    def test_default_simulation_streams_every_command_and_separates_indexes(self):
        result, calls = self.run_installer()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(calls[0], ["env", "create", "-f", "environment.yml"])
        self.assertTrue(all(
            call[:4] == ["run", "--no-capture-output", "-n", "orca"]
            for call in calls[1:]
        ))
        installs = [call for call in calls if "install" in call]
        self.assertEqual(len(installs), 3)
        self.assertIn("https://download.pytorch.org/whl/cu128", installs[0])
        for call in installs[1:]:
            self.assertIn("https://pypi.tuna.tsinghua.edu.cn/simple", call)
        self.assertIn("requirements-simulation.txt", installs[1])
        self.assertIn("--no-build-isolation", installs[2])
        self.assertIn("requirements-build.txt", installs[2])
        self.assertTrue(any("@78fd485fa82d9b9a063fb4985e371814587e666a" in item
                            for item in installs[2]))
        self.assertEqual(calls[-1][-4:], ["python", "-m", "pip", "check"])
        self.assertIn("--profile simulation", result.stdout)
        self.assertIn("[5/5]", result.stdout)

    def test_existing_training_environment_skips_creation_and_simulation(self):
        for arguments in (
            ("--skip-conda", "--training-only"),
            ("--training-only", "--skip-conda"),
        ):
            with self.subTest(arguments=arguments):
                result, calls = self.run_installer(*arguments)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(any(call[0] == "env" for call in calls))
                installs = [call for call in calls if "install" in call]
                self.assertEqual(len(installs), 2)
                self.assertIn("requirements-training.txt", installs[1])
                self.assertNotIn("requirements-simulation.txt", str(calls))
                self.assertNotIn("nvidia-curobo", str(calls))
                self.assertIn("--profile training", result.stdout)

    def test_explicit_package_indexes_are_respected(self):
        result, calls = self.run_installer(
            "--skip-conda",
            extra_env={
                "PIP_INDEX_URL": "https://pypi.org/simple",
                "TORCH_INDEX_URL": "https://example.invalid/cu128",
            },
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        installs = [call for call in calls if "install" in call]
        self.assertIn("https://example.invalid/cu128", installs[0])
        self.assertNotIn("https://pypi.org/simple", installs[0])
        for call in installs[1:]:
            self.assertIn("https://pypi.org/simple", call)

    def test_download_failure_stops_before_remaining_installs(self):
        result, calls = self.run_installer(
            "--skip-conda", extra_env={"BOOTSTRAP_TEST_FAIL_TORCH": "1"},
        )
        self.assertEqual(result.returncode, 7)
        self.assertIn("PyTorch CUDA wheel download", result.stderr)
        self.assertNotIn("Environment ready", result.stdout)
        self.assertNotIn("requirements-simulation.txt", str(calls))
        self.assertNotIn("'check'", str(calls))

    def test_unknown_option_does_not_modify_environment(self):
        result, calls = self.run_installer("--training-onyl")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown option", result.stderr)
        self.assertEqual(calls, [])

    def test_help_does_not_modify_environment(self):
        result, calls = self.run_installer("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--skip-conda", result.stdout)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
