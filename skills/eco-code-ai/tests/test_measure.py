from __future__ import annotations

import sys
import unittest
import io
from contextlib import redirect_stderr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure import _stats, build_command, main, preflight_sandbox
from unittest.mock import patch
import subprocess


class MeasureTests(unittest.TestCase):
    def test_bubblewrap_is_required_when_sandboxing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not installed"):
            build_command(["echo", "ok"], Path("/tmp"), "bubblewrap", None, {})

    def test_bubblewrap_command_is_network_isolated_and_read_only(self) -> None:
        command = build_command(["python3", "-V"], Path("/workspace"), "bubblewrap", "/usr/bin/bwrap", {})
        self.assertIn("--unshare-all", command)
        self.assertIn("--unshare-user", command)
        self.assertIn("--ro-bind", command)
        self.assertIn("--tmpfs", command)
        self.assertIn("--disable-userns", command)
        self.assertIn("--size", command)
        self.assertEqual(command[-3:], ["--", "python3", "-V"])

    def test_preflight_failure_is_reported_without_running_workload(self) -> None:
        command = ["/usr/bin/bwrap", "--unshare-all", "--", "some-workload"]
        failed = subprocess.CompletedProcess(command, 1, "", "namespace denied")
        with patch("measure.subprocess.run", return_value=failed) as run:
            available, detail = preflight_sandbox(command)
        self.assertFalse(available)
        self.assertEqual(detail, "namespace denied")
        probe = run.call_args.args[0]
        self.assertEqual(probe[-1], "/usr/bin/true")

    def test_preflight_success(self) -> None:
        command = ["/usr/bin/bwrap", "--unshare-all", "--", "some-workload"]
        succeeded = subprocess.CompletedProcess(command, 0, "", "")
        with patch("measure.subprocess.run", return_value=succeeded):
            self.assertEqual(preflight_sandbox(command), (True, None))

    def test_unsandboxed_execution_requires_explicit_acknowledgement(self) -> None:
        with redirect_stderr(io.StringIO()):
            status = main(["--no-sandbox", "--", "true"])
        self.assertEqual(status, 2)

    def test_stats_and_unknown_values(self) -> None:
        result = _stats([1, 2, 3])
        self.assertEqual(result["median"], 2)
        self.assertEqual(result["minimum"], 1)
        self.assertEqual(_stats([None])["median"], None)


if __name__ == "__main__":
    unittest.main()
