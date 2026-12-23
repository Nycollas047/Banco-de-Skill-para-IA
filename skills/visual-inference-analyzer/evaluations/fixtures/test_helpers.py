"""Shared CLI execution and assertion helpers for the Visual Inference Analyzer test suite."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

EVAL_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = EVAL_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
ENTRYPOINT = SCRIPTS_DIR / "analyze_visual_inference.py"


@dataclass
class CLIResult:
    returncode: int
    stdout: str
    stderr: str
    payload: dict[str, Any] | None


def run_cli(
    args: Sequence[str | Path],
    *,
    expect_json: bool = True,
    timeout: float = 120.0,
) -> CLIResult:
    """Invoke scripts/analyze_visual_inference.py in a fresh Python subprocess."""
    cmd = [sys.executable, str(ENTRYPOINT), *[str(a) for a in args]]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        cwd=str(PROJECT_ROOT),
    )
    payload = None
    if expect_json and proc.stdout.strip():
        try:
            payload = json.loads(proc.stdout)
        except json.JSONDecodeError:
            payload = None
    return CLIResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        payload=payload,
    )


def assert_strict_json(obj: Any) -> str:
    """Verify object serializes cleanly with allow_nan=False (no NaN / Inf)."""
    return json.dumps(obj, allow_nan=False)


def assert_no_traceback(res: CLIResult) -> None:
    """Ensure CLI never leaks a raw Python traceback on stdout or stderr."""
    assert "Traceback (most recent call last):" not in res.stderr, f"Raw traceback in stderr:\n{res.stderr}"
    assert "Traceback (most recent call last):" not in res.stdout, f"Raw traceback in stdout:\n{res.stdout}"


def is_low_risk(level: str) -> bool:
    return level.strip().lower() in {"low", "baixo"}


def is_elevated_risk(level: str) -> bool:
    return level.strip().lower() in {"moderate", "high", "moderado", "alto"}


def is_high_risk(level: str) -> bool:
    return level.strip().lower() in {"high", "alto"}
