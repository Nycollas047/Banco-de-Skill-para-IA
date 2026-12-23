"""Pytest configuration for Visual Inference Analyzer evaluation suite."""

from __future__ import annotations

import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

for p in (str(SCRIPTS_DIR), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)
