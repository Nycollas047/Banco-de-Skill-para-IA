"""Audit block C (D8): the speed limit is relative to a reference version, and the workflow points at real files."""

from __future__ import annotations

import importlib.util
import re
import shutil

import pytest

from fixtures.test_helpers import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location("compare_performance", PROJECT_ROOT / "benchmarks" / "compare_performance.py")
perf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perf)

WORKFLOW = PROJECT_ROOT.parents[1] / ".github" / "workflows" / "via.yml"
BASE = {"wall_s": 1.0, "peak_rss_mb": 100.0}


@pytest.mark.parametrize(
    "new,expected",
    [
        ({"wall_s": 1.20, "peak_rss_mb": 100.0}, "ok"),
        ({"wall_s": 1.30, "peak_rss_mb": 100.0}, "worse"),
        ({"wall_s": 0.60, "peak_rss_mb": 130.0}, "worse"),
        (None, "failed"),
    ],
)
def test_a_case_is_judged_against_the_reference(new, expected):
    assert perf.judge(BASE, new, 1.25) == expected


def test_tiny_differences_and_new_cases_do_not_fail():
    assert perf.judge({"wall_s": 0.10, "peak_rss_mb": 20.0}, {"wall_s": 0.18, "peak_rss_mb": 28.0}, 1.25) == "ok"
    assert perf.judge(None, BASE, 1.25) == "new"


@pytest.mark.skipif(not hasattr(__import__("os"), "getuid"), reason="the benchmark needs the resource module")
def test_a_real_slowdown_is_caught(tmp_path):
    slow = tmp_path / "slow"
    shutil.copytree(PROJECT_ROOT / "scripts", slow / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    entry = slow / "scripts" / "analyze_visual_inference.py"
    code = entry.read_text(encoding="utf-8")
    marker = "from __future__ import annotations\n"
    assert marker in code
    entry.write_text(code.replace(marker, marker + "import time\ntime.sleep(4)\n"), encoding="utf-8")
    options = ["--baseline", str(PROJECT_ROOT), "--repeats", "2", "--only", "all@720p", "--limit", "1.5"]
    assert perf.main(options) == 0
    assert perf.main([*options, "--candidate", str(slow)]) == 1


@pytest.mark.skipif(not WORKFLOW.is_file(), reason="only in the repository, not in the packaged skill")
def test_the_workflow_points_at_files_that_exist():
    text = WORKFLOW.read_text(encoding="utf-8")
    for folder in set(re.findall(r"evaluations/(\w+)", text)):
        assert (PROJECT_ROOT / "evaluations" / folder).is_dir(), folder
    assert "benchmarks/compare_performance.py" in text
    # every test folder runs in the complete job
    assert "python -m pytest -q evaluations\n" in text
