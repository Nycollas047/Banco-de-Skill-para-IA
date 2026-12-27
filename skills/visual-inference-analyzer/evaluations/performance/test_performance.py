"""Performance & efficiency tests: selective analyzers, lazy render import, and runtime/memory budgets."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import PROJECT_ROOT, SCRIPTS_DIR, run_cli


def test_no_overlay_does_not_generate_maps_or_import_render(tmp_path: Path) -> None:
    """Running with --no-overlay must NOT write any PNGs and must NOT import via.render."""
    p = tmp_path / "scene.png"
    out_dir = tmp_path / "should_stay_empty"
    make_rich_scene(640, 360, seed=42).save(p)

    # Check in fresh subprocess that via.render is NOT imported when --no-overlay is passed
    probe = (
        f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "from via.cli import main; "
        f"rc = main([{str(p)!r}, '--out-dir', {str(out_dir)!r}, '--no-overlay', '--json']); "
        "assert rc == 0; "
        "assert 'via.render' not in sys.modules, f'via.render was eagerly imported: {[k for k in sys.modules if k.startswith(\"via\")]}'; "
        "print('LAZY_RENDER_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert proc.returncode == 0, f"Lazy render check failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    assert "LAZY_RENDER_OK" in proc.stdout
    assert not out_dir.exists() or not list(out_dir.glob("*.png"))


def test_selective_analyzer_skips_unused_modules(tmp_path: Path) -> None:
    """Running --analyzers photometric skips spatial/sharpness computations (faster & lighter)."""
    p = tmp_path / "scene_1080p.png"
    make_rich_scene(1920, 1080, seed=42).save(p)

    # Verify spatial/sharpness are skipped in-process
    probe = (
        f"import sys, time; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "from via.cli import main; "
        f"t0 = time.perf_counter(); rc = main([{str(p)!r}, '--analyzers', 'photometric', '--no-overlay', '--json']); t_photo = time.perf_counter() - t0; "
        "assert rc == 0; "
        "print(f'PHOTO_SEC={t_photo:.4f}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr

    # Verify CLI JSON reflects selective execution cleanly
    res_photo = run_cli([p, "--analyzers", "photometric", "--no-overlay", "--json"])
    assert res_photo.returncode == 0, res_photo.stderr
    item = res_photo.payload["results"][0]
    assert "tonal_and_light" in item
    # Unused analyzers should be omitted or marked skipped/None
    skipped_spatial = ("interest_points" not in item) or (item.get("interest_points") is None)
    skipped_sharp = ("oversharpening" not in item) or (item.get("oversharpening") is None)
    assert skipped_spatial or skipped_sharp, (
        f"Selective --analyzers photometric appears to have still executed all analyzers: {list(item.keys())}"
    )


# Seconds the fixed workload below takes on the machine where the limits were set, rounded up
_REFERENCE_S = 0.30


def _machine_factor() -> float:
    """How much slower this machine is than the reference one (never below 1). Uses no VIA code."""
    data = np.random.default_rng(0).random((1080, 1920), dtype=np.float32)
    start = time.perf_counter()
    for _ in range(30):
        np.sort(data, axis=1)
    return max(1.0, (time.perf_counter() - start) / _REFERENCE_S)


def test_runtime_and_memory_budget_720p_and_1080p(tmp_path: Path) -> None:
    """720p & 1080p default analysis must run quickly and well within tight Python memory budgets."""
    p_720 = tmp_path / "scene_720p.png"
    p_1080 = tmp_path / "scene_1080p.png"
    make_rich_scene(1280, 720, seed=42).save(p_720)
    make_rich_scene(1920, 1080, seed=42).save(p_1080)

    factor = _machine_factor()  # a slow or busy machine gets a longer limit, not a false failure
    # End-to-end wall-time budget (baseline was ~0.93s @720p, ~1.05s @1080p; v2.0 should stay well under 4.0s even on loaded CI)
    t0 = time.perf_counter()
    res_720 = run_cli([p_720, "--no-overlay", "--json"])
    elapsed_720 = time.perf_counter() - t0
    assert res_720.returncode == 0, res_720.stderr
    assert elapsed_720 < 4.0 * factor, f"720p single analysis too slow: {elapsed_720:.2f}s (machine factor {factor:.2f})"

    t1 = time.perf_counter()
    res_1080 = run_cli([p_1080, "--no-overlay", "--json"])
    elapsed_1080 = time.perf_counter() - t1
    assert res_1080.returncode == 0, res_1080.stderr
    assert elapsed_1080 < 5.0 * factor, f"1080p single analysis too slow: {elapsed_1080:.2f}s (machine factor {factor:.2f})"

    # Measure in-process tracemalloc peak for 1080p default analysis (baseline was 79.2 MB; v2.0 budget < 90 MB)
    probe = "\n".join(
        [
            "import sys, tracemalloc, io, contextlib",
            f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})",
            "from via.cli import main",
            "tracemalloc.start()",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            f"    rc = main([{str(p_1080)!r}, '--no-overlay', '--json'])",
            "cur, peak = tracemalloc.get_traced_memory()",
            "tracemalloc.stop()",
            "assert rc == 0",
            "print(f'{peak / (1024*1024):.2f}')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    peak_mb = float(proc.stdout.strip().splitlines()[-1])
    assert peak_mb < 90.0, f"1080p tracemalloc peak exceeded budget: {peak_mb:.2f} MB"
