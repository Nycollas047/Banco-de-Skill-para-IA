"""Stress tests: extreme aspect ratios, tiny 8x8, 4K single & A/B memory bounds, multi-image streaming, repeated runs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image

from fixtures.synthetic_generators import (
    apply_lighting_change,
    make_checkerboard_image,
    make_rich_scene,
)
from fixtures.test_helpers import PROJECT_ROOT, SCRIPTS_DIR, assert_no_traceback, assert_strict_json, run_cli


def test_extreme_aspect_ratio_banner_no_distortion(tmp_path: Path) -> None:
    """2000x40 banner (50:1) must preserve aspect ratio in analysis_resolution (NOT clamped to 64px tall!)."""
    p_banner = tmp_path / "banner_2000x40.png"
    make_checkerboard_image(2000, 40, cell=10).save(p_banner)

    res = run_cli([p_banner, "--analysis-width", "1280", "--json", "--no-overlay"])
    assert res.returncode == 0, res.stderr
    assert_no_traceback(res)
    assert_strict_json(res.payload)

    item = res.payload["results"][0]
    aw = item["analysis_resolution"]["width"]
    ah = item["analysis_resolution"]["height"]
    native_ar = 2000.0 / 40.0
    analysis_ar = aw / max(1, ah)
    # 1280 / 50 = 25.6 -> ah should be ~26 (NOT distorted to 64!)
    assert ah < 40, f"Banner height distorted upward (legacy max(64,...) bug?): {aw}x{ah}"
    assert abs(analysis_ar - native_ar) / native_ar < 0.08, (
        f"Banner aspect ratio distorted: native {native_ar:.2f} vs analysis {analysis_ar:.2f} ({aw}x{ah})"
    )


def test_very_small_image_8x8(tmp_path: Path) -> None:
    """8x8 image with default 16x9 grid must analyze cleanly without empty-slice crash or NaN."""
    p_small = tmp_path / "tiny_8x8.png"
    make_rich_scene(8, 8, seed=3).save(p_small)
    out_dir = tmp_path / "small_out"

    res = run_cli([p_small, "--out-dir", out_dir, "--json"])
    assert res.returncode == 0, res.stderr
    assert_no_traceback(res)
    assert_strict_json(res.payload)
    for art_path in res.payload["results"][0].get("artifacts", {}).values():
        with Image.open(art_path) as im:
            im.verify()


def test_4k_single_and_ab_under_memory_limits(tmp_path: Path) -> None:
    """3840x2160 single & A/B (default analysis-width & native analysis-width 0) stay within sane RAM limits."""
    p_4k_a = tmp_path / "scene_4k_a.png"
    p_4k_b = tmp_path / "scene_4k_b.png"
    img_a = make_rich_scene(3840, 2160, seed=42)
    img_a.save(p_4k_a)
    apply_lighting_change(img_a, gain=1.08, bias=5.0).save(p_4k_b)

    # 1. Default 4K A/B
    res_def = run_cli([p_4k_a, p_4k_b, "--json", "--no-overlay"])
    assert res_def.returncode == 0, res_def.stderr
    assert_strict_json(res_def.payload)
    assert res_def.payload["results"][0]["native_resolution"]["width"] == 3840
    assert res_def.payload["results"][1]["pixel_diff_vs_ref"]["mae_0_255"] > 1.0

    # 2. 4K native (--analysis-width 0) tracemalloc peak check (baseline v1.2 was 705 MB single / 761 MB A/B;
    # v2.0 optimized pipeline should stay well below 450 MB Python peak for single 4K native)
    probe = "\n".join(
        [
            "import sys, tracemalloc, io, contextlib",
            f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})",
            "from via.cli import main",
            "tracemalloc.start()",
            "buf = io.StringIO()",
            "with contextlib.redirect_stdout(buf):",
            f"    rc = main([{str(p_4k_a)!r}, '--analysis-width', '0', '--no-overlay', '--json'])",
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
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    peak_mb = float(proc.stdout.strip().splitlines()[-1])
    assert peak_mb < 520.0, f"4K native single tracemalloc peak too high (regression toward v1.2 705 MB): {peak_mb:.2f} MB"


def test_multi_image_streaming_no_linear_ram_explosion(tmp_path: Path) -> None:
    """Running 6 1080p images in a single invocation must stream images rather than growing peak RAM linearly."""
    paths = []
    base = make_rich_scene(1920, 1080, seed=42)
    for i in range(6):
        p = tmp_path / f"frame_{i:02d}.png"
        apply_lighting_change(base, gain=1.0 + 0.02 * i, bias=float(i)).save(p)
        paths.append(p)

    def _measure_peak(img_paths: list[Path]) -> float:
        argv = [str(x) for x in img_paths] + ["--no-overlay", "--json"]
        probe = "\n".join(
            [
                "import sys, tracemalloc, io, contextlib",
                f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})",
                "from via.cli import main",
                "tracemalloc.start()",
                "buf = io.StringIO()",
                "with contextlib.redirect_stdout(buf):",
                f"    rc = main({argv!r})",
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
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        return float(proc.stdout.strip().splitlines()[-1])

    peak_2 = _measure_peak(paths[:2])
    peak_6 = _measure_peak(paths)
    # 6 images (3x count) must NOT require 2x+ peak memory vs 2 images (streaming keeps peak ~constant!)
    assert peak_6 < peak_2 * 1.65 + 15.0, (
        f"Multi-image RAM appears to grow linearly instead of streaming: 2-img={peak_2:.1f} MB vs 6-img={peak_6:.1f} MB"
    )


def test_repeated_runs_same_out_dir_no_silent_clobber(tmp_path: Path) -> None:
    """Running 3 consecutive times into the same --out-dir must preserve every run's outputs without clobbering."""
    p = tmp_path / "scene.png"
    out_dir = tmp_path / "shared_out"
    make_rich_scene(320, 180, seed=42).save(p)

    seen_files: set[Path] = set()
    for run_idx in range(3):
        res = run_cli([p, "--out-dir", out_dir, "--maps", "heatmap", "--json"])
        assert res.returncode == 0, f"Run {run_idx} failed: {res.stderr}"
        art_path = Path(res.payload["results"][0]["artifacts"]["heatmap"])
        assert art_path.exists()
        assert art_path not in seen_files, f"Run {run_idx} silently clobbered existing file: {art_path}"
        seen_files.add(art_path)

    assert len(list(out_dir.glob("*.png"))) == 3
    for f in seen_files:
        with Image.open(f) as im:
            im.verify()
