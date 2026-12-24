"""Regression tests for defects found in the 2026-12-24 audit."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from via.analyzers import gaussian_blur  # noqa: E402
from via.analyzers.fidelity import align_images_auto  # noqa: E402
from via.analyzers.fps import analyze_fps_csv  # noqa: E402
from via.analyzers.sharpness import classify_blur  # noqa: E402


def _texture(seed: int, h: int = 240, w: int = 360) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = gaussian_blur(rng.random((h, w)).astype(np.float32), 2.0)
    return ((t - t.min()) / (t.max() - t.min())).astype(np.float32)


def test_alignment_survives_strong_lighting_change() -> None:
    scene = _texture(1, 280, 400)
    ref = scene[20:260, 20:380]
    cand = scene[11:251, 3:363] * np.linspace(0.15, 2.2, 360, dtype=np.float32)[None, :]
    out = align_images_auto(ref, np.clip(cand, 0.0, 1.0).astype(np.float32))["alignment"]
    assert out["succeeded"] is True
    assert out["shift_xy"] == [17, 9]


def test_alignment_refuses_different_scenes_with_shared_lighting() -> None:
    sky = np.linspace(0.05, 0.95, 240, dtype=np.float32)[:, None]
    a = np.clip(sky + 0.25 * (_texture(2) - 0.5), 0.0, 1.0).astype(np.float32)
    b = np.clip(sky + 0.25 * (_texture(3) - 0.5), 0.0, 1.0).astype(np.float32)
    assert align_images_auto(a, b)["alignment"]["succeeded"] is False


def test_blur_borderline_band_is_inconclusive() -> None:
    assert classify_blur(14.9) == ("none", False)
    assert classify_blur(15.72) == ("none", True)
    assert classify_blur(22.0) == ("mild", False)


def test_one_percent_low_mean_of_worst_frames_sees_hitches(tmp_path: Path) -> None:
    csv = tmp_path / "ft.csv"
    csv.write_text("frametime_ms\n" + "16.667\n" * 990 + "50\n" * 10, encoding="utf-8")
    fps = analyze_fps_csv(csv)
    assert abs(fps["fps_1_pct_low_mean_worst"] - 20.0) < 0.01
    assert fps["fps_1_pct_low"] > 58.0  # percentile definition is unchanged
