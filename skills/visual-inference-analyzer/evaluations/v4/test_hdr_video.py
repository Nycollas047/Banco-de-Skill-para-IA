"""HDR video: known nits in, the same nits out; SDR refused; and what the real clips of 2026-12-28 taught."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
SCRIPT = ROOT / "scripts" / "analyze_visual_inference.py"
W, H, FRAMES = 160, 96, 40
# PQ signal of each brightness, from BT.2408 table 1 and ST 2084; not computed with VIA's own curve
PQ = {0: 0.0, 100: 0.5081, 203: 0.5807, 1000: 0.7518, 4000: 0.9026}

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")


def _run(*args: object) -> tuple[int, dict]:
    done = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True, timeout=300)
    return done.returncode, json.loads(done.stdout)


def _ycc(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    """R'G'B' to 10-bit limited range BT.2020 non-constant luminance."""
    r, g, b = rgb
    y = 0.2627 * r + 0.6780 * g + 0.0593 * b
    return round(64 + 876 * y), round(512 + 896 * (b - y) / 1.8814), round(512 + 896 * (r - y) / 1.4746)


def _clip(path: Path, patches: list[tuple[float, float, float]], *, transfer: str = "smpte2084", spike: bool = False,
          moving: bool = True, extra: tuple[str, ...] = ()) -> Path:
    """Vertical bars of the given signal values, lossless, 10 bits."""
    planes = np.zeros((3, H, W), "<u2")
    for i, rgb in enumerate(patches):
        planes[:, :, i * W // len(patches):(i + 1) * W // len(patches)] = np.array(_ycc(rgb))[:, None, None]
    if spike:
        planes[0, 5, 5] = _ycc((PQ[4000],) * 3)[0]
    frames = [np.roll(planes, 8 * i if moving else 0, axis=2) for i in range(FRAMES)]
    primaries, matrix = ("bt709", "bt709") if transfer == "bt709" else ("bt2020", "bt2020nc")
    tags = [] if transfer == "" else ["-color_trc", transfer, "-color_primaries", primaries, "-colorspace", matrix, "-color_range", "tv"]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv444p10le", "-s", f"{W}x{H}", "-r", "20", "-i", "-",
         "-c:v", "ffv1", *tags, *extra, str(path)], input=b"".join(f.tobytes() for f in frames), check=True)
    return path


def _measure(path: Path) -> dict:
    from via.analyzers.hdr_video import measure_hdr_video
    from via.analyzers.media_probe import probe_video

    return measure_hdr_video(path, probe_video(path), 6)


@needs_ffmpeg
def test_known_nits_come_back(tmp_path: Path) -> None:
    grey = [(PQ[n],) * 3 for n in (0, 100, 203, 1000)]
    found = _measure(_clip(tmp_path / "pq.mkv", grey))
    assert found["hdr_status"] == "verified_hdr" and found["transfer_function"] == "PQ" and found["bit_depth"] == 10
    assert found["solid_peak_nits"] == pytest.approx(1000, rel=0.01)
    assert found["brightest_frame_average_nits"] == pytest.approx((0 + 100 + 203 + 1000) / 4, rel=0.01)
    assert found["black_pct"] == pytest.approx(25, abs=0.5)
    assert found["outside_srgb_pct"] == 0


@needs_ffmpeg
def test_pure_bt2020_red_is_outside_srgb_and_grey_is_not(tmp_path: Path) -> None:
    found = _measure(_clip(tmp_path / "red.mkv", [(PQ[203], 0.0, 0.0), (PQ[203],) * 3]))
    assert found["outside_srgb_pct"] == pytest.approx(50, abs=1)


@needs_ffmpeg
def test_one_hot_pixel_is_not_the_peak(tmp_path: Path) -> None:
    found = _measure(_clip(tmp_path / "spike.mkv", [(PQ[100],) * 3, (PQ[1000],) * 3], spike=True))
    assert found["peak_nits"] > 3500 and found["solid_peak_nits"] == pytest.approx(1000, rel=0.01)
    assert any("solid_peak_nits" in w for w in found["warnings"])


@needs_ffmpeg
def test_hlg_uses_the_nominal_display_and_says_so(tmp_path: Path) -> None:
    found = _measure(_clip(tmp_path / "hlg.mkv", [(0.75,) * 3, (0.0,) * 3], transfer="arib-std-b67"))
    assert found["solid_peak_nits"] == pytest.approx(203, rel=0.01)  # BT.2408: HLG 75% is reference white
    assert any("nominal 1000-nit" in w for w in found["warnings"])


@needs_ffmpeg
def test_low_range_in_an_hdr_file_is_pointed_out(tmp_path: Path) -> None:
    low = _measure(_clip(tmp_path / "low.mkv", [(PQ[100],) * 3, (PQ[203],) * 3]))
    high = _measure(_clip(tmp_path / "high.mkv", [(PQ[100],) * 3, (PQ[1000],) * 3]))
    assert low["little_headroom"] and not high["little_headroom"]


@needs_ffmpeg
@pytest.mark.parametrize("transfer, status", [("bt709", "sdr_only"), ("", "unverifiable")])
def test_no_nits_without_an_hdr_curve(tmp_path: Path, transfer: str, status: str) -> None:
    code, out = _run("--video", _clip(tmp_path / "x.mkv", [(0.5,) * 3, (0.9,) * 3], transfer=transfer), "--answer", "--verify", "hdr_brightness")
    assert code == 0
    contract = out["answer_contract"]
    assert not contract["can_state"] and "cannot be stated" in contract["say_instead"][0]
    assert not any(".hdr." in f["id"] or "nits" in f["unit"] for f in out["facts"])
    assert any("HDR ON" in m for m in contract["must_mention"]) == (status == "sdr_only")


@needs_ffmpeg
def test_command_line_answer_and_options(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "pq.mkv", [(PQ[100],) * 3, (PQ[1000],) * 3])
    code, out = _run("--video", clip, "--check-hdr", "--hdr-samples", 5, "--answer")
    assert code == 0 and any("hdr_brightness" in c for c in out["answer_contract"]["can_state"])
    fact = next(f for f in out["facts"] if f["id"] == "video:hdr.solid_peak_nits")
    assert fact["value"] == pytest.approx(1000, rel=0.01) and fact["scope"]["at_s"]
    assert any("5 frames spread" in m for m in out["answer_contract"]["must_mention"])
    code, out = _run("--video", clip)
    assert "hdr" not in out and any("--check-hdr" in w for w in out["warnings"])
    code, out = _run("--video", clip, "--check-hdr", "--hdr-samples", 1)
    assert code == 1 and out["error"]["code"] == "bad_video_option"


@needs_ffmpeg
def test_a_still_window_is_reported(tmp_path: Path) -> None:
    grey = [(0.3,) * 3, (0.6,) * 3]
    _, still = _run("--video", _clip(tmp_path / "s.mkv", grey, transfer="bt709", moving=False))
    _, moving = _run("--video", _clip(tmp_path / "m.mkv", grey, transfer="bt709"))
    assert any("Almost nothing moves" in w for w in still["warnings"])
    assert not any("Almost nothing moves" in w for w in moving["warnings"])


def test_sdr_noise_in_an_hdr_still_is_not_wide_gamut() -> None:
    from via.analyzers.hdr import _compute_hdr_pixel_metrics

    rng = np.random.default_rng(3)
    grey = np.full((80, 80, 3), PQ[100], np.float32) + rng.normal(0, 0.002, (80, 80, 3)).astype(np.float32)
    assert _compute_hdr_pixel_metrics(grey, "PQ", "BT.2020", None)["wide_gamut_outside_srgb_pct"] == 0
    red = np.zeros((80, 80, 3), np.float32)
    red[..., 0] = PQ[203]
    assert _compute_hdr_pixel_metrics(red, "PQ", "BT.2020", None)["wide_gamut_outside_srgb_pct"] == 100


def test_black_frame_gets_one_notice_and_nothing_else(tmp_path: Path) -> None:
    dark = np.random.default_rng(1).integers(0, 3, (270, 480, 3)).astype(np.uint8)
    Image.fromarray(dark).save(tmp_path / "black.png")
    _, out = _run(tmp_path / "black.png", "--summary", "--no-overlay")
    assert [d["id"] for d in out["diagnostics"]] == ["img1:IMG-BLACK"]
    assert "almost_black" in out["inputs"][0]["flags"]


def test_blur_in_a_video_frame_is_only_a_check(tmp_path: Path) -> None:
    from PIL import ImageFilter

    rng = np.random.default_rng(5)
    blocks = Image.fromarray(rng.integers(0, 255, (18, 32, 3)).astype(np.uint8)).resize((960, 540), Image.Resampling.NEAREST)
    blocks.filter(ImageFilter.GaussianBlur(9)).save(tmp_path / "soft.png")

    def severity(*extra: str) -> str:
        _, out = _run(tmp_path / "soft.png", "--style", "painterly", "--summary", "--no-overlay", *extra)
        return next(d["severity"] for d in out["diagnostics"] if d["id"].endswith("SHP-BLUR"))

    assert severity() == "P1" and severity("--source-lossy") == "P2"


def test_a_flat_grey_or_a_dark_scene_with_a_light_is_still_judged(tmp_path: Path) -> None:
    Image.new("RGB", (320, 180), (80, 82, 85)).save(tmp_path / "grey.png")
    night = np.zeros((180, 320, 3), np.uint8)
    night[80:90, 150:160] = 220
    Image.fromarray(night).save(tmp_path / "night.png")
    for name in ("grey.png", "night.png"):
        _, out = _run(tmp_path / name, "--summary", "--no-overlay")
        assert "img1:IMG-BLACK" not in [d["id"] for d in out["diagnostics"]]
