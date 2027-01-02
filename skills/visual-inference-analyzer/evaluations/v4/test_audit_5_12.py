"""The ten bugs of the 5.11 audit, plus pacing and the areas left out of a video. One test per finding, known truth."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import ENTRYPOINT, PROJECT_ROOT, assert_no_traceback, run_cli
from via.analyzers.av_sync import match_events
from via.analyzers.motion import is_duplicate
from via.analyzers.temporal_effects import FlashMeter

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not installed"
)


def _png(path: Path, array: np.ndarray) -> Path:
    Image.fromarray(array.astype(np.uint8)).save(path)
    return path


def _ground(seed: int = 5) -> np.ndarray:
    """A textured 320x180 scene."""
    blocks = np.random.default_rng(seed).integers(30, 120, (45, 80, 3), dtype=np.uint8)
    return np.repeat(np.repeat(blocks, 4, 0), 4, 1)


# -- flat and black pictures ------------------------------------------------------------------------


@pytest.mark.parametrize("value", [0, 128, 255])
def test_a_flat_picture_is_reported_instead_of_crashing(tmp_path, value):
    flat = _png(tmp_path / "flat.png", np.full((90, 160, 3), value))
    res = run_cli([flat, "--analyzers", "all,integrity,look", "--no-overlay", "--json"])
    assert res.returncode == 0, res.stdout
    assert_no_traceback(res)


def test_a_black_frame_gets_no_art_reading(tmp_path):
    black = _png(tmp_path / "black.png", np.zeros((90, 160, 3)))
    res = run_cli([black, "--suggest", "--analyzers", "look", "--no-overlay"], expect_json=False)
    assert res.returncode == 0, res.stdout
    assert "Não deu para medir" in res.stdout


# -- logs and pipes ---------------------------------------------------------------------------------


def _log(path: Path, frame_times, encoding: str = "utf-8") -> Path:
    path.write_text("MsBetweenPresents\n" + "\n".join(f"{t:.3f}" for t in frame_times), encoding=encoding)
    return path


def test_a_utf16_frame_time_log_is_read(tmp_path):
    res = run_cli(["--fps-csv", _log(tmp_path / "w.csv", [16.67] * 200, "utf-16"), "--json"])
    assert res.returncode == 0, res.stdout
    assert res.payload["fps"]["sample_count"] == 200


def test_a_closed_pipe_ends_quietly():
    proc = subprocess.Popen(
        [sys.executable, str(ENTRYPOINT), "--list-capabilities"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(PROJECT_ROOT),
    )
    proc.stdout.read(10)
    proc.stdout.close()
    errors = proc.stderr.read()
    proc.wait(timeout=60)
    assert b"Traceback" not in errors and b"BrokenPipe" not in errors


# -- pacing -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("times, uneven", [([8.33, 25.0] * 300, True), ([16.67] * 600, False)])
def test_alternating_frames_are_uneven_pacing(tmp_path, times, uneven):
    res = run_cli(["--fps-csv", _log(tmp_path / "p.csv", times), "--json"])
    pct = res.payload["fps"]["uneven_pacing_pct"]
    assert (pct > 90.0) if uneven else (pct == 0.0)
    assert ("FPS-UNEVEN-PACING" in res.stdout) is uneven


# -- repeated frames --------------------------------------------------------------------------------


def test_a_thin_vertical_thing_moving_is_not_a_repeated_frame():
    still = np.full((180, 320), 0.3, np.float32)
    moved = still.copy()
    moved[60:100, 150:153] = 0.9  # 3 px wide, 40 tall
    assert not is_duplicate(np.abs(moved - still))


def test_a_flat_sprite_moving_one_pixel_is_not_a_repeated_frame():
    before = np.full((180, 320), 0.3, np.float32)
    after = before.copy()
    before[70:110, 100:130] = 0.8
    after[70:110, 101:131] = 0.8  # only two columns one pixel wide differ
    assert not is_duplicate(after - before)


def test_scattered_compression_speckle_is_still_a_repeated_frame():
    diff = np.zeros((180, 320), np.float32)
    rng = np.random.default_rng(1)
    diff[rng.integers(0, 180, 200), rng.integers(0, 320, 200)] = 12 / 255
    assert is_duplicate(diff)


# -- sync drift -------------------------------------------------------------------------------------


def test_a_drifting_track_is_named_drift():
    visual = [1.0, 2.7, 3.9, 6.1, 8.0, 10.4, 12.2, 14.9, 16.3, 18.8]
    sounds = [t + 0.030 + 0.012 * t for t in visual]  # 720 ms per minute
    result = match_events(visual, sounds, 1 / 60, 20.0)
    assert result["status"] == "drift"
    assert result["drift_ms_per_min"] == pytest.approx(720, abs=60)
    assert result["offset_last_ms"] > result["offset_first_ms"] + 150


def test_a_constant_offset_is_not_called_drift():
    visual = [1.0, 2.7, 3.9, 6.1, 8.0, 10.4, 12.2]
    result = match_events(visual, [t + 0.120 for t in visual], 1 / 60, 20.0)
    assert result["status"] == "ok" and result["offset_ms"] == pytest.approx(120, abs=10)


# -- flash screening --------------------------------------------------------------------------------


def _meter(frames, fps: float = 60.0):
    meter = FlashMeter()
    count = 0
    for frame in frames:
        meter.add(frame)
        count += 1
    return meter.result([i / fps for i in range(count)])


def _blink(hz: float, rows: slice, cols: slice, seconds: float = 3.0):
    for i in range(int(seconds * 60)):
        frame = np.zeros((180, 320, 3), np.uint8)
        frame[rows, cols] = 255 if int(i / 60 * hz * 2) % 2 else 0
        yield frame


@pytest.mark.parametrize(
    "hz, rows, cols, status",
    [
        (3, slice(None), slice(None), "within_three_per_second"),
        (8, slice(None), slice(None), "exceeds_three_per_second"),
        (8, slice(0, 16), slice(0, 16), "within_three_per_second"),  # too small an area
    ],
)
def test_flash_screening_counts_rate_and_area(hz, rows, cols, status):
    assert _meter(_blink(hz, rows, cols))["status"] == status


def _swap(first, second, seconds: float = 2.0):
    """Two flat colors changing places five times a second (60 fps)."""
    for i in range(int(seconds * 60)):
        yield np.full((180, 320, 3), first if (i // 6) % 2 == 0 else second, np.uint8)


@pytest.mark.parametrize(
    "first, second, flashes",
    [
        ((255, 0, 0), (200, 0, 0), False),  # same hue and purity: not a red flash in the current definition
        ((255, 0, 0), (255, 100, 0), False),  # u'v' distance 0.09
        ((70, 0, 0), (30, 30, 30), True),  # 0.26, with no change of luminance
        ((255, 0, 0), (0, 0, 255), True),
        ((120, 0, 0), (0, 0, 0), True),  # black counts as neutral
        ((6, 0, 0), (0, 0, 0), False),  # noise in the dark has no color
        ((0, 200, 0), (0, 0, 200), False),  # no red on either side
    ],
)
def test_red_flashes_follow_the_chromaticity_rule(first, second, flashes):
    assert (_meter(_swap(first, second))["max_red_flashes_in_1s"] > 3) is flashes


def test_a_gradual_swing_to_red_counts_once_each_way():
    """Ten steps from gray to red and back, four times a second: no single step is large."""
    ramp = [*range(0, 10), *range(10, 0, -1)]
    frames = (np.full((90, 160, 3), (128 + 12 * s, 128 - 12 * s, 128 - 12 * s), np.uint8) for s in ramp * 12)
    assert _meter(frames, fps=80.0)["max_red_flashes_in_1s"] == 4


def test_a_slow_fade_has_no_flashes():
    frames = (np.full((180, 320, 3), int(255 * abs((i / 120) % 2 - 1)), np.uint8) for i in range(360))
    assert _meter(frames)["status"] == "within_three_per_second"


# -- video ------------------------------------------------------------------------------------------


def _video(path: Path, frames) -> Path:
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x180", "-r", "60",
         "-i", "-", "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(path)],
        stdin=subprocess.PIPE,
    )
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait(timeout=60) == 0
    return path


def _counter_over_a_frozen_game(count: int = 90):
    ground = _ground()
    for i in range(count):
        frame = ground.copy()
        frame[4:24, 4:64] = 230 if i % 2 else 20
        yield frame


@needs_ffmpeg
def test_a_left_out_counter_is_not_counted(tmp_path):
    clip = _video(tmp_path / "hud.mp4", _counter_over_a_frozen_game())
    seen = run_cli(["--video", clip, "--motion", "--json"]).payload
    left_out = run_cli(["--video", clip, "--motion", "--exclude-rect", "0,0,22,15", "--json"]).payload
    assert seen["sequence"]["duplicates"]["count"] == 0
    assert left_out["sequence"]["duplicates"]["count"] == 89
    assert any("--exclude-rect" in w for w in left_out["warnings"])


@needs_ffmpeg
def test_scan_takes_the_left_out_area_too(tmp_path):
    clip = _video(tmp_path / "hud.mp4", _counter_over_a_frozen_game(180))
    seen = run_cli(["--video", clip, "--scan", "--json"]).payload
    left_out = run_cli(["--video", clip, "--scan", "--exclude-rect", "0,0,22,15", "--json"])
    assert left_out.returncode == 0, left_out.stdout
    assert any("--exclude-rect" in w for w in left_out.payload["warnings"])
    assert seen != left_out.payload


def test_the_panel_still_refuses_areas_to_leave_out(tmp_path):
    res = run_cli(["--video", "x.mp4", "--panel", "edges", "--exclude-rect", "0,0,10,10", "--out-dir", tmp_path])
    assert res.returncode != 0 and res.payload["error"]["code"] == "unsupported_option"


@needs_ffmpeg
def test_video_summary_carries_numbers(tmp_path):
    clip = _video(tmp_path / "hud.mp4", _counter_over_a_frozen_game())
    res = run_cli(["--video", clip, "--motion", "--summary"], expect_json=False)
    assert res.returncode == 0, res.stdout
    assert "duration_s" in res.stdout and "duplicates" in res.stdout
