"""Bugs found by using VIA as a Steam Machine developer who also records videos (2026-12-27)."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import run_cli

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)
# Header and system lines as written by MangoHud (src/logging.cpp, commit 432c828)
_MANGO = (
    "os,cpu,gpu,ram,kernel,driver,cpuscheduler\nSteamOS,AMD,Radeon,15821356,6.16,Mesa,performance\n"
    "fps,frametime,cpu_load,cpu_power,gpu_load,cpu_temp,gpu_temp,gpu_core_clock,gpu_mem_clock,"
    "gpu_vram_used,gpu_power,ram_used,swap_used,process_rss,cpu_mhz,elapsed\n"
)


def _mango_row(frametime, end_s):
    return f"{1000 / frametime:.3f},{frametime:.4f},40,20,95,60,65,2300,2250,6,100,9,0,5,4100,{int(end_s * 1e9)}\n"


def _mango(tmp_path, every_ms=0, hitches=(300,), n=1500):
    frametimes = np.random.default_rng(4).uniform(17, 23, n)
    for i in hitches:
        frametimes[i] = 150.0
    ends = np.cumsum(frametimes) / 1000.0
    picked = np.arange(n)
    if every_ms:
        picked = np.unique(np.searchsorted(ends, np.arange(every_ms / 1000.0, ends[-1], every_ms / 1000.0)))
        picked = picked[picked < n]
    path = tmp_path / f"game_{every_ms}.csv"
    path.write_text(_MANGO + "".join(_mango_row(frametimes[i], ends[i]) for i in picked))
    return path, frametimes, ends


def test_a_mangohud_log_with_an_interval_is_not_read_as_every_frame(tmp_path):
    path, *_ = _mango(tmp_path, every_ms=100)
    fps = run_cli(["--fps-csv", path, "--json"]).payload["fps"]
    assert fps["status"] == "unmeasurable" and "log_interval=0" in fps["error"]
    whole, *_ = _mango(tmp_path)
    fps = run_cli(["--fps-csv", whole, "--json"]).payload["fps"]
    assert fps["status"] == "ok" and fps["time_source"] == "elapsed" and fps["stutter_count"] == 1


def test_the_mangohud_summary_file_is_not_a_log(tmp_path):
    path = tmp_path / "game_summary.csv"
    path.write_text("0.1% Min FPS,1% Min FPS,97% Percentile FPS,Average FPS,GPU Load,CPU Load,Average Frame Time\n"
                    "8.3,41.9,65.1,51.0,97.0,41.0,19.6\n")
    fps = run_cli(["--fps-csv", path, "--json"]).payload["fps"]
    assert fps["status"] == "unmeasurable" and "summary" in fps["error"]


def test_a_log_cut_in_its_last_line_keeps_its_time_column(tmp_path):
    path, *_ = _mango(tmp_path)
    for cut in (4, 40):  # inside the elapsed number, and in the middle of the row
        short = tmp_path / f"cut{cut}.csv"
        short.write_text(path.read_text()[:-cut])
        fps = run_cli(["--fps-csv", short, "--json"]).payload["fps"]
        assert (fps["sample_count"], fps["time_source"], fps["dropped_invalid_rows"]) == (1499, "elapsed", 1)


_W, _H = 192, 96


def _numbered(tmp_path, name, *codec, frames=300):
    """A 60 FPS video whose frames carry their own number as nine bars."""
    pictures = np.full((frames, _H, _W), 40, np.uint8)
    for i in range(frames):
        for bit in range(9):
            pictures[i, 16:80, 8 + bit * 20 : 24 + bit * 20] = 220 if i >> bit & 1 else 40
    path = tmp_path / name
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{_W}x{_H}", "-r", "60",
                    "-i", "pipe:0", *codec, str(path)], input=pictures.tobytes(), check=True)
    return path


def _number(rgb):
    return sum(1 << bit for bit in range(9) if rgb[30:66, 12 + bit * 20 : 20 + bit * 20].mean() > 130)


_H264 = ("-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-g", "60", "-pix_fmt", "yuv420p")


@needs_ffmpeg
@pytest.mark.parametrize("name", ["a.ts", "a.mkv", "a.mp4"])
@pytest.mark.parametrize("start", [0.0, 2.013, 3.5])
def test_the_time_of_a_frame_is_its_own_after_a_seek(tmp_path, name, start):
    from via.analyzers.media_probe import frame_timestamps_ms, probe_video
    from via.pipeline.video import video_frames

    path = _numbered(tmp_path, name, *_H264)
    info = probe_video(path)
    origin = (info["container_start_time_s"] or 0.0) * 1000.0
    stamps = [t for t in frame_timestamps_ms(path) if t >= origin + start * 1000.0 - 0.5]
    for rgb, stamp in zip(video_frames(path, info, (_W, _H), start, 20), stamps):
        assert _number(rgb) / 60.0 == pytest.approx((stamp - origin) / 1000.0, abs=0.002)


@needs_ffmpeg
def test_a_file_without_a_time_on_every_frame_is_not_dated(tmp_path):
    path = _numbered(tmp_path, "a.mpg", "-c:v", "mpeg2video", "-q:v", "2")
    payload = run_cli(["--video", path, "--video-max-frames", "12"]).payload
    assert "timeline" not in payload and "window" not in payload
    assert any("no time stamp" in w for w in payload["warnings"])


@needs_ffmpeg
def test_frames_hidden_by_a_cut_mp4_are_not_counted_as_missing(tmp_path):
    whole = _numbered(tmp_path, "whole.mp4", *_H264)
    path = tmp_path / "cut.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-ss", "1.7", "-i", str(whole), "-c", "copy", str(path)], check=True)
    payload = run_cli(["--video", path, "--video-max-frames", "300"]).payload
    assert payload["coverage"]["total_frames"] == payload["coverage"]["analyzed_frames"]
    assert not any("Move the window" in w for w in payload["warnings"])


@needs_ffmpeg
def test_hitches_past_the_analyzed_window_are_checked_too(tmp_path):
    """The full analysis stops at 60 frames; repeated frames are still searched along the whole log."""
    log, _, ends = _mango(tmp_path, hitches=(60, 200), n=230)
    rng = np.random.default_rng(1)
    textures = rng.integers(0, 255, (len(ends) + 1, _H, _W), np.uint8)
    shown = np.searchsorted(ends, np.arange(0, ends[-1], 1 / 60), side="right")
    path = tmp_path / "game.mkv"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{_W}x{_H}", "-r", "60",
                    "-i", "pipe:0", "-c:v", "ffv1", str(path)], input=textures[shown].tobytes(), check=True)
    out = tmp_path / "r.json"
    # The first row of a MangoHud log is the END of its first frame.
    run = run_cli(["--video", path, "--fps-csv", log, "--sync-mark", f"{ends[0]:.4f}:0", "--video-max-frames", "60",
                   "--report", out, "--summary"])
    assert run.returncode == 0, run.stdout
    report = json.loads(out.read_text())
    assert report["correlations"]["counts"] == {"supports": 2, "contradicts": 0, "missing": 0, "outside_window": 0}
    scan = next(m for m in report["measurements"] if m["id"] == "seq:repeat_scan.count")
    assert scan["time"]["end_s"] > 4.0 and report["unresolved_evidence"] == []
    assert all("seq:repeat_scan.count" in e["evidence"] for e in report["correlations"]["events"])


def _picture(tmp_path, name, size=(320, 180), seed=0):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(0, 255, (18, 32, 3), np.uint8))
    path = tmp_path / name
    small.resize(size, Image.Resampling.BICUBIC).save(path)
    return path


def test_a_lut_that_was_not_written_says_the_real_reason(tmp_path):
    a, b = _picture(tmp_path, "a.png"), _picture(tmp_path, "b.png")
    run = run_cli([a, b, "--export-lut", tmp_path / "x.cube", "--json"])
    assert "practically the same" in run.stderr and "pixel by pixel" not in run.stderr


def test_a_pair_with_other_proportions_is_refused_for_that_reason(tmp_path):
    a, b = _picture(tmp_path, "a.png"), _picture(tmp_path, "b.png", (180, 320))
    text = run_cli([a, b, "--verify", "pixel_difference"]).stdout
    assert "Run the fidelity analyzer" not in text and "proportions" in text


def test_the_color_guide_explains_a_gray_picture_in_portuguese(tmp_path):
    path = tmp_path / "gray.png"
    Image.new("RGB", (320, 180), (90, 90, 90)).save(path)
    text = run_cli([path, "--palette"]).stdout
    assert "quase cinza" in text and "almost gray" not in text
    assert "almost gray" in run_cli([path, "--palette", "--lang", "en"]).stdout


def test_a_log_without_frame_type_warns_about_any_generator():
    from test_correlation import _correlate, _game, _recording

    log = _game()
    _, found = _correlate(log, _recording(log, 0.5), [(0.5, 0.0)])
    assert "FSR" in " ".join(found["warnings"])
