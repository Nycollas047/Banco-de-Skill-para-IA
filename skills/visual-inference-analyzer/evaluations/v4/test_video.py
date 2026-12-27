"""Stage 4: sequences from folders and video files (synthetic material only)."""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers import optical_flow
from via.analyzers.media_probe import interval_stats
from via.analyzers.motion import SequenceAnalyzer

WIDTH, HEIGHT = 320, 192
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


@lru_cache(maxsize=1)
def _scene() -> np.ndarray:
    return np.asarray(make_rich_scene(WIDTH + 160, HEIGHT + 120, 3).convert("RGB"))


def _crop(dx: int = 0, dy: int = 0) -> np.ndarray:
    return _scene()[60 + dy : 60 + dy + HEIGHT, 40 + dx : 40 + dx + WIDTH].copy()


def _analyze(frames: list[np.ndarray], stamps: list[float] | None = None) -> dict:
    analyzer = SequenceAnalyzer()
    for index, frame in enumerate(frames):
        analyzer.add(f"f{index:03d}", frame)
    return analyzer.result(stamps)


def _folder(root: Path, frames: list[np.ndarray]) -> Path:
    root.mkdir()
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(root / f"f{index:03d}.png")
    return root


def _video(tmp_path: Path, frames: list[np.ndarray], name: str = "clip.mp4", fps: int = 30) -> Path:
    folder = _folder(tmp_path / "src", frames)
    path = tmp_path / name
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", str(folder / "f%03d.png"),
         "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


# -- optical flow -----------------------------------------------------------------------------------


def test_flow_recovers_a_known_translation():
    a, b = _crop().mean(axis=2).astype(np.float32) / 255, _crop(-5, 3).mean(axis=2).astype(np.float32) / 255
    points, _ = optical_flow.grid_points(WIDTH, HEIGHT)
    flow, ok = optical_flow.track(optical_flow.pyramid(a), optical_flow.pyramid(b), points)
    assert ok.sum() >= 20
    assert np.median(flow[ok], axis=0) == pytest.approx([5, -3], abs=0.15)


def test_flow_ignores_a_uniform_brightness_change():
    a = _crop().mean(axis=2).astype(np.float32) / 255
    points, _ = optical_flow.grid_points(WIDTH, HEIGHT)
    flow, ok = optical_flow.track(optical_flow.pyramid(a), optical_flow.pyramid(a + 0.08), points)
    assert ok.sum() >= 20
    assert np.percentile(np.linalg.norm(flow[ok], axis=1), 95) < 0.3


# -- sequence measurements --------------------------------------------------------------------------


def test_camera_pan_is_motion_and_not_instability():
    result = _analyze([_crop(3 * i, i) for i in range(8)])
    assert result["motion"]["flow_median_px"] == pytest.approx(np.hypot(3, 1), abs=0.2)
    assert result["transitions"][0]["camera_shift_px"] == pytest.approx([-3, -1], abs=0.15)
    assert result["instability"]["max_outlier_pct"] < 0.05
    assert result["duplicates"]["count"] == 0
    assert result["luminance"]["periodic_cell"] is None
    assert result["luminance"]["periodic_cell_assessed"] is False


def test_a_one_frame_flash_during_a_pan_is_located():
    frames = [_crop(2 * i) for i in range(8)]
    frames[4][60:100, 120:160] = (255, 255, 255)
    result = _analyze(frames)
    assert result["instability"]["peak_frame"] == "f004"
    by_frame = {row["frame"]: row["outlier_pct"] for row in result["frames"]}
    assert by_frame["f004"] > 1.0
    assert max(value for name, value in by_frame.items() if name != "f004") < 0.2


def test_alternating_block_is_flicker_with_a_two_frame_period():
    frames = [_crop() for _ in range(20)]
    for index in range(1, 20, 2):
        frames[index][60:100, 120:160] = (255, 255, 255)
    result = _analyze(frames)
    assert result["instability"]["static_flicker_mean_pct"] > 1.0
    assert result["luminance"]["periodic_cell"]["period_frames"] == 2.0
    assert result["luminance"]["periodic_cell"]["hz"] is None


def test_exposure_pulsing_reports_period_in_hz_with_uniform_timestamps():
    frames = [np.clip(_crop().astype(int) + (12 if (i // 4) % 2 else -12), 0, 255).astype(np.uint8) for i in range(32)]
    result = _analyze(frames, [i * 20.0 for i in range(32)])
    assert result["luminance"]["periodic"]["period_frames"] == 8.0
    assert result["luminance"]["periodic"]["hz"] == pytest.approx(6.25)
    assert result["luminance"]["step_count"] == 7
    assert result["motion"]["independent_motion_pct"] == 0.0


def test_repeated_frames_and_irregular_timestamps():
    frames = [_crop(3 * (i // 2)) for i in range(10)]
    stamps = [0, 10, 20, 30, 40, 50, 60, 70, 80, 130]
    result = _analyze(frames, stamps)
    assert result["duplicates"]["count"] == 5
    assert result["duplicates"]["unique_content_fps"] == pytest.approx(4 / 0.13, abs=0.01)
    assert result["timing"]["long_gaps"] == 1 and result["timing"]["variable"] is True
    assert result["transitions"][-1]["interval_ms"] == 50.0


def test_a_small_moving_object_is_not_a_repeated_frame():
    frames = [_crop() for _ in range(4)]
    for index, frame in enumerate(frames):
        frame[100:108, 40 + 20 * index : 48 + 20 * index] = (255, 255, 255)
    assert _analyze(frames)["duplicates"]["count"] == 0


def test_two_frames_are_insufficient_and_ghosting_is_never_claimed():
    result = _analyze([_crop(), _crop(4)])
    assert result["status"] == "insufficient_data"
    assert "motion" not in result
    assert any("ghosting" in text for text in result["not_assessed"])


def test_interval_stats_needs_two_stamps():
    assert interval_stats([5.0]) is None


# -- command line: folders --------------------------------------------------------------------------


def test_frames_with_motion_writes_the_four_maps(tmp_path):
    frames = [_crop(2 * i) for i in range(6)]
    frames[3][60:100, 120:160] = (255, 255, 255)
    folder = _folder(tmp_path / "seq", frames)
    out = tmp_path / "out"
    run = run_cli(["--frames", str(folder), "--motion", "--out-dir", str(out)], expect_json=True)
    assert run.returncode == 0, run.stdout
    assert run.payload["mode"] == "sequence"
    assert set(run.payload["artifacts"]) == {"timeline", "temporal_outliers", "flow", "evidence_frames"}
    assert all(Path(path).is_file() for path in run.payload["artifacts"].values())
    # A second run keeps the first files.
    again = run_cli(["--frames", str(folder), "--motion", "--out-dir", str(out)], expect_json=True)
    assert set(again.payload["artifacts"].values()).isdisjoint(run.payload["artifacts"].values())


def test_plain_frames_output_is_the_old_temporal_one(tmp_path):
    folder = _folder(tmp_path / "seq", [_crop() for _ in range(3)])
    run = run_cli(["--frames", str(folder)], expect_json=True)
    assert run.payload["mode"] == "temporal" and run.payload["temporal"]["experimental"] is True


def test_long_tables_are_shortened_on_stdout_and_complete_in_the_file(tmp_path):
    folder = _folder(tmp_path / "seq", [_crop(i % 2) for i in range(65)])
    target = tmp_path / "full.json"
    run = run_cli(["--frames", str(folder), "--motion", "--json-out", str(target)], expect_json=True)
    assert "transitions" not in run.payload["sequence"]
    assert len(run.payload["sequence"]["top_outlier_frames"]) == 10
    assert '"transitions"' in target.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "extra, code",
    [
        (["--motion"], "motion_needs_sequence"),
        (["--video-start", "1"], "video_required"),
        (["--video", "x.mp4", "--radiograph", "r.png"], "video_exclusive"),
        (["--video", "x.mp4", "--probe-only", "--summary"], "video_exclusive"),
        (["--video", "x.mp4", "--exclude-rect", "0,0,10,10"], "unsupported_option"),
        (["--video", "x.mp4", "--video-max-frames", "2"], "bad_video_option"),
        (["--video", "x.mp4", "--video-width", "32"], "bad_video_option"),
    ],
)
def test_option_mixes_that_would_be_ignored_are_refused(extra, code):
    run = run_cli([*extra, "--json"], expect_json=True)
    assert run.returncode != 0
    assert run.payload["error"]["code"] == code


def test_plan_for_video_and_for_frames_with_motion():
    video = run_cli(["--plan", "--video", "x.mp4"], expect_json=True).payload["plan"]
    assert set(video["selected"]) <= {"media_probe", "motion"}
    assert video["skipped"]["spatial"] == "--video takes only a frametime log beside it"
    folder = run_cli(["--plan", "--frames", "x", "--motion"], expect_json=True).payload["plan"]
    assert set(folder["selected"]) == {"motion"}
    plain = run_cli(["--plan", "--frames", "x"], expect_json=True).payload["plan"]
    assert set(plain["selected"]) == {"temporal"}


# -- command line: video files ----------------------------------------------------------------------


@needs_ffmpeg
def test_video_probe_window_and_timestamps(tmp_path):
    path = _video(tmp_path, [_crop(3 * (i // 2)) for i in range(20)])
    run = run_cli(["--video", str(path)], expect_json=True)
    assert run.returncode == 0, run.stdout
    media, sequence = run.payload["media"], run.payload["sequence"]
    assert (media["width"], media["height"], media["codec"]) == (WIDTH, HEIGHT, "h264")
    assert media["average_fps"] == 30.0 and media["origin"].startswith("unknown")
    assert sequence["frame_count"] == 20 and sequence["duplicates"]["count"] == 10
    assert sequence["timing"]["median_ms"] == pytest.approx(33.333, abs=0.01)

    window = run_cli(["--video", str(path), "--video-start", "0.3", "--video-max-frames", "5"], expect_json=True)
    assert window.payload["window"] == {"start_ms": 300.0, "end_ms": pytest.approx(433.333, abs=0.01)}
    assert window.payload["sequence"]["frame_count"] == 5

    past = run_cli(["--video", str(path), "--video-start", "60"], expect_json=True)
    assert past.payload["sequence"]["status"] == "insufficient_data"
    assert any("No frame" in text for text in past.payload["warnings"])

    probe = run_cli(["--video", str(path), "--probe-only"], expect_json=True)
    assert "media" in probe.payload and "sequence" not in probe.payload


@needs_ffmpeg
def test_rotated_video_is_read_upright(tmp_path):
    path = _video(tmp_path, [_crop(i) for i in range(4)])
    rotated = tmp_path / "rot.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-display_rotation", "90", "-i", str(path), "-c", "copy", str(rotated)],
        check=True,
    )
    run = run_cli(["--video", str(rotated)], expect_json=True)
    assert (run.payload["media"]["width"], run.payload["media"]["height"]) == (HEIGHT, WIDTH)
    assert run.payload["sequence"]["analysis_resolution"] == [HEIGHT, WIDTH]
    assert run.payload["sequence"]["frame_count"] == 4


@needs_ffmpeg
def test_bad_video_inputs_fail_with_codes(tmp_path):
    garbage = tmp_path / "bad.mp4"
    garbage.write_text("not a video", encoding="utf-8")
    good = _video(tmp_path, [_crop(i) for i in range(4)])
    playlist = tmp_path / "list.m3u8"
    playlist.write_text(f"#EXTM3U\n#EXTINF:1,\n{good}\n#EXT-X-ENDLIST\n", encoding="utf-8")
    for path, code in (
        (tmp_path / "missing.mp4", "video_not_found"),
        (garbage, "video_probe_error"),
        (playlist, "video_probe_error"),
    ):
        run = run_cli(["--video", str(path)], expect_json=True)
        assert run.returncode != 0 and run.payload["error"]["code"] == code, (path.name, run.stdout)
