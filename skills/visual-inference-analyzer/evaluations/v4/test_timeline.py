"""Audit D5: measurements say when they happened, and a video and a log fit in one report."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from fixtures.test_helpers import run_cli

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)


def _log(tmp_path, head, rows, name="run.csv"):
    path = tmp_path / name
    path.write_text(head + "\n" + "\n".join(rows) + "\n")
    return path


def _spiky(tmp_path, head="TimeInSeconds,MsBetweenPresents", scale=1.0, offset=50.0):
    """60 FPS with one 100 ms hitch ending 2.0 s after the first present."""
    times, frametimes, now = [], [], 0.0
    for i in range(300):
        step = 100.0 if i == 115 else 1000.0 / 60.0
        now += step if i else 0.0
        frametimes.append(step)
        times.append(now)
    rows = [f"{offset + t * scale:.6f},{f:.6f}" for t, f in zip(times, frametimes)]
    return _log(tmp_path, head, rows), times[115] / 1000.0


def _report(tmp_path, *args, name="r.json"):
    out = tmp_path / name
    run = run_cli([*args, "--report", out, "--summary"])
    assert run.returncode == 0, run.stdout
    return json.loads(out.read_text())


def _by_id(report):
    return {m["id"]: m for m in report["measurements"]}


@pytest.mark.parametrize(
    "head,scale,offset",
    [("TimeInSeconds,MsBetweenPresents", 0.001, 50.0), ("CPUStartTime,FrameTime", 1.0, 9000.0),
     ("elapsed,frametime", 1e6, 4e9)],
)
def test_a_hitch_has_a_time_in_any_unit_of_the_time_column(tmp_path, head, scale, offset):
    path, at = _spiky(tmp_path, head, scale, offset)
    fps = run_cli(["--fps-csv", path, "--json"]).payload["fps"]
    assert fps["time_source"] == head.split(",")[0]
    assert fps["stutter_events"] == [{"at_s": pytest.approx(at, abs=0.001), "frametime_ms": 100.0}]
    measured = _by_id(_report(tmp_path, "--fps-csv", path))
    assert measured["fps:stutter_count"]["time"]["clock"] == "log"
    assert measured["fps:stutter_count"]["time"]["at_s"] == [pytest.approx(at, abs=0.001)]
    assert measured["fps:max_frametime_ms"]["time"]["at_s"] == [pytest.approx(at, abs=0.001)]
    window = measured["fps:avg_fps"]["time"]
    assert window["start_s"] == 0.0 and window["end_s"] == pytest.approx(299 / 60 + 100 / 1000 - 1 / 60, abs=0.01)


def test_without_a_time_column_the_frame_times_are_added_up(tmp_path):
    path = _log(tmp_path, "FrameTime", ["20"] * 100 + ["200"] + ["20"] * 100)
    fps = run_cli(["--fps-csv", path, "--json"]).payload["fps"]
    assert fps["time_source"] == "sum of frame times"
    assert fps["stutter_events"][0]["at_s"] == pytest.approx(99 * 0.02 + 0.2, abs=0.001)


def test_reports_are_version_3_1_and_3_0_reports_still_verify(tmp_path):
    path, _ = _spiky(tmp_path, scale=0.001)
    report = _report(tmp_path, "--fps-csv", path)
    assert report["schema_version"] == "3.1"
    report["schema_version"] = "3.0"
    for entry in report["measurements"]:
        entry.pop("time", None)
    old = tmp_path / "old.json"
    old.write_text(json.dumps(report))
    run = run_cli(["--from-report", old, "--verify", "stutter"])
    assert run.returncode == 0 and run.payload["claims"][0]["status"] == "evidence_available", run.stdout


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    """2 s at 30 FPS: moving pattern with six repeated frames from 1.0 s on, with two beeps."""
    path = tmp_path_factory.mktemp("clip") / "game.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2", "-f", "lavfi", "-i",
         "sine=frequency=440:duration=2,volume='if(between(t,0.5,0.6)+between(t,1.5,1.6),1,0)':eval=frame",
         "-filter_complex", "[0:v]loop=loop=6:size=1:start=30,setpts=N/30/TB[v]", "-map", "[v]", "-map", "1:a",
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
        check=True,
    )
    return path


@needs_ffmpeg
def test_video_moments_are_dated_in_the_video_clock(tmp_path, clip):
    report = _report(tmp_path, "--video", clip)
    repeated = _by_id(report)["seq:duplicates.count"]
    assert repeated["value"] == 6
    assert repeated["time"]["clock"] == "video"
    assert repeated["time"]["at_s"] == pytest.approx([(30 + i) / 30 for i in range(6)], abs=0.002)
    assert "time" not in _by_id(report)["media:width"]


@needs_ffmpeg
def test_the_video_window_moves_the_moments_with_it(tmp_path, clip):
    report = _report(tmp_path, "--video", clip, "--video-start", "0.8", "--av-sync")
    repeated = _by_id(report)["seq:duplicates.count"]["time"]
    assert repeated["start_s"] == pytest.approx(0.8, abs=0.002)
    assert repeated["at_s"][0] == pytest.approx(30 / 30, abs=0.002)
    onsets = _by_id(report)["audio:onsets.count"]["time"]
    assert onsets["clock"] == "audio" and onsets["at_s"][-1] == pytest.approx(1.5, abs=0.05)


@needs_ffmpeg
def test_a_video_and_a_log_share_one_report_without_being_synchronized(tmp_path, clip):
    path, at = _spiky(tmp_path, scale=0.001)
    report = _report(tmp_path, "--video", clip, "--fps-csv", path)
    assert {i["id"] for i in report["input"]} == {"video", "fps"}
    assert all(i.get("sha256") for i in report["input"])
    measured = _by_id(report)
    assert measured["fps:stutter_count"]["time"]["clock"] == "log"
    assert measured["seq:duplicates.count"]["time"]["clock"] == "video"
    assert any("not synchronized" in line for line in report["limitations"])
    claim = run_cli(["--video", clip, "--fps-csv", path, "--verify", "stutter"]).payload["claims"][0]
    assert claim["status"] == "evidence_available"
    assert any("not synchronized" in c for c in claim["caveats"])
    shown = run_cli(["--video", clip, "--fps-csv", path]).payload
    assert shown["fps"]["stutter_count"] == 1 and "not synchronized" in " ".join(shown["warnings"])
    answer = run_cli(["--video", clip, "--fps-csv", path, "--answer"])
    assert answer.returncode == 0 and '"at_s"' in answer.stdout


@needs_ffmpeg
def test_the_log_graph_is_written_beside_the_video_maps(tmp_path, clip):
    path, _ = _spiky(tmp_path, scale=0.001)
    out = tmp_path / "maps"
    run = run_cli(["--video", clip, "--fps-csv", path, "--maps", "frame_pacing", "--out-dir", out])
    assert run.returncode == 0, run.stdout
    assert [p.name for p in out.glob("*.png")] == ["run_frame_pacing.png"]


def test_a_log_still_does_not_mix_with_probe_only_frames_or_audio(tmp_path):
    path, _ = _spiky(tmp_path, scale=0.001)
    for extra in (["--video", "x.mp4", "--probe-only"], ["--audio", "x.wav"], ["--frames", str(tmp_path), "--motion"]):
        run = run_cli(["--fps-csv", path, *extra])
        assert run.returncode == 1, extra
