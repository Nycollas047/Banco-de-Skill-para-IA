"""Phase 5.3: a video and a log are aligned from marks, and each hitch is checked against the picture."""

from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np
import pytest

from fixtures.test_helpers import run_cli

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)


def _game(seed=3, n=900, low=18.0, high=27.0, hitches=(200, 500), hitch_ms=100.0):
    """Frame times of a game: irregular, with long frames at ``hitches``."""
    frametimes = np.random.default_rng(seed).uniform(low, high, n)
    for i in hitches:
        frametimes[i] = hitch_ms
    ends = np.cumsum(frametimes) / 1000.0 - frametimes[0] / 1000.0
    return {"begin_s": ends - frametimes / 1000.0, "end_s": ends, "frametimes_ms": frametimes}


def _recording(log, offset, rate=1.0, fps=60.0, seconds=18.0, frozen=()):
    """What a recorder would hold: a frame repeats when the game showed nothing new."""
    times = np.arange(0.0, seconds, 1.0 / fps)
    shown = np.searchsorted(log["end_s"], (times - offset) / rate, side="right")
    duplicate = shown[1:] == shown[:-1]
    for start, stop in frozen:
        duplicate[(times[1:] >= start) & (times[1:] < stop)] = True
    return {"times_s": times, "duplicate": duplicate, "cut": np.zeros(len(times) - 1, bool)}


def _correlate(log, video, marks, **more):
    from via.analyzers.correlation import correlate_log_video

    more.setdefault("uncertainty_ms", None)
    more.setdefault("refine", False)
    more.setdefault("generated", False)
    more.setdefault("frame_type_column", False)
    threshold = max(1.95 * float(np.median(log["frametimes_ms"])), float(np.median(log["frametimes_ms"])) + 10)
    return correlate_log_video(marks=marks, video=video, log=log, stutter_threshold_ms=threshold, **more)


def test_two_marks_give_offset_and_rate_within_the_declared_margin():
    log = _game()
    offset, rate = 1.234, 1.0005
    video = _recording(log, offset, rate)
    marks = [(offset + rate * 0.0 + 0.012, 0.0), (offset + rate * 15.0 - 0.010, 15.0)]
    sync, found = _correlate(log, video, marks)
    assert sync["status"] == "synchronized" and sync["method"] == "two_marks"
    assert abs(sync["offset_s"] - offset) * 1000 <= sync["uncertainty_ms"]
    assert sync["rate"] == pytest.approx(rate, abs=0.003)
    assert [e["verdict"] for e in found["events"]] == ["supports", "supports"]
    assert all(e["chance_pct"] < 20 for e in found["events"])
    assert "not cause" in found["statement"]


def test_a_hitch_that_the_recording_does_not_show_is_contradicted():
    log = _game(hitches=(200,))
    video = _recording(_game(hitches=()), 0.5)  # the recorder saw a smooth game
    video = {**video}
    sync, found = _correlate(log, video, [(0.5, 0.0)])
    assert [e["verdict"] for e in found["events"]] == ["contradicts"]
    assert "check the sync marks" not in " ".join(found["warnings"])


@pytest.mark.parametrize(
    "more,frozen,hitch_ms,reason",
    [
        ({"generated": True, "frame_type_column": True}, (), 100.0, "generated"),
        ({}, (), 45.0, "too short"),
        ({}, ((2.0, 9.0),), 100.0, "far longer"),
        ({"uncertainty_ms": 6000}, (), 100.0, "by chance"),
    ],
)
def test_when_the_picture_cannot_decide_the_evidence_is_missing(more, frozen, hitch_ms, reason):
    log = _game(hitches=(200,), hitch_ms=hitch_ms)
    seen = _game(hitches=()) if more.get("generated") else log
    video = _recording(seen, 0.5, frozen=frozen)
    _, found = _correlate(log, video, [(0.5, 0.0)], **more)
    assert [e["verdict"] for e in found["events"]] == ["missing"]
    assert reason in found["events"][0]["reason"]


def test_hitches_outside_the_analyzed_frames_are_counted_not_judged():
    log = _game()
    _, found = _correlate(log, _recording(log, 0.5, seconds=6.0), [(0.5, 0.0)])
    assert len(found["events"]) == 1 and found["counts"]["outside_window"] == 1
    assert "outside the analyzed frames" in " ".join(found["warnings"])


def test_a_held_picture_without_a_long_frame_is_listed():
    log = _game(hitches=())
    _, found = _correlate(log, _recording(log, 0.5, frozen=((8.0, 8.1),)), [(0.5, 0.0)])
    assert found["events"] == []
    assert len(found["holds_without_long_frame"]) == 1
    assert found["holds_without_long_frame"][0]["from_s"] == pytest.approx(8.0, abs=0.1)


@pytest.mark.parametrize(
    "marks,reason",
    [([(1.0, 0.0), (1.5, 0.5)], "too close"), ([(0.0, 0.0), (20.0, 10.0)], "rate")],
)
def test_marks_that_cannot_be_right_are_refused(marks, reason):
    sync, found = _correlate(_game(), _recording(_game(), 0.5), marks)
    assert sync["status"] == "not_synchronized" and reason in sync["reason"]
    assert found is None


def test_repeated_frames_refine_an_offset_without_using_the_hitches():
    log = _game()
    video = _recording(log, 1.234)
    sync, found = _correlate(log, video, [(1.0, 0.0)], uncertainty_ms=500, refine=True)
    assert sync["method"] == "one_mark+repeated_frames", sync["refine"]
    assert abs(sync["offset_s"] - 1.234) * 1000 <= sync["uncertainty_ms"] <= 40
    assert [e["verdict"] for e in found["events"]] == ["supports", "supports"]


@pytest.mark.parametrize("ft_ms", [1000.0 / 120.0, 1000.0 / 60.0, 1000.0 / 30.0])
def test_refining_is_refused_when_the_pacing_carries_no_position(ft_ms):
    log = _game(low=ft_ms, high=ft_ms)
    video = _recording(log, 1.234)
    sync, _ = _correlate(log, video, [(1.2, 0.0)], uncertainty_ms=200, refine=True)
    assert sync["refine"]["status"] == "refused" and sync["method"] == "one_mark"
    assert sync["offset_s"] == pytest.approx(1.2) and sync["uncertainty_ms"] == 200


def _clip(tmp_path, offset_frames=30, hold=(120, 125)):
    """240 frames at 60 FPS: a moving square, held still for frames 120..125."""
    frames = []
    for i in range(240):
        shown = hold[0] - 1 if hold[0] <= i <= hold[1] else i
        frame = np.zeros((90, 160, 3), np.uint8)
        frame[20:50, (shown * 3) % 130:(shown * 3) % 130 + 30] = 255
        frame[60:70, (shown * 7) % 150:(shown * 7) % 150 + 10] = 128
        frames.append(frame)
    path = tmp_path / "clip.mkv"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x90", "-r", "60", "-i", "pipe:0",
         "-c:v", "ffv1", str(path)],
        input=b"".join(f.tobytes() for f in frames), check=True,
    )
    return path


def _clip_log(tmp_path):
    """The log starts 0.5 s after the video: its hitch covers video frames 120..126."""
    frametimes, now, rows = [], 0.0, []
    for i in range(200):
        step = 7 * 1000.0 / 60.0 if i == 90 else 1000.0 / 60.0 + (0.3 if i % 2 else -0.3)
        now += step if i else 0.0
        rows.append(f"{now / 1000.0:.6f},{step:.6f}")
    path = tmp_path / "run.csv"
    path.write_text("TimeInSeconds,MsBetweenPresents\n" + "\n".join(rows) + "\n")
    return path


@needs_ffmpeg
def test_cli_puts_the_alignment_and_the_verdict_in_the_report(tmp_path):
    clip, log = _clip(tmp_path), _clip_log(tmp_path)
    out = tmp_path / "r.json"
    args = ["--video", clip, "--fps-csv", log, "--sync-mark", "0.5:0"]
    run = run_cli([*args, "--report", out, "--summary"])
    assert run.returncode == 0, run.stdout
    report = json.loads(out.read_text())
    assert report["log_sync"]["status"] == "synchronized"
    entry = report["correlations"]["events"][0]
    assert entry["verdict"] == "supports" and entry["level"] == "L3"
    assert entry["video_from_s"] == pytest.approx(2.0, abs=1.5 / 60)
    known = {m["id"] for m in report["measurements"]}
    assert set(entry["evidence"]) <= known and report["unresolved_evidence"] == []
    assert not any("not synchronized" in text for text in report["limitations"])

    shown = run_cli(args).payload
    assert shown["correlations"]["counts"]["supports"] == 1
    assert "_frame_times_s" not in shown

    answer = run_cli([*args, "--answer"])
    assert answer.returncode == 0 and "log_video" in answer.payload, answer.stdout
    stutter = run_cli([*args, "--verify", "stutter"]).stdout
    assert "aligned" in stutter and "not synchronized" not in stutter


@pytest.mark.parametrize(
    "args,code",
    [
        (["--video", "x.mp4", "--sync-mark", "1:0"], "unsupported_option"),
        (["--fps-csv", "f.csv", "--sync-mark", "1:0"], "unsupported_option"),
        (["--video", "x.mp4", "--fps-csv", "f.csv", "--sync-refine"], "unsupported_option"),
        (["--video", "x.mp4", "--fps-csv", "f.csv", "--sync-uncertainty", "20"], "unsupported_option"),
        (["--video", "x.mp4", "--fps-csv", "f.csv", "--sync-mark", "abc"], "bad_sync_mark"),
        (["--video", "x.mp4", "--fps-csv", "f.csv", "--sync-mark", "nan:0"], "bad_sync_mark"),
        (["--video", "x.mp4", "--fps-csv", "f.csv", "--sync-mark", "1:0", "--sync-uncertainty", "0"], "bad_sync_mark"),
        (["--video", "x.mp4", "--fps-csv", "f.csv"] + ["--sync-mark", "1:0"] * 3, "bad_sync_mark"),
    ],
)
def test_wrong_sync_options_are_refused_before_anything_is_read(args, code):
    run = run_cli([*args, "--json"])
    assert run.returncode == 1 and code in run.stdout + run.stderr, run.stdout + run.stderr


def test_one_misread_frame_inside_a_hold_is_not_a_contradiction():
    log = _game(hitches=(200,), hitch_ms=150.0)
    video = _recording(log, 0.5)
    held = np.flatnonzero(video["duplicate"][1:] & video["duplicate"][:-1])
    start = int(held[held > (0.5 + log["begin_s"][200]) * 60 - 1][0])
    video["duplicate"][start + 3] = False
    _, found = _correlate(log, video, [(0.5, 0.0)])
    assert [e["verdict"] for e in found["events"]] == ["missing"]
    assert "shorter hold" in found["events"][0]["reason"]
