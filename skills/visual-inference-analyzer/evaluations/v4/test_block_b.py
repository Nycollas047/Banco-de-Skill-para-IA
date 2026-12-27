"""Audit block B: which file was measured, cut off videos, and no claims or labels that are not true."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from fixtures.test_helpers import PROJECT_ROOT, run_cli

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def _clip(path: Path, source="testsrc2", seconds=3, *extra):
    _ffmpeg("-f", "lavfi", "-i", f"{source}=size=192x108:rate=30:duration={seconds}", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", *extra, path)
    return path


def _report(tmp_path, name, *args):
    out = tmp_path / name
    run = run_cli([*args, "--report", out, "--summary"])
    assert run.returncode == 0, run.stdout
    import json

    return json.loads(out.read_text()), run.payload


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- D4 --------------------------------------------------------------------------------------------


@needs_ffmpeg
def test_two_videos_with_one_name_get_different_ids(tmp_path):
    reports = []
    for folder, title in (("a", "one"), ("b", "two")):
        (tmp_path / folder).mkdir()
        # same pictures, other bytes: only the hash can tell them apart
        clip = _clip(tmp_path / folder / "clip.mp4", "testsrc2", 1, "-metadata", f"title={title}")
        report, _ = _report(tmp_path, f"{folder}.json", "--video", clip)
        assert report["input"][0]["sha256"] == _sha(clip)
        reports.append(report)
    assert reports[0]["analysis_id"] != reports[1]["analysis_id"]


@needs_ffmpeg
def test_separate_audio_and_frame_folders_are_hashed(tmp_path):
    tone = tmp_path / "tone.wav"
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=1", tone)
    report, _ = _report(tmp_path, "audio.json", "--audio", tone)
    assert report["input"][0]["sha256"] == _sha(tone)

    frames = tmp_path / "frames"
    frames.mkdir()
    _ffmpeg("-f", "lavfi", "-i", "testsrc2=size=192x108:rate=10:duration=1", frames / "f%03d.png")
    first, _ = _report(tmp_path, "f1.json", "--frames", frames, "--motion")
    assert len(first["input"][0]["sha256"]) == 64
    (frames / "f005.png").write_bytes((frames / "f004.png").read_bytes())
    second, _ = _report(tmp_path, "f2.json", "--frames", frames, "--motion")
    assert first["input"][0]["sha256"] != second["input"][0]["sha256"]


def test_a_frametime_log_is_listed_with_its_hash(tmp_path):
    log = tmp_path / "run.csv"
    log.write_text("FrameTime\n" + "16.6\n17.0\n" * 100)
    report, summary = _report(tmp_path, "fps.json", "--fps-csv", log)
    assert report["input"] == [{"id": "fps", "kind": "frametime_log", "name": "run.csv", "sha256": _sha(log)}]
    assert report["data_status"] == "ok" and summary["inputs"][0]["name"] == "run.csv"


# -- D9 --------------------------------------------------------------------------------------------


@needs_ffmpeg
@pytest.mark.parametrize("suffix,extra", [("mp4", ("-movflags", "+faststart")), ("mkv", ())])
def test_a_cut_off_video_is_reported_as_incomplete(tmp_path, suffix, extra):
    full = _clip(tmp_path / f"full.{suffix}", "testsrc2", 4, *extra)
    cut = tmp_path / f"cut.{suffix}"
    cut.write_bytes(full.read_bytes()[: full.stat().st_size // 2])
    run = run_cli(["--video", cut])
    assert run.returncode == 0, run.stdout
    assert "incomplete or damaged" in run.payload["warnings"][0]
    assert run.payload["coverage"]["file_incomplete"] is True
    assert not any("Move the window" in w for w in run.payload["warnings"])

    report, _ = _report(tmp_path, "cut.json", "--video", cut)
    assert any("incomplete or damaged" in line for line in report["limitations"])
    answer = run_cli(["--video", cut, "--answer"])
    assert "cut off or damaged" in answer.stdout

    probe = run_cli(["--video", cut, "--probe-only"])
    assert "incomplete or damaged" in probe.payload["warnings"][0]

    whole = run_cli(["--video", full])
    assert "file_incomplete" not in whole.payload["coverage"]
    assert not any("incomplete" in w for w in whole.payload["warnings"])


# -- D7 and D11 ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    ["SKILL.md", "COMO_USAR.txt", "agents/openai.yaml", "references/visual-inference-theory.md",
     "scripts/via/diagnostics.py"],
)
def test_nothing_the_reader_sees_calls_a_rule_calibrated(name):
    text = (PROJECT_ROOT / name).read_text(encoding="utf-8")
    found = [
        line for line in text.splitlines()
        if re.search(r"(?<!un)(?<!not )\bcalibrated\b|\bcalibrates\b|\bto calibrate\b|calibrad[oa]\b", line, re.I)
        and not re.search(r"not (statistically )?calibrated|nao calibrad|não calibrad", line, re.I)
    ]
    assert not found, found


def test_current_titles_carry_no_old_version():
    help_text = run_cli(["--help"], expect_json=False).stdout
    assert not re.search(r"\bv4\b", help_text, re.I)
    for name in ("SKILL.md", "COMO_USAR.txt"):
        titles = [ln for ln in (PROJECT_ROOT / name).read_text(encoding="utf-8").splitlines() if "(V4)" in ln or "da V4" in ln]
        assert not titles, titles
