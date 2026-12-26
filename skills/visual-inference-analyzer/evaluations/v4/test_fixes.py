"""Regressions found by the two bug hunts after stage 6 (synthetic material only)."""

from __future__ import annotations

import json
import shutil
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers import media_probe
from via.analyzers.audio import _envelope_lag
from via.analyzers.av_sync import _match
from via.evidence_media import build_media_report

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")


def _claims(*argv: str) -> tuple[list[str], dict[str, dict]]:
    run = run_cli([*argv, "--json"])
    assert run.returncode == 0, run.stdout
    return run.payload["available_evidence"], {c["claim"]: c for c in run.payload["claims"]}


def _log(tmp_path: Path, intervals: list[float], column: str = "FrameTime") -> str:
    path = tmp_path / "log.csv"
    path.write_text(column + "\n" + "".join(f"{v:.3f}\n" for v in intervals))
    return str(path)


def _jitter(count: int = 200) -> list[float]:
    return list(16.7 + np.random.default_rng(1).normal(0, 1.2, count))


# -- frametime logs ---------------------------------------------------------------------------------


@pytest.mark.parametrize("content", ["foo,bar\n1,2\n", "FrameTime\n", "FrameTime\nx\n", ""])
def test_a_log_that_could_not_be_read_is_not_evidence(tmp_path, content):
    path = tmp_path / "bad.csv"
    path.write_text(content)
    available, claims = _claims("--fps-csv", str(path), "--verify", "stutter,frame_rate")
    assert "frametime_log" not in available
    assert {c["status"] for c in claims.values()} == {"blocked"}
    assert "cannot be stated" in claims["frame_rate"]["allowed_conclusion"]


@pytest.mark.parametrize("intervals, extra", [([33.333] * 120, ()), (None, ("--fps-source", "youtube"))])
def test_the_cadence_of_a_recording_does_not_answer_for_the_program(tmp_path, intervals, extra):
    _, claims = _claims("--fps-csv", _log(tmp_path, intervals or _jitter()), *extra, "--verify", "stutter,frame_rate")
    for claim in claims.values():
        assert claim["status"] == "blocked" and "recording" in claim["reason"]


def test_a_log_with_very_few_samples_is_blocked(tmp_path):
    _, claims = _claims("--fps-csv", _log(tmp_path, [16.0, 40.0, 17.0]), "--verify", "stutter")
    assert claims["stutter"]["status"] == "blocked"


def test_an_ordinary_log_is_still_evidence(tmp_path):
    available, claims = _claims("--fps-csv", _log(tmp_path, _jitter()), "--verify", "stutter,frame_rate")
    assert "frametime_log" in available
    assert {c["status"] for c in claims.values()} == {"evidence_available"}


def test_a_log_of_fps_values_carries_its_caveat(tmp_path):
    values = [1000.0 / v for v in _jitter()]
    _, claims = _claims("--fps-csv", _log(tmp_path, values, "fps"), "--verify", "stutter")
    assert any("averaged" in c for c in claims["stutter"]["caveats"])


# -- images and CLI ---------------------------------------------------------------------------------


def test_detail_loss_after_registration_says_resampling_is_not_separable(tmp_path):
    scene = make_rich_scene(640, 360, 3).convert("RGB")
    scene.save(tmp_path / "a.png")
    grown = scene.resize((660, 371), Image.Resampling.BICUBIC).crop((10, 5, 650, 365))
    grown.filter(ImageFilter.GaussianBlur(0.8)).save(tmp_path / "b.png")
    _, claims = _claims(
        str(tmp_path / "a.png"), str(tmp_path / "b.png"), "--analyzers", "all,edge,frequency",
        "--register", "similarity", "--verify", "detail_loss",
    )
    assert "resampling" in claims["detail_loss"]["allowed_conclusion"]


@pytest.mark.parametrize("option", [("--report", "r.json"), ("--summary",), ("--json-out", "o.json")])
def test_verify_without_input_does_not_drop_requested_output(tmp_path, option):
    argv = [str(tmp_path / v) if v.endswith(".json") else v for v in option]
    run = run_cli(["--verify", "blur", *argv, "--json"])
    assert run.returncode != 0 and run.payload["error"]["code"] == "missing_input"


# -- audio and video --------------------------------------------------------------------------------


def test_undeclared_start_times_stay_unknown(monkeypatch, tmp_path):
    streams = [
        {"codec_type": "video", "codec_name": "h264", "width": 64, "height": 64},
        {"codec_type": "audio", "codec_name": "aac"},
    ]
    monkeypatch.setattr(media_probe, "_ffprobe", lambda *a: json.dumps({"streams": streams, "format": {}}))
    monkeypatch.setattr(media_probe, "input_url", lambda path: str(path))
    info = media_probe.probe_video(tmp_path / "v.mp4")
    assert info["start_time_s"] is None and info["container_start_time_s"] is None
    assert info["audio"]["start_time_s"] is None


def test_an_unknown_start_offset_is_not_reported_as_zero():
    payload = {
        "mode": "sequence", "media": {"codec": "h264"}, "source": {"video": "v.mp4"},
        "av_sync": {"status": "inconclusive", "streams": {"audio_start_minus_video_start_ms": None}},
    }
    ids = [m["id"] for m in build_media_report(payload)["measurements"]]
    assert "av:streams.audio_start_minus_video_start_ms" not in ids


def test_packets_without_duration_do_not_count_as_zero_gaps(monkeypatch, tmp_path):
    monkeypatch.setattr(media_probe, "_ffprobe", lambda *a: "0.0,N/A\n0.02,N/A\n")
    monkeypatch.setattr(media_probe, "input_url", lambda path: str(path))
    result = media_probe.audio_gaps_ms(tmp_path / "a.mp4")
    assert result["gaps_over_5ms"] is None and result["packets_without_timing"] == 2


def test_an_unidentified_codec_is_not_assumed_lossless():
    audio = {"status": "ok", "clipping": {"runs": 0}, "levels": {"channels": []}}
    payload = {"mode": "audio", "media": {"file": "x", "lossy_codec": None}, "audio": audio}
    report = build_media_report(payload)
    assert report["input"][0]["lossy_compression"] is True
    assert report["measurements"][0]["reliability"]["level"] == "reduced"


def _float_wav(path: Path, samples: np.ndarray) -> Path:
    data = samples.astype("<f4").tobytes()
    fmt = struct.pack("<HHIIHH", 3, 1, 48000, 192000, 4, 32)
    body = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def test_samples_that_are_not_numbers_are_counted_and_reported(tmp_path):
    samples = 0.5 * np.sin(np.arange(48000) / 10.0)
    samples[100:150] = np.nan
    run = run_cli(["--audio", _float_wav(tmp_path / "f.wav", samples), "--report", tmp_path / "r.json", "--json"])
    assert run.returncode == 0, run.stdout
    report = json.loads((tmp_path / "r.json").read_text())
    assert any("50 samples were not finite" in text for text in report["limitations"])
    clipping = next(m for m in report["measurements"] if m["name"] == "clipping.runs")
    assert "non_finite_samples_replaced" in clipping["reliability"]["reasons"]


def test_map_suffix_follows_the_command_line_when_the_first_file_has_no_samples(tmp_path):
    for name, seconds in (("short", 1), ("long", 4)):
        with wave.open(str(tmp_path / f"{name}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(48000)
            handle.writeframes(np.full(48000 * seconds, 1000, "<i2").tobytes())
    run = run_cli([
        "--audio", tmp_path / "short.wav", "--audio", tmp_path / "long.wav", "--audio-start", "2",
        "--maps", "waveform", "--out-dir", tmp_path / "o", "--json",
    ])
    assert run.returncode == 0, run.stdout
    assert [p.name for p in (tmp_path / "o").iterdir()] == ["long_waveform_b.png"]


@pytest.mark.parametrize("loud_db", [10, 14, 20])
def test_a_loud_stretch_elsewhere_does_not_steal_the_alignment(loud_db):
    for seed in range(20):
        rng = np.random.default_rng(seed)
        a = np.concatenate([-30 + rng.normal(0, 2, 450), -30 + rng.normal(0, loud_db, 800)])
        lag, correlation = _envelope_lag(a, a[100:400] + rng.normal(0, 0.3, 300), 500)
        assert lag == -100 and correlation > 0.9


def _nearest_unused(visual, audio, lag, tolerance):
    pairs, used = [], set()
    for v in visual:
        free = [j for j in range(audio.size) if j not in used]
        if free:
            j = min(free, key=lambda k: abs(audio[k] - (v + lag)))
            if abs(audio[j] - (v + lag)) <= tolerance:
                used.add(j)
                pairs.append((v, float(audio[j])))
    return pairs


def test_fast_event_pairing_matches_the_exhaustive_rule():
    rng = np.random.default_rng(7)
    for _ in range(200):
        visual = sorted(rng.uniform(0, 5, rng.integers(1, 30)))
        audio = np.sort(rng.uniform(0, 5, rng.integers(1, 30)))
        lag = float(rng.uniform(-1, 1))
        assert _match(visual, audio, lag, 0.2) == _nearest_unused(visual, audio, lag, 0.2)


@needs_ffmpeg
def test_a_decode_time_limit_says_so(monkeypatch, tmp_path):
    from via.analyzers import audio_io
    from via.core import ValidationError

    class Immediate:
        def __init__(self, _seconds, stop):
            self.stop = stop

        def start(self):
            self.stop()

        def cancel(self):
            pass

    path = _float_wav(tmp_path / "f.wav", np.zeros(48000))
    _, blocks = audio_io.open_audio(path, 0.0, 10.0, force_ffmpeg=True)
    monkeypatch.setattr(audio_io.threading, "Timer", Immediate)
    with pytest.raises(ValidationError, match="time limit"):
        list(blocks)
