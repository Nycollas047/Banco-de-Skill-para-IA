"""Stage 5: audio measurements and audio-video time relation, on signals with known values."""

from __future__ import annotations

import shutil
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import run_cli
from via.analyzers.audio import AudioAccumulator, compare
from via.analyzers.audio_io import open_audio
from via.analyzers.av_sync import match_events

RATE = 48000
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
EVENTS_S = (0.5, 1.2, 2.6, 3.1, 4.4)


def _sine(hz: float = 997.0, amplitude: float = 1.0, seconds: float = 2.0, rate: int = RATE) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * hz * np.arange(int(rate * seconds)) / rate)


def _beeps(shift: float = 0.0, seconds: float = 6.0) -> np.ndarray:
    x = np.zeros(int(RATE * seconds))
    for start in EVENTS_S:
        a = int((start + shift) * RATE)
        x[a : a + int(0.08 * RATE)] = _sine(880, 0.5, 0.08)
    return x


def _wav(path: Path, samples: np.ndarray, rate: int = RATE) -> Path:
    x = samples.reshape(len(samples), -1)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(x.shape[1])
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(x, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())
    return path


def _measure(samples: np.ndarray, rate: int = RATE, block: int = 7000) -> AudioAccumulator:
    x = samples.reshape(len(samples), -1).astype(np.float32)
    acc = AudioAccumulator(rate, x.shape[1])
    for start in range(0, len(x), block):
        acc.add(x[start : start + block])
    acc.finish()
    return acc


# -- levels, loudness, spectrum ---------------------------------------------------------------------


def test_full_scale_sine_levels_and_bs1770_reference_loudness():
    result = _measure(_sine()).result()
    channel = result["levels"]["channels"][0]
    assert channel["peak_dbfs"] == pytest.approx(0.0, abs=0.01)
    assert channel["rms_dbfs"] == pytest.approx(-3.01, abs=0.02)
    assert channel["crest_db"] == pytest.approx(3.01, abs=0.03)
    # BS.1770: a 0 dBFS 997 Hz sine in one channel reads -3.01 LKFS.
    assert result["loudness"]["integrated_lkfs"] == pytest.approx(-3.01, abs=0.05)
    assert result["spectrum"]["bands_pct"]["mid"] > 99.9
    assert result["spectrum"]["centroid_hz"] == pytest.approx(997, abs=3)


@pytest.mark.parametrize("rate", [8000, 44100, 96000])
def test_loudness_is_the_same_at_other_sample_rates(rate):
    result = _measure(_sine(rate=rate), rate).result()
    assert result["loudness"]["integrated_lkfs"] == pytest.approx(-3.01, abs=0.1)


def test_block_size_does_not_change_the_result():
    x = np.random.default_rng(3).standard_normal(RATE * 2) * 0.1
    x[1000:1006] = 1.0
    a, b = _measure(x, block=997).result(), _measure(x, block=65536).result()
    assert a == b
    assert a["clipping"]["runs"] == 1 and a["clipping"]["samples"] == 6


def test_clipping_run_across_blocks_counts_once():
    x = np.zeros(3000)
    x[995:1005] = -1.0
    result = _measure(x, block=1000).result()
    assert (result["clipping"]["runs"], result["clipping"]["samples"]) == (1, 10)


def test_silence_segments_and_onsets():
    result = _measure(_beeps()).result()
    assert result["onsets"]["count"] == len(EVENTS_S)
    assert [o["t_s"] for o in result["onsets"]["first"]] == pytest.approx(list(EVENTS_S), abs=0.011)
    assert result["silence"]["count"] == len(EVENTS_S) + 1


def test_digital_silence_gives_nulls_not_infinities():
    result = _measure(np.zeros((RATE, 2))).result()
    assert result["levels"]["channels"][0] == {
        "peak_dbfs": None, "true_peak_dbtp": None, "rms_dbfs": None, "crest_db": None, "dc_offset": 0.0,
    }
    assert result["loudness"]["integrated_lkfs"] is None and result["spectrum"] is None
    assert result["silence"]["total_s"] == pytest.approx(1.0, abs=0.02)


def test_very_short_signal_still_reports():
    result = _measure(_sine(seconds=0.005)).result()
    assert result["status"] == "ok" and result["loudness"]["integrated_lkfs"] is None
    assert result["spectrum"] is not None


def test_ab_reports_gain_lag_and_refuses_unrelated_alignment():
    reference = _measure(_beeps())
    delayed = _measure(_beeps(0.2) * 0.5)
    out = compare(reference, delayed)
    assert out["rms_delta_db"] == pytest.approx(-6.02, abs=0.1)
    assert out["alignment"]["candidate_lag_ms"] == pytest.approx(200, abs=10)
    noise = _measure(np.random.default_rng(1).standard_normal(RATE * 6) * 0.1)
    other = compare(reference, noise)
    assert other["alignment"]["same_content_supported"] is False
    assert other["alignment"]["candidate_lag_ms"] is None


# -- readers ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("tag, bits", [(1, 8), (1, 24), (1, 32), (3, 32), (3, 64)])
def test_wav_sample_formats(tmp_path, tag, bits):
    x = _sine(amplitude=0.5, seconds=0.1)
    if tag == 3:
        raw = x.astype("<f4" if bits == 32 else "<f8").tobytes()
    elif bits == 8:
        raw = np.round(x * 127 + 128).astype(np.uint8).tobytes()
    elif bits == 24:
        raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in np.round(x * 8388607))
    else:
        raw = np.round(x * 2147483647).astype("<i4").tobytes()
    fmt = struct.pack("<HHIIHH", tag, 1, RATE, RATE * bits // 8, bits // 8, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(raw)) + raw
    path = tmp_path / "x.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    info, blocks = open_audio(path, 0.0, 10.0)
    data = np.concatenate(list(blocks))
    assert info["read_by"] == "native WAV reader" and data.shape == (4800, 1)
    assert np.abs(data).max() == pytest.approx(0.5, abs=0.01)


def test_cli_audio_window_compare_and_maps(tmp_path):
    a, b = _wav(tmp_path / "a.wav", _beeps()), _wav(tmp_path / "b.wav", _beeps(0.2))
    out = tmp_path / "out"
    run = run_cli(["--audio", str(a), "--audio", str(b), "--out-dir", str(out)], expect_json=True)
    assert run.returncode == 0, run.stdout
    assert run.payload["mode"] == "audio" and len(run.payload["files"]) == 2
    assert {"audio_diff", "audio_spectrum", "waveform_a", "spectrogram_b", "levels_a"} <= set(run.payload["artifacts"])
    assert all(Path(p).is_file() for p in run.payload["artifacts"].values())

    window = run_cli(["--audio", str(a), "--audio-start", "1", "--audio-max-seconds", "2"], expect_json=True)
    assert window.payload["audio"]["duration_analyzed_s"] == 2.0
    assert window.payload["audio"]["onsets"]["count"] == 2  # the events at 1.2 s and 2.6 s
    assert any("--audio-max-seconds" in text for text in window.payload["warnings"])


def test_cli_truncated_wav_is_reported(tmp_path):
    path = _wav(tmp_path / "a.wav", _sine())
    path.write_bytes(path.read_bytes()[:20000])
    run = run_cli(["--audio", str(path)], expect_json=True)
    assert run.returncode == 0 and any("shorter than its header" in w for w in run.payload["warnings"])


@pytest.mark.parametrize(
    "extra, code",
    [
        (["--av-sync"], "video_required"),
        (["--audio-start", "1"], "audio_required"),
        (["--audio", "a.wav", "--audio", "b.wav", "--audio", "c.wav"], "too_many_audio"),
        (["--video", "v.mp4", "--audio", "a.wav", "--audio", "b.wav"], "too_many_audio"),
        (["--audio", "a.wav", "--fps-csv", "f.csv"], "audio_exclusive"),
        (["--audio", "a.wav", "--capture-meta", "c.json"], "unsupported_option"),
        (["--audio", "a.wav", "--audio-max-seconds", "0"], "bad_audio_option"),
        (["--video", "v.mp4", "--audio-start", "2"], "bad_video_option"),
        (["--video", "v.mp4", "--probe-only", "--av-sync"], "video_exclusive"),
        (["--audio", "missing.wav"], "audio_not_found"),
    ],
)
def test_bad_audio_options(extra, code):
    run = run_cli([*extra, "--json"], expect_json=True)
    assert run.returncode != 0
    assert run.payload["error"]["code"] == code


def test_plan_for_audio_and_av():
    audio = run_cli(["--plan", "--audio", "a.wav"], expect_json=True).payload["plan"]
    assert set(audio["selected"]) == {"audio"}
    assert audio["skipped"]["spatial"] == "--audio runs alone"
    video = run_cli(["--plan", "--video", "v.mp4", "--av-sync"], expect_json=True).payload["plan"]
    plain = run_cli(["--plan", "--video", "v.mp4"], expect_json=True).payload["plan"]
    assert "av_sync" not in plain["selected"] and "audio" not in plain["selected"]
    if HAS_FFMPEG:
        assert set(video["selected"]) == {"media_probe", "motion", "audio", "av_sync"}


# -- event matching ---------------------------------------------------------------------------------


def test_match_finds_the_offset_and_its_sign():
    out = match_events(list(EVENTS_S), [t + 0.2 for t in EVENTS_S], 1 / 30, 6.0)
    assert out["status"] == "ok" and out["offset_ms"] == pytest.approx(200, abs=1) and out["matched"] == 5


def test_evenly_spaced_events_are_ambiguous():
    visual = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    out = match_events(visual, [t + 0.1 for t in visual], 1 / 30, 20.0)
    assert out["status"] == "inconclusive" and "repetitive" in out["reason"]
    assert out["offset_ms"] is None


def test_unrelated_and_dense_onsets_are_inconclusive():
    unrelated = match_events([0.5, 1.9, 4.0], [0.9, 2.05, 5.3], 1 / 30, 10.0)
    assert unrelated["status"] == "inconclusive"
    dense = match_events(list(EVENTS_S), list(np.arange(0, 6, 0.15)), 1 / 30, 6.0)
    assert dense["status"] == "inconclusive" and "chance" in dense["reason"]


# -- video files ------------------------------------------------------------------------------------


def _clip(tmp_path: Path, shift: float, name: str, extra: tuple[str, ...] = (), audio: bool = True) -> Path:
    folder = tmp_path / f"frames_{name}"
    folder.mkdir()
    for index in range(180):
        frame = np.full((96, 128, 3), 40, np.uint8)
        frame[20:50, 10 + index % 60 : 40 + index % 60] = (90, 120, 160)
        if any(0 <= index - round(t * 30) <= 2 for t in EVENTS_S):
            frame[:] = 235
        Image.fromarray(frame).save(folder / f"f{index:03d}.png")
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", "30", "-i", str(folder / "f%03d.png")]
    if audio:
        command += [*extra, "-i", str(_wav(tmp_path / f"{name}.wav", _beeps(shift))), "-c:a", "aac", "-b:a", "128k"]
    path = tmp_path / f"{name}.mp4"
    subprocess.run([*command, "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@needs_ffmpeg
def test_video_av_sync_measures_a_known_delay(tmp_path):
    path = _clip(tmp_path, 0.2, "late")
    out = tmp_path / "out"
    run = run_cli(["--video", str(path), "--av-sync", "--out-dir", str(out)], expect_json=True)
    assert run.returncode == 0, run.stdout
    sync = run.payload["av_sync"]
    assert sync["status"] == "ok"
    assert sync["events"]["offset_ms"] == pytest.approx(200, abs=25)
    assert sync["streams"]["audio_packets"]["gaps_over_5ms"] == 0
    assert {"av_timeline", "waveform", "timeline"} <= set(run.payload["artifacts"])


@needs_ffmpeg
def test_stream_start_offset_in_the_container_is_counted(tmp_path):
    path = _clip(tmp_path, 0.0, "shifted", extra=("-itsoffset", "0.3"))
    run = run_cli(["--video", str(path), "--av-sync"], expect_json=True)
    sync = run.payload["av_sync"]
    assert sync["streams"]["audio_start_minus_video_start_ms"] == pytest.approx(300, abs=30)
    assert sync["events"]["offset_ms"] == pytest.approx(300, abs=30)


@needs_ffmpeg
def test_separate_audio_file_and_video_without_audio(tmp_path):
    silent = _clip(tmp_path, 0.0, "mute", audio=False)
    run = run_cli(["--video", str(silent), "--av-sync"], expect_json=True)
    assert run.payload["av_sync"]["reason"] == "the video has no audio stream"
    track = _wav(tmp_path / "early.wav", _beeps(-0.12))
    run = run_cli(["--video", str(silent), "--audio", str(track)], expect_json=True)
    assert run.payload["av_sync"]["events"]["offset_ms"] == pytest.approx(-120, abs=25)
    assert "assumed" in run.payload["av_sync"]["audio_source"]


@needs_ffmpeg
def test_compressed_audio_and_media_without_audio(tmp_path):
    source = _wav(tmp_path / "s.wav", _sine(amplitude=0.1, seconds=3))
    flac = tmp_path / "s.flac"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), str(flac)], check=True)
    run = run_cli(["--audio", str(flac)], expect_json=True)
    assert run.payload["media"]["read_by"] == "ffmpeg" and run.payload["media"]["lossy_codec"] is False
    assert run.payload["audio"]["levels"]["channels"][0]["peak_dbfs"] == pytest.approx(-20, abs=0.05)
    silent = _clip(tmp_path, 0.0, "mute2", audio=False)
    run = run_cli(["--audio", str(silent)], expect_json=True)
    assert run.payload["error"]["code"] == "no_audio_stream"


@needs_ffmpeg
def test_loudness_agrees_with_ffmpeg_ebur128(tmp_path):
    x = np.random.default_rng(5).standard_normal((RATE * 6, 2)) * 0.08
    x[RATE * 2 : RATE * 4] *= 0.1
    path = _wav(tmp_path / "n.wav", x)
    done = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )
    summary = done.stderr.split("Integrated loudness:")[-1]
    theirs = float(summary.split("I:")[1].split("LUFS")[0])
    ours = run_cli(["--audio", str(path)], expect_json=True).payload["audio"]["loudness"]["integrated_lkfs"]
    assert ours == pytest.approx(theirs, abs=0.15)


@needs_ffmpeg
def test_window_timestamps_when_the_picture_starts_after_the_sound(tmp_path):
    source = _clip(tmp_path, 0.0, "base")
    late = tmp_path / "late_picture.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-itsoffset", "0.5", "-i", str(source), "-i", str(source),
         "-map", "0:v", "-map", "1:a", "-c", "copy", str(late)],
        check=True,
    )
    run = run_cli(["--video", str(late), "--video-start", "1", "--video-max-frames", "5"], expect_json=True)
    assert run.returncode == 0, run.stdout
    assert run.payload["window"]["start_ms"] == pytest.approx(1000, abs=34)
