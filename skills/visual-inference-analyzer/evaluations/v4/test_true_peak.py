"""True peak between samples and loudness weights of declared multichannel layouts."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SKILL / "scripts"))

from via.analyzers.audio import AudioAccumulator  # noqa: E402

RATE = 48000


def _run(samples: np.ndarray, layout: str | None = None, block: int = 4096) -> dict:
    acc = AudioAccumulator(RATE, samples.shape[1], layout)
    for start in range(0, len(samples), block):
        acc.add(samples[start : start + block].astype(np.float32))
    acc.finish()
    return acc.result()


def _tone(hz: float, phase: float = 0.0, amplitude: float = 0.5, seconds: float = 1.0) -> np.ndarray:
    t = np.arange(int(RATE * seconds)) / RATE
    return amplitude * np.sin(2 * np.pi * hz * t + phase)


@pytest.mark.parametrize("block", [1000, 65536])
def test_true_peak_finds_the_crest_between_samples(block: int) -> None:
    # At a quarter of the rate and 45 degrees every sample sits 3.01 dB under the crest.
    channel = _run(_tone(RATE / 4, np.pi / 4, 0.5)[:, None], block=block)["levels"]["channels"][0]
    assert channel["peak_dbfs"] == pytest.approx(-9.03, abs=0.02)
    assert channel["true_peak_dbtp"] == pytest.approx(-6.02, abs=0.2)


def test_multichannel_weights_follow_the_declared_layout() -> None:
    tone = _tone(997.0)
    silent = np.zeros_like(tone)
    front = np.stack([tone, silent, silent, silent, silent, silent], axis=1)
    surround = np.stack([silent, silent, silent, silent, tone, silent], axis=1)
    lfe = np.stack([silent, silent, silent, tone, silent, silent], axis=1)
    loud = lambda x: _run(x, "5.1")["loudness"]["integrated_lkfs"]
    assert loud(surround) - loud(front) == pytest.approx(1.49, abs=0.05)
    assert loud(lfe) is None
    unknown = _run(front, None)["loudness"]
    assert unknown["integrated_lkfs"] is None and "layout" in unknown["reason"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_five_one_agrees_with_ffmpeg(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    samples = rng.normal(0, 0.05, (RATE * 4, 6)).astype(np.float32)
    path = tmp_path / "surround.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-channel_layout", "5.1", "-i", "pipe:0",
         "-c:a", "pcm_s16le", str(path)],
        input=samples.tobytes(), check=True,
    )
    from via.pipeline.audio import accumulate

    info, acc = accumulate(path, 0.0, 60.0)
    assert info["channel_layout"] == "5.1"
    report = subprocess.run(
        ["ffmpeg", "-nostats", "-i", str(path), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True
    ).stderr
    expected = float(report.rsplit("I:", 1)[1].split("LUFS")[0])
    acc.finish()
    assert acc.result()["loudness"]["integrated_lkfs"] == pytest.approx(expected, abs=0.15)
