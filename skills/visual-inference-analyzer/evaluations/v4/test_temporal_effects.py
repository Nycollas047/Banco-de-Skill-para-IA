"""Trail, fade and dissolve candidates on synthetic sequences with known answers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SKILL = Path(__file__).resolve().parents[2]
CLI = SKILL / "scripts" / "analyze_visual_inference.py"
H, W = 144, 256


def _noise(seed: int, cell: int, height: int, width: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(20, 236, (height // cell + 1, width // cell + 1, 3)).astype(np.float32)
    return small.repeat(cell, axis=0).repeat(cell, axis=1)[:height, :width]


def _write(folder: Path, frames: list[np.ndarray]) -> Path:
    folder.mkdir()
    for index, frame in enumerate(frames):
        Image.fromarray(np.clip(frame, 0, 255).astype(np.uint8)).save(folder / f"f{index:03d}.png")
    return folder


def _run(*args: str) -> dict:
    done = subprocess.run([sys.executable, "-B", str(CLI), *args, "--json"], capture_output=True, text=True, check=True)
    return json.loads(done.stdout)


def _moving_square(alpha: float, count: int = 12) -> list[np.ndarray]:
    background, square = _noise(1, 8, H, W) * 0.5, _noise(2, 4, 40, 40)
    frames = []
    for index in range(count):
        x = 20 + 14 * index
        frame = background.copy()
        if alpha and index:
            old = x - 14
            frame[50:90, old : old + 40] = (1 - alpha) * frame[50:90, old : old + 40] + alpha * square
        frame[50:90, x : x + 40] = square
        frames.append(frame)
    return frames


@pytest.mark.parametrize("alpha,expected", [(0.0, False), (0.4, True)])
def test_trail_candidate_follows_the_injected_mixture(tmp_path: Path, alpha: float, expected: bool) -> None:
    frames = _write(tmp_path / "frames", _moving_square(alpha))
    ghosting = _run("--frames", str(frames), "--motion")["sequence"]["ghosting"]
    assert ghosting["assessed_frames"] > 0
    assert ghosting["candidate"] is expected
    if expected:
        assert abs(ghosting["alpha_median"] - alpha) < 0.15


def test_ghost_map_report_and_claim(tmp_path: Path) -> None:
    frames = _write(tmp_path / "frames", _moving_square(0.5))
    payload = _run(
        "--frames", str(frames), "--motion", "--maps", "ghost_map", "--out-dir", str(tmp_path / "out"),
        "--report", str(tmp_path / "report.json"), "--json-out", str(tmp_path / "payload.json"), "--verify", "ghosting",
    )
    saved = json.loads((tmp_path / "payload.json").read_text(encoding="utf-8"))
    assert Path(saved["artifacts"]["ghost_map"]).is_file()
    claim = payload["claims"][0]
    assert claim["status"] == "evidence_available" and claim["verdict_allowed"] is False
    assert "do not call it confirmed" in claim["allowed_conclusion"]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    diagnosis = next(d for d in report["diagnostics"] if d["id"] == "seq:TMP-GHOST")
    assert diagnosis["status"] == "possible" and diagnosis["alternatives"] and diagnosis["evidence"]
    assert report["recommendations"][0]["level"] == "L5"


def test_still_view_blocks_the_trail_claim(tmp_path: Path) -> None:
    frames = _write(tmp_path / "frames", [_noise(3, 6, H, W)] * 6)
    payload = _run("--frames", str(frames), "--motion", "--verify", "ghosting")
    assert payload["claims"][0]["status"] == "blocked"


def test_fade_and_dissolve_are_listed(tmp_path: Path) -> None:
    a, b = _noise(4, 12, H, W), _noise(5, 12, H, W)
    fade = _write(tmp_path / "fade", [a] * 3 + [a * (1 - step / 8) for step in range(1, 8)])
    dissolve = _write(tmp_path / "dissolve", [a] * 3 + [a + (b - a) * step / 8 for step in range(1, 8)] + [b] * 3)
    found = _run("--frames", str(fade), "--motion")["sequence"]["transitions_effects"]
    assert [e["type"] for e in found] == ["fade"]
    found = _run("--frames", str(dissolve), "--motion")["sequence"]["transitions_effects"]
    assert [e["type"] for e in found] == ["dissolve"]


def test_edge_alternation_is_reported_without_a_shimmer_verdict(tmp_path: Path) -> None:
    """Moving objects raise the figure too, so it must never come with a candidate flag or a diagnosis."""
    frames = _write(tmp_path / "frames", _moving_square(0.0))
    payload = _run("--frames", str(frames), "--motion", "--json-out", str(tmp_path / "out.json"))
    instability = payload["sequence"]["instability"]
    assert instability["compensated_edge_alternation_pct"] is not None
    assert not any("shimmer" in key for key in instability)
    claim = _run("--frames", str(frames), "--motion", "--verify", "shimmering")["claims"][0]
    assert claim["verdict_allowed"] is False and "visual inspection" in claim["allowed_conclusion"]


def test_long_gaps_give_a_histogram_and_a_missing_frame_estimate() -> None:
    sys.path.insert(0, str(SKILL / "scripts"))
    from via.analyzers.media_probe import interval_stats

    stamps = [0, 10, 20, 30, 70, 80, 90]
    stats = interval_stats([float(v) for v in stamps])
    assert stats["missing_frames_estimated"] == 3
    assert stats["histogram_vs_median"]["2.5-4.5x"] == 1 and sum(stats["histogram_vs_median"].values()) == 6
