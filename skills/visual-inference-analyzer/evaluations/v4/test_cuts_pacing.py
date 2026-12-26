"""Scene cuts, edge alternation and the frametime graph, on sequences and logs with known content."""

from __future__ import annotations

import numpy as np
import pytest

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers.motion import SequenceAnalyzer


def _scene(seed: int) -> np.ndarray:
    return np.asarray(make_rich_scene(480, 312, seed).convert("RGB"))[:270, :320].copy()


def _analyze(frames: list[np.ndarray]) -> dict:
    analyzer = SequenceAnalyzer()
    for index, frame in enumerate(frames):
        analyzer.add(f"f{index:02d}", frame)
    return analyzer.result()


def _other_scene() -> np.ndarray:
    return _scene(11)[::-1, ::-1].copy()


def test_a_hard_cut_is_found_and_kept_out_of_instability():
    result = _analyze([_scene(3)] * 5 + [_other_scene()] * 5)
    assert result["cuts"]["count"] == 1 and result["cuts"]["first_frames_after"] == ["f05"]
    assert result["instability"]["max_outlier_pct"] == 0.0
    assert result["luminance"]["step_count"] == 0


def test_only_cuts_leaves_instability_unmeasured():
    result = _analyze([_scene(3), _other_scene(), _scene(3), _other_scene()])
    assert result["cuts"]["count"] == 3
    assert result["instability"]["mean_outlier_pct"] is None
    assert result["instability"]["peak_frame"] is None


def test_pan_and_flash_are_not_cuts():
    wide = np.asarray(make_rich_scene(640, 312, 3).convert("RGB"))[:270]
    pan = _analyze([wide[:, i * 12 : i * 12 + 320].copy() for i in range(8)])
    scene = _scene(3)
    flash = np.clip(scene.astype(np.int16) + 80, 0, 255).astype(np.uint8)
    assert pan["cuts"]["count"] == 0
    assert _analyze([scene, scene, flash, scene, scene])["cuts"]["count"] == 0


def test_an_edge_that_alternates_concentrates_on_edges():
    base = _scene(3)
    base[100:140, 40:120:4] = 230
    moved = base.copy()
    moved[100:140, 40:120] = np.roll(base[100:140, 40:120], 1, axis=1)  # only this patch crawls
    result = _analyze([base, moved] * 4)
    instability = result["instability"]
    # A share of all edge pixels of the frame, of which only the patch crawls.
    assert instability["edge_alternation_pct"] > 5
    assert instability["flat_alternation_pct"] < instability["edge_alternation_pct"] / 5


def test_a_still_sequence_has_no_alternation():
    result = _analyze([_scene(3)] * 6)
    assert result["instability"]["edge_alternation_pct"] == 0.0 and result["cuts"]["count"] == 0


@pytest.fixture()
def log(tmp_path):
    path = tmp_path / "run.csv"
    values = [10.0] * 940 + [20.0] * 59 + [200.0]
    path.write_text("FrameTime\n" + "".join(f"{v}\n" for v in values))
    return path


def test_the_graph_is_written_with_p95(log, tmp_path):
    run = run_cli(["--fps-csv", log, "--maps", "frame_pacing", "--out-dir", tmp_path / "out", "--json"])
    assert run.returncode == 0, run.stdout
    fps = run.payload["fps"]
    assert fps["frametime_p95_ms"] == 20.0
    assert (tmp_path / "out" / "run_frame_pacing.png").is_file()


def test_without_the_map_the_fps_result_is_unchanged(log, tmp_path):
    run = run_cli(["--fps-csv", log, "--out-dir", tmp_path / "out", "--json"])
    assert "frametime_p95_ms" not in run.payload["fps"] and "artifacts" not in run.payload["fps"]
    run = run_cli(["--fps-csv", log, "--maps", "frame_pacing", "--json"])
    assert any("needs --out-dir" in w for w in run.payload["fps"]["warnings"])
