"""Items of issue 9: warnings and tools for comparing game captures. Synthetic pictures with known answers."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from via.analyzers.local_change import local_changes, structure_changes  # noqa: E402
from via.input_quality import dominant_color_pct  # noqa: E402

CLI = [sys.executable, "-B", str(ROOT / "scripts" / "analyze_visual_inference.py")]


def run(*args: str, ok: bool = True) -> str:
    out = subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=300)
    assert (out.returncode == 0) is ok, out.stdout[-2000:] + out.stderr[-2000:]
    return out.stdout


def landscape(seed: int = 3) -> np.ndarray:
    """Sky gradient over textured ground."""
    r = np.random.default_rng(seed)
    a = np.zeros((360, 640, 3), dtype=np.float32)
    a[:160] = np.linspace(150, 205, 160)[:, None, None] * np.array([0.75, 0.9, 1.15])
    blocks = np.repeat(np.repeat(r.uniform(40, 150, (50, 160)), 4, axis=0), 4, axis=1)
    a[160:] = blocks[..., None] * np.array([0.8, 1.0, 0.6])
    return np.clip(a, 0, 255).astype(np.uint8)


def save(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return path


def alert_ids(path: Path, *extra: str) -> set[str]:
    return {d["id"].split(":")[-1] for d in json.loads(run(path, "--summary", *extra))["diagnostics"]}


# -- a capture that is one colour -------------------------------------------------------------------


def test_one_color_capture_is_flagged_and_a_scene_is_not(tmp_path):
    flat = np.full((360, 640, 3), (32, 24, 48), dtype=np.uint8)
    flat[330:340, 200:440] = (230, 230, 230)  # a loading bar
    assert dominant_color_pct(flat) > 90
    assert "IMG-FLAT" in alert_ids(save(tmp_path / "loading.png", flat))
    assert dominant_color_pct(landscape()) < 40
    assert "IMG-FLAT" not in alert_ids(save(tmp_path / "scene.png", landscape()))


def test_flat_art_declared_as_ui_is_not_flagged(tmp_path):
    flat = np.full((360, 640, 3), (240, 240, 240), dtype=np.uint8)
    flat[40:80, 40:300] = (20, 90, 200)
    assert "IMG-FLAT" not in alert_ids(save(tmp_path / "ui.png", flat), "--style", "ui")


# -- scenery that disappeared ------------------------------------------------------------------------


def test_missing_scenery_is_located():
    before = landscape()
    after = before.copy()
    after[200:340, 320:600] = (150, 165, 180)  # a chunk replaced by fog
    found = structure_changes(before, after)
    assert [f["what"] for f in found] == ["sumiu"]
    x, y, w, h = found[0]["box_pct"]
    assert 45 <= x <= 55 and 50 <= y <= 60 and 35 <= w <= 45 and 30 <= h <= 45
    assert [f["what"] for f in structure_changes(after, before)] == ["apareceu"]


@pytest.mark.parametrize("change", [
    lambda a: a.copy(),
    lambda a: np.clip(a * 0.6, 0, 255).astype(np.uint8),  # darker shader, same scenery
    lambda a: np.clip(a * 1.25, 0, 255).astype(np.uint8),  # brighter
    lambda a: np.clip(a * np.array([1.15, 1.0, 0.8]), 0, 255).astype(np.uint8),  # warmer
    lambda a: np.clip(a + np.random.default_rng(1).normal(0, 4, a.shape), 0, 255).astype(np.uint8),  # grain
])
def test_a_shader_change_is_not_missing_scenery(change):
    before = landscape()
    assert structure_changes(before, change(before)) == []


def test_compare_dirs_says_where_detail_disappeared(tmp_path):
    before = landscape()
    after = before.copy()
    after[220:330, 340:560] = (150, 165, 180)
    save(tmp_path / "a" / "cave.png", before)
    save(tmp_path / "b" / "cave.png", after)
    text = run("--compare-dirs", tmp_path / "a", tmp_path / "b", "--same-camera", "--out-dir", tmp_path / "out")
    assert "o detalhe sumiu em" in text
    assert local_changes(before, after)["structure"][0]["what"] == "sumiu"


# -- sunset, banding map, chosen zoom -----------------------------------------------------------------


def test_sunset_as_cool_as_the_reference_is_not_flagged(tmp_path):
    dusk = np.zeros((360, 640, 3), dtype=np.uint8)
    dusk[:] = (110, 105, 125)
    dusk[180:] = landscape()[180:] // 2
    warmer, colder = dusk.copy(), np.clip(dusk * np.array([0.6, 0.8, 1.35]), 0, 255).astype(np.uint8)
    ref = save(tmp_path / "ref.png", dusk)
    assert "SCN-SUNSET-COOL" in alert_ids(ref, "--scene", "sunset")

    def flagged(candidate):
        found = json.loads(run(ref, candidate, "--scene", "sunset", "--summary"))["diagnostics"]
        return sorted(d["id"] for d in found if d["id"].endswith("SCN-SUNSET-COOL"))

    assert flagged(save(tmp_path / "same.png", warmer)) == ["img1:SCN-SUNSET-COOL"]  # only the reference
    assert flagged(save(tmp_path / "cold.png", colder)) == ["img1:SCN-SUNSET-COOL", "img2:SCN-SUNSET-COOL"]


def test_banding_map_paints_the_stair_steps(tmp_path):
    ramp = np.repeat(np.linspace(40, 90, 640) // 6 * 6, 1)
    image = np.tile(ramp[None, :, None], (360, 1, 3)).astype(np.uint8)
    run(save(tmp_path / "ramp.png", image), "--maps", "banding", "--out-dir", tmp_path / "out")
    painted = np.asarray(Image.open(tmp_path / "out" / "01_ramp_banding.png").convert("RGB"))
    magenta = (painted[..., 0] == 255) & (painted[..., 1] == 0) & (painted[..., 2] == 200)
    assert magenta.mean() > 0.3


def test_zoom_at_magnifies_the_chosen_places(tmp_path):
    image = landscape()
    image[20:30, 600:610] = (255, 0, 0)
    path = save(tmp_path / "s.png", image)
    run(path, "--zoom-at", "94.5,7", "--zoom-at", "10,90", "--out-dir", tmp_path / "out")
    sheet = np.asarray(Image.open(tmp_path / "out" / "01_s_zoom_check.png").convert("RGB"))
    assert sheet.shape[1] == 2 * 480 + 4
    red = (sheet[..., 0] == 255) & (sheet[..., 1] == 0) & (sheet[..., 2] == 0)
    assert red[:, :484].sum() >= 800 and red[:, 484:].sum() == 0


@pytest.mark.parametrize("argv", [["--zoom-at", "50,50"], ["--zoom-at", "150,5", "--out-dir", "o"], ["--zoom-at", "abc", "--out-dir", "o"]])
def test_bad_zoom_requests_are_errors(tmp_path, argv):
    run(save(tmp_path / "s.png", landscape()), *argv, ok=False)
