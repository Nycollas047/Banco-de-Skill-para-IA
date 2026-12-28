"""Repository issue 3: what a real shader round showed (rebuilt here with synthetic pictures)."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from test_issue2 import _run, _shot
from via import color_guide as cg
from via.analyzers import harmony as hm
from via.analyzers.stray import find_stray_color
from via.analyzers.vignette import edge_change


def _paint(lightness, chroma, hue):
    return (hm.to_encoded(hm.lch_to_linear(lightness, chroma, hue)) * 255).round().astype(np.uint8)


def _flat(hue=120.0, chroma=0.04, size=(360, 640)):
    image = np.empty((*size, 3), np.uint8)
    image[:] = _paint(0.45, chroma, hue)
    return image


def _ids(path, *extra):
    result = json.loads(_run([path, "--no-overlay", "--json", *extra])[1])["results"][0]
    return {d["id"] for d in result["diagnostics"]["probable_diagnoses"]}


def _dusk(warm_part, chroma=0.03):
    image = _flat(270.0, chroma)
    image[int(360 * (1 - warm_part)):] = _paint(0.6, chroma * 1.6, 45.0)
    return image


def test_muted_dusk_with_warm_light_passes_and_gray_or_cold_does_not(tmp_path):
    for name, image, flagged in (("dusk", _dusk(0.6), False), ("cold", _dusk(0.0), True), ("green", _flat(150.0, 0.02), True)):
        path = tmp_path / f"{name}.png"
        Image.fromarray(image).save(path)
        assert ("SCN-SUNSET-COOL" in _ids(path, "--scene", "sunset")) is flagged, name


def test_small_foreign_spots_are_located(tmp_path):
    image = _flat()
    assert not find_stray_color(image)["detected"]
    for x in (100, 130, 160):
        image[300:312, x:x + 12] = (30, 80, 255)
    found = find_stray_color(image)
    assert found["detected"] and found["pixels"] == 432 and 240 < found["hue"] < 290
    assert all(p["y_pct"] > 75 and p["x_pct"] < 35 for p in found["places"])
    mask = np.zeros(image.shape[:2], bool)
    mask[290:320] = True
    assert not find_stray_color(image, exclude_mask=mask)["detected"]
    path = tmp_path / "s.png"
    Image.fromarray(image).save(path)
    assert "COL-STRAY" in _ids(path)
    assert "Pontinhos de cor estranha" in _run([path, "--palette"])[1]


def test_a_large_or_related_color_is_not_stray():
    big, near = _flat(), _flat()
    big[:, :200] = (30, 80, 255)
    near[300:320, 100:140] = _paint(0.6, 0.14, 140.0)
    assert not find_stray_color(big)["detected"] and not find_stray_color(near)["detected"]


def _shade(path, target, strength):
    image = np.asarray(Image.open(path), float)
    h, w = image.shape[:2]
    y, x = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    target.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((image * (1 - strength * ((x * x + y * y) / 2)[..., None])).astype(np.uint8)).save(target)


def test_moving_vignette_is_told_apart_from_other_changes(tmp_path):
    base = np.asarray(Image.open(_shot(tmp_path / "old" / "x.png", 1)).convert("L"), np.float32) / 255
    y, x = np.meshgrid(np.linspace(-1, 1, 360), np.linspace(-1, 1, 640), indexing="ij")
    radius = ((x * x + y * y) / 2).astype(np.float32)
    assert edge_change(base, base * (1 - 0.5 * radius))["detected"]
    assert not edge_change(base, base)["detected"]
    assert not edge_change(base, base * 0.7)["detected"]  # everything darker
    corner = base.copy()
    corner[:80, :120] *= 0.4  # an object in one corner
    assert not edge_change(base, corner)["detected"]
    _shade(tmp_path / "old" / "x.png", tmp_path / "new" / "x.png", 0.5)
    code, text = _run(["--compare-dirs", tmp_path / "old", tmp_path / "new"])
    assert code == 0 and "só a borda da imagem mudou" in text and "FID-BORDER" in text


def test_an_even_color_is_a_family_at_every_hue():
    for hue in range(0, 360, 5):
        found = hm.families(np.full(100, float(hue)), np.ones(100))
        assert len(found) == 1 and hm.hue_gap(found[0]["hue"], hue) < 0.1 and found[0]["share_pct"] == 100.0


def test_turned_hue_and_overlap_are_explained(tmp_path):
    rows = cg.findings(hm.measure_harmony(_flat(330.0, 0.06)), hm.measure_harmony(_flat(305.0, 0.06)))
    turned = next(r for r in rows if r["id"] == "turned")
    assert turned["gap_deg"] == pytest.approx(25, abs=3)
    same = hm.measure_harmony(_flat(305.0, 0.06))
    assert not any(r["id"] == "turned" for r in cg.findings(same, same))
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    Image.fromarray(_flat(120.0)).save(a)
    Image.fromarray(_flat(270.0)).save(b)
    text = _run([a, b, "--palette"])[1]
    assert "Distância de cor" in text and "não some" in text


def _versions(tmp_path):
    """x: only noise. y: a real change."""
    for name in "xy":
        _shot(tmp_path / "old" / f"{name}.png", 1)
        _shot(tmp_path / "again" / f"{name}.png", 1, (1.02, 1.0, 1.0))
    _shot(tmp_path / "new" / "x.png", 1, (1.02, 1.0, 1.0))
    _shot(tmp_path / "new" / "y.png", 1, (0.6, 0.9, 1.0))
    return ["--compare-dirs", tmp_path / "old", tmp_path / "new", "--noise-dir", tmp_path / "again"]


def test_noise_floor_and_parallel_run_give_one_equal_report(tmp_path):
    argv = _versions(tmp_path)
    code, one = _run([*argv, "--json"])
    assert code == 0, one
    assert _run([*argv, "--json", "--jobs", "2"]) == (0, one)
    warmth = {r["scene"]: r["metrics"]["photometric.normalized_warmth_index"] for r in json.loads(one)["scenes"]}
    assert warmth["x"]["within_noise"] is True and warmth["y"]["within_noise"] is False
    text = _run(argv)[1]
    assert "dentro do ruído" in text and "acima do ruído" in text and "Como ler" in text


def test_target_wins_over_the_sunset_rule(tmp_path):
    for folder, part in (("old", 1.0), ("new", 0.2), ("look", 0.15)):
        (tmp_path / folder).mkdir()
        Image.fromarray(_dusk(part, 0.04)).save(tmp_path / folder / "x.png")
    argv = ["--compare-dirs", tmp_path / "old", tmp_path / "new", "--same-camera", "--scene", "sunset", "--json"]
    plain = json.loads(_run(argv)[1])["scenes"][0]
    assert "SCN-SUNSET-COOL" in plain["new_alerts"]
    row = json.loads(_run([*argv, "--target-dir", tmp_path / "look"])[1])["scenes"][0]
    assert row["target"]["after_deg"] < row["target"]["before_deg"]
    assert "SCN-SUNSET-COOL" in row["explained_alerts"] and "SCN-SUNSET-COOL" not in row["new_alerts"]


@pytest.mark.parametrize("extra", [["--noise-dir", "."], ["--target-dir", "."], ["--jobs", "2"]])
def test_folder_options_need_compare_dirs(tmp_path, extra):
    assert _run([_shot(tmp_path / "a.png", 1), *extra])[0] == 1


def test_bad_folder_requests_are_errors(tmp_path):
    argv = _versions(tmp_path)
    (tmp_path / "empty").mkdir()
    assert "bad_jobs" in _run([*argv, "--jobs", "0"])[1]
    assert "no_matching_files" in _run([*argv[:3], "--noise-dir", tmp_path / "empty"])[1]


def test_skill_covers_shape_and_delegated_work():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[2] / "SKILL.md").read_text(encoding="utf-8")
    assert "3 differences of shape" in text and "Delegated work" in text
