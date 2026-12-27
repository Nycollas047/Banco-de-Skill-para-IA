"""Version 5.1: color guide for shaders (synthetic pictures)."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from via import color_guide as cg
from via.analyzers import harmony as hm
from via.analyzers.look import canvas
from via.cli import main


def _run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(a) for a in argv])
    return code, out.getvalue()


def _picture(shadow, light, *, accent=None, size=(320, 180)):
    """Dark to bright ramp whose hue goes from ``shadow`` to ``light`` (degrees), with a small accent patch."""
    width, height = size
    noise = np.random.default_rng(1).normal(0, 0.01, (height, width))
    image = np.zeros((height, width, 3))
    for x in range(width):
        part = x / (width - 1)
        hue = shadow if part < 0.5 else light
        image[:, x] = hm.to_encoded(hm.lch_to_linear(0.2 + 0.55 * part, 0.05, hue))
    image = np.clip(image + noise[..., None], 0, 1)
    if accent is not None:
        image[70:100, 40:75] = hm.to_encoded(hm.lch_to_linear(0.7, 0.14, accent))
    return (image * 255).round().astype(np.uint8)


def _save(path, image):
    Image.fromarray(image).save(path)
    return path


def test_color_space_round_trip_and_known_values():
    rgb = np.random.default_rng(0).uniform(0.05, 0.95, (50, 3))
    linear = hm.to_linear(rgb)
    for lch, wanted in zip(hm.linear_to_lch(linear), linear):
        assert np.allclose(hm.lch_to_linear(*lch), wanted, atol=1e-4)
    red = hm.linear_to_lch(np.array([1.0, 0.0, 0.0]))
    assert red == pytest.approx([0.628, 0.258, 29.23], abs=0.01)  # published OKLCH of sRGB red


def test_families_and_missing_color_are_found():
    mine, target = hm.measure_harmony(_picture(60, 65)), hm.measure_harmony(_picture(265, 35))
    assert mine["scheme"] == "one_family" and target["scheme"] in ("wide", "opposed")
    rows = cg.findings(mine, target)
    missing = next(r for r in rows if r["id"] == "missing")
    assert hm.hue_gap(missing["hue"], 265) < 15 and missing["yours_pct"] < 5
    assert any(r["id"] == "same_tint" for r in rows)
    assert cg.findings(target, target) == []


def test_shader_values_keep_brightness():
    for mood in cg.MOODS:
        plan = cg.build_plan(None, None, mood=mood, base=None)
        assert [r["role"] for r in plan["roles"]] == list(cg.ROLES)
        for role in plan["roles"]:
            assert float(np.array(role["tint_linear"]) @ hm.LUMA) == pytest.approx(1.0, abs=1e-3)
            assert min(role["tint_linear"]) >= 0


def test_surroundings_stay_neighbours_and_the_accent_does_not():
    for hue in range(0, 360, 20):
        roles = {r["role"]: r for r in cg.build_plan(None, None, mood=None, base=(float(hue), 0.1))["roles"]}
        assert hm.hue_gap(roles["shadows"]["hue"], roles["highlights"]["hue"]) <= 61
        assert hm.hue_gap(roles["accent"]["hue"], roles["midtones"]["hue"]) >= 90


def test_preview_moves_color_but_not_luminance():
    mine, target = _picture(60, 65), _picture(265, 35)
    a, b = hm.measure_harmony(mine, keep_accent=True), hm.measure_harmony(target)
    small, valid = canvas(mine, None)
    shown = cg.preview(small, valid, cg.build_plan(a, b, mood=None, base=None), a)
    before, after = hm.to_linear(small) @ hm.LUMA, hm.to_linear(shown) @ hm.LUMA
    assert np.abs(before - after).max() < 2e-3
    new = hm.measure_harmony((shown * 255).round().astype(np.uint8))
    assert hm.hue_distance(new, b) < 0.4 * hm.hue_distance(a, b)


def test_preview_keeps_a_golden_focus_in_a_blue_night():
    mine = _picture(260, 255, accent=85)
    a = hm.measure_harmony(mine, keep_accent=True)
    assert a["accent_area_pct"] > 0.5
    small, valid = canvas(mine, None)
    shown = cg.preview(small, valid, cg.build_plan(a, None, mood="cold", base=None), a)
    assert np.abs(shown[75:95, 45:70] - small[75:95, 45:70]).max() < 0.03


def test_mood_works_around_the_color_the_scene_has():
    a = hm.measure_harmony(_picture(60, 65))
    plan = cg.build_plan(a, None, mood="cold", base=None)
    assert plan["source"] == "image" and hm.hue_gap(plan["roles"][1]["hue"], 62) < 10
    gray = hm.measure_harmony(np.full((180, 320, 3), 120, np.uint8))
    assert gray["scheme"] == "gray" and cg.build_plan(gray, None, mood=None, base=None)["status"] == "insufficient_data"


def test_every_mood_says_study_or_convention_in_both_languages():
    assert set(cg._WHY) == set(cg.MOODS) == set(cg._MOODS)
    for rows in cg._WHY.values():
        assert all(kind in ("study", "convention") and pt and en for kind, pt, en in rows)


def test_cli_writes_guide_and_sheet(tmp_path):
    mine, target = _save(tmp_path / "m.png", _picture(60, 65)), _save(tmp_path / "t.png", _picture(265, 35, size=(400, 180)))
    out = tmp_path / "out"
    code, text = _run([mine, target, "--palette", "--mood", "melancolico", "--out-dir", out])
    assert code == 0, text
    assert "Falta azul" in text and "vec3(" in text and "Cor não garante emoção" in text
    assert (out / "m_color_guide.md").exists() and Image.open(out / "m_color_sheet.png").width > 1000
    data = json.loads(_run([mine, target, "--palette", "--json"])[1])
    assert data["preview"]["distance_after_deg"] < data["preview"]["distance_before_deg"]
    assert _run(["--palette", "--base-color", "#c98a4b", "--lang", "en"])[0] == 0


def test_cli_excluded_area_has_no_say(tmp_path):
    clean = _picture(60, 65)
    marked = clean.copy()
    marked[:40, :100] = (0, 80, 255)
    path = _save(tmp_path / "m.png", marked)
    share = [json.loads(_run([path, "--palette", "--json", *extra])[1])["current"]["families"][0]["share_pct"]
             for extra in ([], ["--exclude-rect", "0,0,32,23"])]
    assert share[1] > 95 > share[0]


@pytest.mark.parametrize("extra", [["--palette"], ["--palette", "--base-color", "#808080"], ["--palette", "--base-color", "azul"],
                                   ["--palette", "--mood", "xyz"], ["--palette", "--mood", "frio", "--summary"], ["--base-color", "#c98a4b"]])
def test_bad_requests_are_errors(extra):
    assert _run(extra)[0] == 1
