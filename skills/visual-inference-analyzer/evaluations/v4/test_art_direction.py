"""Version 5: look analyzer, suggestions, LUT, and the errors a real video exposed (synthetic material)."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
from PIL import Image

from via import art_direction as art
from via.analyzers import look
from via.analyzers.fidelity import evaluate_oversharpening_warnings
from via.cli import main


def _run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(a) for a in argv])
    return code, out.getvalue()


def _scene(seed=3, size=(640, 360)):
    """Blocks of several colors with texture, in 0..1."""
    rng = np.random.default_rng(seed)
    width, height = size
    image = np.full((height, width, 3), 0.35)
    for _ in range(90):
        x, y, w, h = rng.integers(0, width - 40), rng.integers(0, height - 40), *rng.integers(20, 110, 2)
        image[y:y + h, x:x + w] = rng.uniform(0.05, 0.8, 3)
    return np.clip(image + rng.normal(0, 0.015, image.shape), 0, 1)


def _save(path, image):
    Image.fromarray((np.clip(image, 0, 1) * 255).round().astype(np.uint8)).save(path)
    return path


def _u8(image):
    return (np.clip(image, 0, 1) * 255).round().astype(np.uint8)


def test_pure_color_change_is_explained_by_the_grade_and_the_lut():
    a = _scene()
    b = a ** np.array([1.5, 1.3, 1.1])
    change, layers = look.decompose_change(_u8(a), _u8(b))
    assert change["grade_share_pct"] > 80
    cube = look.build_lut(layers)
    result = look.apply_lut(layers["reference"], cube)
    assert np.abs(result - layers["candidate"]).mean() < 0.02
    assert np.allclose(cube[0, 0, 0], 0) and np.allclose(cube[-1, -1, -1], 1)
    assert (np.diff(cube, axis=2)[..., 0] >= -1e-9).all()  # tones never reverse


@pytest.mark.parametrize("saturation", [0.6, 1.4])
def test_a_saturation_change_belongs_to_the_grade_and_reaches_the_lut(saturation):
    a = _scene() * 0.7 + 0.1
    gray = (a @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    change, layers = look.decompose_change(_u8(a), _u8(gray + saturation * (a - gray)))
    assert change["grade_saturation"] == pytest.approx(saturation, abs=0.04)
    assert change["grade_share_pct"] > 85
    assert np.abs(look.apply_lut(layers["reference"], look.build_lut(layers)) - layers["candidate"]).mean() < 0.01


def test_moved_pixels_noise_or_new_light_do_not_invent_a_saturation():
    a = _scene()
    curve = a ** np.array([1.3, 1.1, 1.0])
    noisy = curve + np.random.default_rng(5).normal(0, 0.05, a.shape)
    lit = a * np.linspace(0.5, 1.3, a.shape[1])[None, :, None]
    for b in (curve, np.roll(curve, (3, 4), (0, 1)), noisy, lit):
        assert look.decompose_change(_u8(a), _u8(b))[0]["grade_saturation"] == 1.0


def test_light_by_area_is_not_credited_to_the_grade():
    a = _scene() * 0.7
    gain = np.linspace(0.4, 1.4, a.shape[1])[None, :, None]
    change, _ = look.decompose_change(_u8(a), _u8(a * gain))
    assert change["light_share_pct"] > 40 > change["grade_share_pct"]
    assert change["zone_stops"]["middle_left"] < 0 < change["zone_stops"]["middle_right"]


def test_new_texture_stays_in_what_is_left():
    a = _scene()
    b = a + np.random.default_rng(9).choice([-0.12, 0.12], a.shape[:2])[..., None]
    change, _ = look.decompose_change(_u8(a), _u8(b))
    assert change["remaining_share_pct"] > 70 and change["contrast_ratio"]["fine"] > 1.2


def test_same_picture_and_tiny_picture_are_refused():
    a = _u8(_scene())
    assert look.decompose_change(a, a)[0]["measurable"] is False
    assert look.measure_look(a[:60, :60])["measurable"] is False


def test_excluded_text_does_not_move_the_figures():
    a = _u8(_scene())
    marked = a.copy()
    marked[20:80, 200:420] = 255
    mask = np.zeros(a.shape[:2], bool)
    mask[20:80, 200:420] = True
    first, second = (look.measure_look(x, exclude_mask=mask) for x in (a, marked))
    for key in ("key", "black_floor", "light_range_stops", "chroma_mean", "contrast_medium"):
        assert first[key] == pytest.approx(second[key], rel=0.02)


def test_moods_need_their_essential_trait():
    dark = {"key": "low", "temperature": "cool", "light": "medium", "saturation": "medium", "blacks": "normal"}
    assert [m["mood"] for m in art.mood_cues(dark)] == ["cold"]
    assert art.parse_mood("Sombrio") == "somber"
    with pytest.raises(Exception, match="--mood"):
        art.parse_mood("legal")


def _reading(image, **options):
    return art.build(look.measure_look(_u8(image)), None, mood=options.get("mood"), subject=options.get("subject"))


def test_every_suggestion_is_complete_and_motion_is_only_an_idea():
    result = _reading(_scene() * 0.25, mood="somber")
    assert result["suggestions"]
    for entry in art.CATALOG:
        for field in ("title", "how", "expect", "check", "risk"):
            assert len(entry[field]) == 2 and all(entry[field]), (entry["id"], field)
    for row in result["suggestions"]:
        assert row["basis"] in ("measured", "option") and all(row["why"])
        if row["kind"] == "animation":
            assert row["basis"] == "option"
    assert result["mood_fit"]["supports"]


def test_small_change_gives_no_difference_based_suggestion():
    a = _scene()
    change, _ = look.decompose_change(_u8(a), _u8(a * 0.985))
    assert change["measurable"] and change["change_e76"] < art.MIN_CHANGE_E76
    result = art.build(look.measure_look(_u8(a)), change, mood=None, subject=None)
    assert result["change_note"] == "too_small" and all(r["basis"] != "difference" for r in result["suggestions"])


def test_subject_that_merges_with_background_gets_rim_light():
    image = np.full((360, 640, 3), 0.4) + np.random.default_rng(1).normal(0, 0.02, (360, 640, 3))
    box = (40, 30, 20, 40)
    hidden = look.measure_subject(_u8(image), box)
    image[108:252, 256:384] = 0.85
    clear = look.measure_subject(_u8(image), box)
    ids = [[r["id"] for r in _reading(image, subject=s)["suggestions"]] for s in (hidden, clear)]
    assert "LIGHT-RIM" in ids[0] and "LIGHT-RIM" not in ids[1]


def test_cli_pair_writes_text_maps_lut_and_report(tmp_path):
    a = _scene()
    b = a ** 1.6
    pa, pb = _save(tmp_path / "a.png", a), _save(tmp_path / "b.png", b)
    out = tmp_path / "out"
    out.mkdir()
    code, text = _run([pa, pb, "--suggest", "--mood", "frio", "--analyzers", "look", "--out-dir", out, "--maps",
                       "value_study,look_layers", "--export-lut", out / "s.cube", "--report", out / "r.json"])
    assert code == 0, text
    assert "Comportamento esperado" in text and "correção de cor (LUT)" in text
    assert (out / "suggestions.md").read_text(encoding="utf-8").strip() == text.strip()
    assert len(list(out.glob("*look_layers.png"))) == 1 and len(list(out.glob("*value_study.png"))) == 2
    lines = [x for x in (out / "s.cube").read_text().splitlines() if x and x[0].isdigit()]
    assert len(lines) == look.GRADE_NODES ** 3
    report = json.loads((out / "r.json").read_text())
    assert any(m["id"] == "img2:look_change.grade_share_pct" for m in report["measurements"])


def test_other_scene_is_refused_even_when_the_camera_is_vouched(tmp_path):
    pa, pb = _save(tmp_path / "a.png", _scene(3)), _save(tmp_path / "b.png", _scene(44))
    lut = tmp_path / "x.cube"
    code, text = _run([pa, pb, "--suggest", "--same-camera", "--analyzers", "look", "--export-lut", lut])
    assert code == 0 and "não foram comparados" in text and "LUT not written" in text and not lut.exists()


@pytest.mark.parametrize("extra", [["--mood", "frio"], ["--subject", "1,1,5,5"], ["--suggest", "--summary"],
                                   ["--suggest", "--subject", "90,0,20,10"], ["--suggest", "--mood", "xyz"],
                                   ["--export-lut", "x.cube"]])
def test_options_that_would_be_ignored_are_errors(tmp_path, extra):
    assert _run([_save(tmp_path / "a.png", _scene()), *extra])[0] == 1


# Errors found with a real video (Dark Souls III, version toggled on and off)


def _metrics(overshoot, points=None, verdict="comparable"):
    return {
        "native_resolution": {"width": 720, "height": 1276}, "weighted_detail_macro_pct": {"Ultra / Alto": 10.0},
        "oversharpening": {"risk_level_en": "Moderate", "overshoot_edge_pct": overshoot},
        "relative_inference_pct": points, "pixel_diff_vs_ref": {"comparability": {"verdict": verdict}},
    }


@pytest.mark.parametrize("after, verdict, expected", [
    (7.30, "comparable", False),  # the real case: 6.98 to 7.30, inside the variation of one version
    (6.0, "comparable", False),
    (12.0, "comparable", True),
    (12.0, "not_matched", False),
    (12.0, "insufficient_data", True),
])
def test_inflation_needs_a_halo_that_really_rose(after, verdict, expected):
    assert evaluate_oversharpening_warnings(_metrics(6.98), _metrics(after, 101.6, verdict), 1)[0] is expected


def test_partly_read_sequence_says_so(tmp_path):
    folder = tmp_path / "f"
    folder.mkdir()
    for index in range(8):
        _save(folder / f"{index:02d}.png", _scene(3, (160, 120)))
    base = ["--frames", folder, "--motion"]
    part = json.loads(_run([*base, "--video-max-frames", "4", "--summary"])[1])
    assert part["coverage"] == {"analyzed_frames": 4, "total_frames": 8}
    answer = json.loads(_run([*base, "--video-max-frames", "4", "--answer"])[1])
    assert any("Only 4 of 8" in line for line in answer["answer_contract"]["must_mention"])
    whole = json.loads(_run([*base, "--video-max-frames", "8", "--answer"])[1])
    assert not any("Only " in line and "frames were analyzed" in line for line in whole["answer_contract"]["must_mention"])


def test_folders_vouch_per_scene_and_show_severity_changes(tmp_path):
    for name, second in (("um", _scene(3) ** 1.4), ("dois", _scene(50))):
        for side, image in (("a", _scene(3)), ("b", second)):
            (tmp_path / side).mkdir(exist_ok=True)
            _save(tmp_path / side / f"{name}.png", image)
    argv = ["--compare-dirs", tmp_path / "a", tmp_path / "b"]
    rows = {r["scene"]: r for r in json.loads(_run([*argv, "--same-camera-only", "um", "--json"])[1])["scenes"]}
    assert rows["um"]["camera_vouched"] and not rows["dois"]["camera_vouched"] and not rows["dois"]["deltas_shown"]
    assert "FID-COMPARABILITY" in rows["dois"]["pair_notes"] and "FID-COMPARABILITY" not in rows["dois"]["new_alerts"]
    assert "Confira se é o mesmo instante" in _run([*argv, "--same-camera"])[1]
    assert _run([*argv, "--same-camera-only", "nada"])[0] == 1
    from via.batch import scene_row

    def report(level):
        return {"diagnostics": [{"id": "img1:SHP-HALO", "severity": level}]}
    assert scene_row("x", report("P1"), "img1", report("P0"), "img1", None, False)["changed_alerts"] == {"SHP-HALO": ["P1", "P0"]}
