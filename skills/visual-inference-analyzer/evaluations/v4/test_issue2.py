"""Repository issue 2: comparing versions of a game or shader (synthetic material only)."""

from __future__ import annotations

import contextlib
import io
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from via.cli import main
from via.environment import load_environment


def _run(argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main([str(a) for a in argv])
    return code, out.getvalue()


def _shot(path, seed, gain=(1.0, 1.0, 1.0)):
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (640, 360), (90, 120, 160))
    draw = ImageDraw.Draw(image)
    for _ in range(60):
        x, y = rng.integers(0, 580), rng.integers(0, 300)
        w, h = rng.integers(20, 70, 2)
        draw.rectangle([int(x), int(y), int(x + w), int(y + h)], fill=tuple(int(v) for v in rng.integers(20, 220, 3)))
    array = np.asarray(image, float) * gain
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(path)
    return path


def _report(tmp_path, extra):
    a, b = _shot(tmp_path / "a.png", 1), _shot(tmp_path / "b.png", 2, (1.2, 1.0, 0.8))
    target = tmp_path / "r.json"
    code, text = _run([a, b, "--analyzers", "all,tone,chroma,ssim,vignette", "--report", target, "--summary", *extra])
    assert code == 0, text
    report = json.loads(target.read_text())
    return report, {m["id"]: m["value"] for m in report["measurements"]}, json.loads(text)


def test_same_camera_releases_whole_frame_figures_only(tmp_path):
    without, values, _ = _report(tmp_path, [])
    assert without["comparisons"][0]["comparability"]["verdict"] == "not_matched"
    assert values.get("img2:tone.median_delta") is None
    declared, values, _ = _report(tmp_path, ["--same-camera"])
    assert declared["comparisons"][0]["same_camera_declared"] is True
    assert values["img2:tone.median_delta"] is not None
    assert values["img2:chroma.saturation_delta"] is not None
    assert values.get("img2:chroma.delta_e76_mean") is None
    assert values.get("img2:ssim.luma_mean") is None
    code, text = _run(["--from-report", tmp_path / "r.json", "--verify", "lighting_change,detail_loss"])
    assert code == 0, text
    claims = {c["claim"]: c for c in json.loads(text)["claims"]}
    assert claims["lighting_change"]["status"] == "evidence_available"
    assert any("Same camera was declared" in c for c in claims["lighting_change"]["caveats"])
    assert claims["detail_loss"]["status"] == "blocked"


def test_summary_carries_values(tmp_path):
    _, _, summary = _report(tmp_path, [])
    assert "crushed_blacks_pct" in summary["key_measurements"]["img1"]
    assert "mean_saturation" in summary["key_measurements"]["img2"]


@pytest.mark.parametrize("scene,severity", [("night", "P2"), ("day", None)])
def test_scene_lowers_only_expected_alerts(tmp_path, scene, severity):
    flat = tmp_path / "flat.png"
    Image.new("RGB", (320, 180), (80, 82, 85)).save(flat)
    plain = json.loads(_run([flat, "--no-overlay", "--json"])[1])["results"][0]
    declared = json.loads(_run([flat, "--no-overlay", "--json", "--scene", scene])[1])["results"][0]
    before = {d["id"]: d["severity"] for d in plain["diagnostics"]["probable_diagnoses"]}
    after = {d["id"]: d["severity"] for d in declared["diagnostics"]["probable_diagnoses"]}
    assert set(before) == set(after)
    assert after["PHO-FLAT"] == (severity or before["PHO-FLAT"])


def test_cold_sunset_is_flagged(tmp_path):
    cold = _shot(tmp_path / "c.png", 3, (0.5, 0.8, 1.3))
    found = json.loads(_run([cold, "--no-overlay", "--json", "--scene", "sunset"])[1])["results"][0]
    assert "SCN-SUNSET-COOL" in {d["id"] for d in found["diagnostics"]["probable_diagnoses"]}


def test_unknown_scene_is_an_error(tmp_path):
    code, text = _run([_shot(tmp_path / "a.png", 1), "--scene", "lava"])
    assert code == 1 and "--scene must be one of" in text


def test_vignette_darker_corners(tmp_path):
    y, x = np.mgrid[0:360, 0:640]
    falloff = 1.0 - 0.6 * (((x - 320) / 320) ** 2 + ((y - 180) / 180) ** 2) / 2
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    base = np.asarray(_shot(a, 1) and Image.open(a), float)
    Image.fromarray((base * falloff[..., None]).astype(np.uint8)).save(b)
    results = json.loads(_run([a, b, "--analyzers", "vignette", "--same-camera", "--no-overlay", "--json"])[1])["results"]
    assert results[1]["vignette"]["ratio_delta"] < -0.2


def test_halo_in_dense_texture_is_lowered_only_when_declared(tmp_path):
    rng = np.random.default_rng(5)
    image = Image.new("L", (640, 360), 185)
    draw = ImageDraw.Draw(image)
    for _ in range(2600):
        x, y = int(rng.integers(0, 630)), int(rng.integers(0, 350))
        w, h = (int(v) for v in rng.integers(5, 12, 2))
        draw.ellipse([x, y, x + w, y + h], fill=int(rng.integers(55, 110)))
    path = tmp_path / "h.png"
    image.filter(ImageFilter.GaussianBlur(0.6)).filter(ImageFilter.UnsharpMask(1.5, 150, 0)).convert("RGB").save(path)
    severity = {}
    for flag in ((), ("--foliage",)):
        item = json.loads(_run([path, "--no-overlay", "--json", *flag])[1])["results"][0]
        severity[bool(flag)] = {d["id"]: d["severity"] for d in item["diagnostics"]["probable_diagnoses"]}["SHP-HALO"]
    assert severity[False] in ("P0", "P1") and severity[True] == "P2"


def _folders(tmp_path):
    for name, seed in (("day", 1), ("cave", 2)):
        _shot(tmp_path / "old" / f"{name}.png", seed)
        _shot(tmp_path / "new" / f"{name}.png", seed, (0.8, 0.8, 0.8))
    _shot(tmp_path / "old" / "extra.png", 4)
    passes = tmp_path / "passes.json"
    passes.write_text(json.dumps({"reference": {"shadows": 1.5, "water": 1.0}, "candidate": {"shadows": 2.4}}))
    return tmp_path / "old", tmp_path / "new", passes


def test_compare_dirs_table_and_passes(tmp_path):
    old, new, passes = _folders(tmp_path)
    out = tmp_path / "out"
    code, text = _run(["--compare-dirs", old, new, "--gpu-passes", passes, "--out-dir", out, "--auto-regions"])
    assert code == 0, text
    result = json.loads((out / "compare.json").read_text())
    assert [r["scene"] for r in result["scenes"]] == ["cave", "day"]
    assert result["only_before"] == ["extra"] and not result["errors"]
    assert result["scenes"][0]["metrics"]["tone.median_delta"]["delta"] < 0
    overall = result["gpu_passes"]["overall"]
    assert overall["common_total_delta_ms"] == pytest.approx(0.9)
    assert overall["only_on_one_side"] == ["water"]
    assert "Tempo de GPU informado" in (out / "compare.md").read_text()
    code, text = _run(["--diff-reports", out / "day" / "report.json", out / "cave" / "report.json", "--json"])
    assert code == 0, text  # images are matched by position
    assert len(json.loads(text)["scenes"]) == 2


def test_compare_dirs_withholds_differences_of_unmatched_shots(tmp_path):
    _shot(tmp_path / "old" / "x.png", 1)
    _shot(tmp_path / "new" / "x.png", 2)
    for flag, shown in (([], False), (["--same-camera"], True)):
        code, text = _run(["--compare-dirs", tmp_path / "old", tmp_path / "new", "--json", *flag])
        assert code == 0, text
        row = json.loads(text)["scenes"][0]
        assert row["comparability"] == "not_matched" and row["deltas_shown"] is shown
        assert (row["metrics"]["photometric.mean_saturation"]["delta"] is not None) is shown


def test_diff_reports(tmp_path):
    reports = []
    for index, gain in enumerate(((1, 1, 1), (0.7, 0.7, 0.7))):
        shot, target = _shot(tmp_path / f"{index}.png", 1, gain), tmp_path / f"{index}.json"
        assert _run([shot, "--report", target, "--summary"])[0] == 0
        reports.append(target)
    code, text = _run(["--diff-reports", *reports, "--json"])
    assert code == 0, text
    assert json.loads(text)["scenes"][0]["metrics"]["photometric.mean_saturation"]["after"] is not None


@pytest.mark.parametrize("argv", [["--same-camera"], ["--auto-regions"], ["--gpu-passes", "p.json"]])
def test_options_that_would_be_ignored_are_errors(tmp_path, argv):
    assert _run([_shot(tmp_path / "a.png", 1), *argv])[0] == 1


def test_bad_pass_file_is_an_error(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"reference": {"a": -1}, "candidate": {"a": 1}}))
    old, new, _ = _folders(tmp_path)
    assert _run(["--compare-dirs", old, new, "--gpu-passes", bad])[0] == 1


def test_capture_checklist_fields(tmp_path):
    paths = []
    for index, wet in enumerate((1.0, 0.0)):
        path = tmp_path / f"{index}.json"
        path.write_text(json.dumps({"ground_wetness": wet, "time_of_day": 6000, "game_vignette": True}))
        paths.append(path)
    result = load_environment(paths, 2)
    assert result["comparisons"][0]["changed"] == {"ground_wetness": [1.0, 0.0]}
    assert not result["ignored_fields"]


def test_auto_regions_skip_images_of_different_shape(tmp_path):
    _shot(tmp_path / "old" / "x.png", 1)
    (tmp_path / "new").mkdir()
    Image.open(tmp_path / "old" / "x.png").crop((0, 0, 640, 300)).save(tmp_path / "new" / "x.png")
    code, text = _run(["--compare-dirs", tmp_path / "old", tmp_path / "new", "--auto-regions", "--json"])
    result = json.loads(text)
    assert code == 0 and not result["errors"], text
    assert result["scenes"][0]["regions_note"] == "different aspect ratios"
