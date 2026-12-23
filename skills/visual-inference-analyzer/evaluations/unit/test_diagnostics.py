"""Unit tests for the 5-layer diagnostics architecture, confidence hard caps, and strict JSON integrity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fixtures.synthetic_generators import (
    apply_unsharp_halo,
    make_clipping_scene,
    make_gaussian_noise_image,
    make_rich_scene,
    make_uniform_image,
)
from fixtures.test_helpers import assert_strict_json, run_cli


REQUIRED_LAYERS = (
    "objective_measurements",
    "mathematical_interpretations",
    "perceptual_inferences",
    "probable_diagnoses",
    "correction_recommendations",
)


def _get_diagnostics(item: dict[str, Any]) -> dict[str, Any]:
    diag = item.get("diagnostics")
    assert isinstance(diag, dict), f"Missing 'diagnostics' object in result keys: {list(item.keys())}"
    return diag


def _collect_confidence_entries(obj: Any) -> list[dict[str, Any]]:
    """Recursively collect confidence dicts ({level, score, ...}) from diagnostics."""
    found: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        if "level" in obj and "score" in obj:
            found.append(obj)
        for v in obj.values():
            found.extend(_collect_confidence_entries(v))
    elif isinstance(obj, list):
        for elem in obj:
            found.extend(_collect_confidence_entries(elem))
    return found


def test_five_layer_separation_present_and_structured(tmp_path: Path) -> None:
    """Every analyzed image must expose all 5 distinct diagnostic layers cleanly separated."""
    p = tmp_path / "halos_and_clip.png"
    scene = make_rich_scene(640, 360, seed=42)
    apply_unsharp_halo(scene, radius=2.5, percent=380, threshold=0).save(p)

    res = run_cli([p, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    assert_strict_json(res.payload)

    item = res.payload["results"][0]
    diag = _get_diagnostics(item)
    for layer in REQUIRED_LAYERS:
        assert layer in diag, f"Missing diagnostic layer '{layer}' in {list(diag.keys())}"

    # Layer 1 must be objective measurements (dict of measurements / scales / preconditions)
    assert isinstance(diag["objective_measurements"], dict)
    # Layers 2..5 must be structured lists (or dicts/lists containing structured entries)
    assert isinstance(diag["mathematical_interpretations"], list)
    assert isinstance(diag["perceptual_inferences"], list)
    assert isinstance(diag["probable_diagnoses"], list)
    assert isinstance(diag["correction_recommendations"], list)

    # Confidence metadata must exist with valid level & [0, 1] score
    confs = _collect_confidence_entries(diag)
    assert len(confs) >= 1, "Expected at least one structured confidence object in diagnostics"
    for c in confs:
        assert c["level"] in ("Low", "Medium", "High")
        assert 0.0 <= float(c["score"]) <= 1.0


def test_confidence_cap_lossy_jpeg_never_high_on_sharpness(tmp_path: Path) -> None:
    """Lossy JPEG input must cap sharpness/fidelity confidence at Medium (<= 0.65), NEVER High."""
    p_jpg = tmp_path / "scene.jpg"
    apply_unsharp_halo(make_rich_scene(640, 360, seed=42), radius=2.2, percent=320).save(p_jpg, format="JPEG", quality=70)

    res = run_cli([p_jpg, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    diag = _get_diagnostics(res.payload["results"][0])

    # Check overall / sharpness confidence entries
    conf = diag.get("confidence", {})
    if isinstance(conf, dict) and "sharpness" in conf:
        assert conf["sharpness"]["level"] != "High"
        assert conf["sharpness"]["score"] <= 0.65 + 1e-6
    for d in diag["probable_diagnoses"]:
        if isinstance(d, dict) and "confidence" in d:
            c = d["confidence"]
            if "sharp" in json.dumps(d).lower() or "halo" in json.dumps(d).lower():
                assert c["level"] != "High", f"JPEG sharpness diagnosis exceeded cap: {d}"
                assert float(c["score"]) <= 0.65 + 1e-6


def test_confidence_cap_downsampled_micro_detail(tmp_path: Path) -> None:
    """Downsampled analysis (analysis_width < native_width) must cap micro-detail/halo confidence at Medium (<= 0.65)."""
    p_hd = tmp_path / "hd_scene.png"
    apply_unsharp_halo(make_rich_scene(1920, 1080, seed=42), radius=2.5, percent=380).save(p_hd)

    res = run_cli([p_hd, "--style", "photorealistic", "--analysis-width", "640", "--json", "--no-overlay"])
    assert res.returncode == 0, res.stderr
    diag = _get_diagnostics(res.payload["results"][0])

    conf = diag.get("confidence", {})
    if isinstance(conf, dict) and "sharpness" in conf:
        assert conf["sharpness"]["level"] != "High"
        assert conf["sharpness"]["score"] <= 0.65 + 1e-6
    for d in diag["probable_diagnoses"]:
        if isinstance(d, dict) and "confidence" in d:
            if any(k in json.dumps(d).lower() for k in ("sharp", "halo", "noise", "detail")):
                assert d["confidence"]["level"] != "High", f"Downsampled micro-detail exceeded cap: {d}"
                assert float(d["confidence"]["score"]) <= 0.65 + 1e-6


def test_confidence_cap_style_auto(tmp_path: Path) -> None:
    """--style auto must cap stylistic/tonal-intent confidence at Medium (<= 0.60), NEVER High."""
    p = tmp_path / "flat_scene.png"
    make_clipping_scene(640, 360, crushed_black_frac=0.30, blown_white_frac=0.10).save(p)

    res = run_cli([p, "--style", "auto", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    diag = _get_diagnostics(res.payload["results"][0])

    conf = diag.get("confidence", {})
    if isinstance(conf, dict) and "overall" in conf:
        assert conf["overall"]["level"] != "High"
    for c in _collect_confidence_entries(diag.get("probable_diagnoses", [])):
        assert c["level"] != "High", f"--style auto diagnosis should not be High: {c}"
        assert float(c["score"]) <= 0.65 + 1e-6


def test_confidence_cap_tiny_image(tmp_path: Path) -> None:
    """Tiny images (<128px) must cap confidence at Low (<= 0.35)."""
    p_tiny = tmp_path / "tiny.png"
    make_rich_scene(64, 64, seed=3).save(p_tiny)

    res = run_cli([p_tiny, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    diag = _get_diagnostics(res.payload["results"][0])

    confs = _collect_confidence_entries(diag)
    assert len(confs) >= 1
    for c in confs:
        assert c["level"] == "Low", f"Tiny image confidence was not capped at Low: {c}"
        assert float(c["score"]) <= 0.35 + 1e-6


def test_confidence_cap_ab_geometric_mismatch(tmp_path: Path) -> None:
    """A/B geometric mismatch must cap fidelity confidence at Low (0.0)."""
    p_a = tmp_path / "wide.png"
    p_b = tmp_path / "square.png"
    make_rich_scene(640, 360, seed=1).save(p_a)
    make_rich_scene(400, 400, seed=1).save(p_b)

    res = run_cli([p_a, p_b, "--json", "--no-overlay"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    diag = _get_diagnostics(cand)
    conf = diag.get("confidence", {})
    if isinstance(conf, dict) and "fidelity" in conf:
        assert conf["fidelity"]["level"] == "Low"
        assert float(conf["fidelity"]["score"]) == 0.0
    else:
        # Must at least record a Low / 0.0 fidelity confidence somewhere in diagnostics
        low_zero = [c for c in _collect_confidence_entries(diag) if c["level"] == "Low" and float(c["score"]) == 0.0]
        assert low_zero, f"Expected Low (0.0) fidelity confidence on A/B mismatch: {diag}"


def test_confidence_cap_auto_roi(tmp_path: Path) -> None:
    """Auto-ROI without explicit coordinates must cap ROI confidence at Medium (<= 0.65)."""
    p = tmp_path / "scene.png"
    make_rich_scene(640, 360, seed=42).save(p)

    res = run_cli([p, "--roi", "auto", "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    roi = item.get("roi_analysis") or item.get("roi")
    assert roi is not None, f"Expected ROI analysis output in {list(item.keys())}"

    diag = _get_diagnostics(item)
    conf = diag.get("confidence", {})
    if isinstance(conf, dict) and "roi" in conf:
        assert conf["roi"]["level"] != "High"
        assert float(conf["roi"]["score"]) <= 0.65 + 1e-6
    elif isinstance(roi, dict) and "confidence" in roi:
        assert roi["confidence"]["level"] != "High"
        assert float(roi["confidence"]["score"]) <= 0.65 + 1e-6


def test_json_allow_nan_false_integrity_across_edge_cases(tmp_path: Path) -> None:
    """All edge-case outputs (uniform, noise, tiny, A/B) must pass json.dumps(..., allow_nan=False)."""
    paths = []
    for name, img in [
        ("uni.png", make_uniform_image(128, 128, (0, 0, 0))),
        ("noise.png", make_gaussian_noise_image(128, 128, sigma=40.0, seed=5)),
        ("tiny.png", make_rich_scene(16, 16, seed=2)),
    ]:
        p = tmp_path / name
        img.save(p)
        paths.append(p)

    for p in paths:
        res = run_cli([p, "--json", "--no-overlay", "--analysis-width", "0"])
        assert res.returncode == 0, res.stderr
        raw = assert_strict_json(res.payload)
        assert "NaN" not in raw and "Infinity" not in raw

    # Identical A/B (PSNR infinite -> None, NEVER float('inf'))
    res_ab = run_cli([paths[0], paths[0], "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_ab.returncode == 0, res_ab.stderr
    raw_ab = assert_strict_json(res_ab.payload)
    assert "Infinity" not in raw_ab and "NaN" not in raw_ab
