"""v3: known-value maths, input quality, comparability, evidence, temporal and environment."""

from __future__ import annotations

import io
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from via.analyzers import gaussian_blur  # noqa: E402
from via.analyzers.comparability import assess_comparability, region_differences  # noqa: E402
from via.analyzers.fidelity import compute_pixel_diff  # noqa: E402
from via.analyzers.spatial import _compute_gini  # noqa: E402
from via.evidence import reliability_for  # noqa: E402
from via.input_quality import BLOCK_GRID_THRESHOLD, block_grid_ratio, high_frequency_ratio  # noqa: E402

CLI = str(SCRIPTS / "analyze_visual_inference.py")


def _scene(seed: int = 1, h: int = 384, w: int = 512, sigma: float = 0.8) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = gaussian_blur(rng.random((h, w)).astype(np.float32), 12.0)
    fine = gaussian_blur(rng.random((h, w)).astype(np.float32), sigma)
    mix = (base - base.min()) / np.ptp(base) * 0.6 + (fine - fine.min()) / np.ptp(fine) * 0.4
    return np.clip(mix, 0.0, 1.0).astype(np.float32)


def _save(path: Path, gray: np.ndarray) -> Path:
    Image.fromarray((np.clip(gray, 0, 1) * 255).round().astype(np.uint8)).convert("RGB").save(path)
    return path


def _run(*args: object) -> dict:
    proc = subprocess.run([sys.executable, CLI, *map(str, args)], capture_output=True, text=True, timeout=300)
    payload = json.loads(proc.stdout)
    payload["_rc"] = proc.returncode
    return payload


# ---- known values -----------------------------------------------------------
def test_mae_psnr_ssim_known_values() -> None:
    ref = np.full((64, 64, 3), 100, np.uint8)
    cand = np.full((64, 64, 3), 110, np.uint8)
    luma = lambda a: a[:, :, 0].astype(np.float32) / 255.0  # noqa: E731
    diff, _ = compute_pixel_diff(ref, cand, ref_luma=luma(ref), cand_luma=luma(cand), compute_ssim=True)
    assert diff["mae_0_255"] == pytest.approx(10.0, abs=0.01)
    assert diff["psnr_db"] == pytest.approx(10 * math.log10(255**2 / 100), abs=0.01)
    same, _ = compute_pixel_diff(ref, ref, ref_luma=luma(ref), cand_luma=luma(ref), compute_ssim=True)
    assert same["psnr_infinite"] is True
    assert same["ssim_lite"] == pytest.approx(1.0, abs=1e-4)


def test_entropy_clipping_contrast_known_values(tmp_path: Path) -> None:
    half = np.zeros((128, 128), np.float32)
    half[:, 64:] = 1.0
    ramp = np.tile(np.arange(256, dtype=np.float32) / 255.0, (64, 1))
    two = _run(_save(tmp_path / "half.png", half), "--json")["results"][0]["tonal_and_light"]
    assert two["entropy_bits"] == pytest.approx(1.0, abs=0.01)
    assert two["crushed_blacks_pct"] == pytest.approx(50.0, abs=0.1)
    assert two["blown_highlights_pct"] == pytest.approx(50.0, abs=0.1)
    assert two["effective_contrast_p95_p05"] == pytest.approx(1.0, abs=0.01)
    full = _run(_save(tmp_path / "ramp.png", ramp), "--json")["results"][0]["tonal_and_light"]
    assert full["entropy_bits"] == pytest.approx(8.0, abs=0.01)


def test_gini_known_values() -> None:
    assert _compute_gini(np.array([3.0, 3.0, 3.0, 3.0])) == 0.0
    assert _compute_gini(np.array([0.0, 0.0, 0.0, 4.0])) == pytest.approx(0.75, abs=1e-4)


def test_identical_uniform_pair_is_comparable() -> None:
    flat = np.full((64, 64), 0.5, np.float32)
    assert assess_comparability(flat, flat.copy())["verdict"] == "comparable"


def test_tiny_image_report_is_insufficient(tmp_path: Path) -> None:
    out = tmp_path / "r.json"
    _run(_save(tmp_path / "one.png", np.zeros((1, 1), np.float32)), "--report", out, "--json")
    report = json.loads(out.read_text())
    assert report["data_status"] == "insufficient_data"
    assert all(d["status"] == "insufficient_data" for d in report["diagnostics"])


# ---- input quality ----------------------------------------------------------
def test_block_grid_detects_jpeg_saved_as_png() -> None:
    img = Image.fromarray((_scene(2) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=40)
    jpeg = np.asarray(Image.open(buf).convert("L"), np.float32)
    assert block_grid_ratio(jpeg) >= BLOCK_GRID_THRESHOLD
    assert block_grid_ratio(np.asarray(img, np.float32)) < BLOCK_GRID_THRESHOLD
    assert block_grid_ratio(np.zeros((128, 128), np.float32)) is None


def test_high_frequency_ratio_drops_when_upscaled() -> None:
    img = Image.fromarray((_scene(3, sigma=0.5) * 255).astype(np.uint8))
    up = img.resize((256, 192), Image.LANCZOS).resize(img.size, Image.BICUBIC)
    assert high_frequency_ratio(np.asarray(up, np.float32)) < 0.5 * high_frequency_ratio(np.asarray(img, np.float32))


def test_reliability_limits() -> None:
    assert reliability_for("sharpness", {"small_image": True}, None)["level"] == "insufficient"
    assert reliability_for("banding", {"suspected_prior_compression": True}, None)["level"] == "reduced"
    assert reliability_for("fidelity", {}, {"per_pixel_metrics_reliable": False, "verdict": "not_matched"})["level"] == "insufficient"
    assert reliability_for("tone", {"lossy_compression": True}, None)["level"] == "normal"


# ---- comparability ----------------------------------------------------------
def test_comparability_verdicts() -> None:
    a = _scene(4)
    assert assess_comparability(a, a)["verdict"] == "comparable"
    assert assess_comparability(a, a**2)["verdict"] == "comparable"
    zoom = np.asarray(
        Image.fromarray((a * 255).astype(np.uint8)).crop((15, 11, 497, 373)).resize((512, 384), Image.BICUBIC), np.float32
    ) / 255.0
    z = assess_comparability(a, zoom)
    assert z["per_pixel_metrics_reliable"] is False
    assert z["verdict"] in ("not_pixel_comparable", "not_matched")
    other = assess_comparability(a, _scene(99))
    assert other["verdict"] == "not_matched"
    assert assess_comparability(np.full((384, 512), 0.5, np.float32), np.full((384, 512), 0.6, np.float32))["verdict"] == "insufficient_data"


def test_region_differences_points_to_the_changed_tile() -> None:
    a = _scene(5)
    b = a.copy()
    b[256:, 384:] = gaussian_blur(b[256:, 384:], 3.0)
    top = region_differences(a, b)[0]
    assert top["region"] == "bottom far-right"
    assert top["edge_energy_retention_pct"] < 80


# ---- evidence report --------------------------------------------------------
def _all_ids(report: dict) -> set[str]:
    return {m["id"] for m in report["measurements"]}


@pytest.mark.parametrize("case", ["plain", "blurred", "dark", "pair", "other_scene"])
def test_every_conclusion_points_to_a_measurement(tmp_path: Path, case: str) -> None:
    a = _scene(6)
    images = [_save(tmp_path / "a.png", a)]
    if case == "blurred":
        images = [_save(tmp_path / "b.png", gaussian_blur(a, 3.0))]
    elif case == "dark":
        images = [_save(tmp_path / "d.png", a * 0.08)]
    elif case == "pair":
        images.append(_save(tmp_path / "p.png", gaussian_blur(a, 1.5)))
    elif case == "other_scene":
        images.append(_save(tmp_path / "o.png", _scene(77)))
    out = tmp_path / "report.json"
    _run(*images, "--report", out, "--json")
    report = json.loads(out.read_text())
    ids = _all_ids(report)
    assert report["schema_version"] == "3.0"
    assert report["unresolved_evidence"] == []
    for key in ("interpretations", "inferences", "diagnostics", "recommendations"):
        for entry in report[key]:
            assert entry["evidence"], (key, entry)
            assert set(entry["evidence"]) <= ids, (key, entry)
    for m in report["measurements"]:
        assert m["level"] == "L1" and m["method"] and m["unit"] and m["reliability"]["level"]
    assert report["confidence"] == {**report["confidence"], "value": None, "type": "heuristic"}
    if case == "other_scene":
        assert report["comparisons"][0]["comparability"]["verdict"] == "not_matched"
        assert any(d["id"].endswith("FID-COMPARABILITY") for d in report["diagnostics"])
        assert all(m["reliability"]["level"] == "insufficient" for m in report["measurements"] if m["id"] == "img2:fidelity.ssim_lite")


def test_report_id_is_deterministic_and_queries_are_small(tmp_path: Path) -> None:
    img = _save(tmp_path / "a.png", _scene(8))
    first, second = _run(img, "--summary"), _run(img, "--summary")
    assert first["analysis_id"] == second["analysis_id"]
    q = _run(img, "--query", "sharpness.blur_score")
    assert [m["id"] for m in q["measurements"]] == ["img1:sharpness.blur_score"]
    assert len(json.dumps(first)) < 6000


def test_fps_only_report_links_its_evidence(tmp_path: Path) -> None:
    csv = tmp_path / "ft.csv"
    csv.write_text("frametime_ms\n" + "16.667\n" * 500 + "80\n" * 20)
    out = tmp_path / "r.json"
    _run("--fps-csv", csv, "--report", out, "--json")
    report = json.loads(out.read_text())
    assert report["unresolved_evidence"] == []
    assert report["diagnostics"] and all(d["evidence"] for d in report["diagnostics"])


# ---- temporal ---------------------------------------------------------------
def test_temporal_detects_alternating_patch(tmp_path: Path) -> None:
    a = _scene(9)
    for name, frames in (("flicker", [0, 1, 0, 1]), ("steady", [0, 0, 0, 0])):
        folder = tmp_path / name
        folder.mkdir()
        for i, on in enumerate(frames):
            frame = a.copy()
            if on:
                frame[100:164, 100:164] = np.clip(frame[100:164, 100:164] + 0.3, 0, 1)
            _save(folder / f"f{i}.png", frame)
    flicker = _run("--frames", tmp_path / "flicker")["temporal"]
    steady = _run("--frames", tmp_path / "steady")["temporal"]
    assert flicker["experimental"] is True
    assert flicker["mean_flicker_pct"] > 1.0
    assert steady["mean_flicker_pct"] == 0.0


def test_temporal_needs_three_frames_and_valid_timestamps(tmp_path: Path) -> None:
    folder = tmp_path / "f"
    folder.mkdir()
    for i in range(2):
        _save(folder / f"f{i}.png", _scene(10))
    assert _run("--frames", folder)["temporal"]["status"] == "insufficient_data"
    _save(folder / "f2.png", _scene(10))
    bad = tmp_path / "t.csv"
    bad.write_text("timestamp_ms\n0\n0\n5\n")
    out = _run("--frames", folder, "--timestamps", bad)
    assert out["_rc"] == 1 and out["error"]["code"] == "bad_timestamps"


# ---- environment and maps ---------------------------------------------------
def test_capture_environment_flags_several_changes(tmp_path: Path) -> None:
    img = _save(tmp_path / "a.png", _scene(11))
    (tmp_path / "1.json").write_text(json.dumps({"game": "x", "proton": "9", "driver": "1"}))
    (tmp_path / "2.json").write_text(json.dumps({"game": "x", "proton": "10", "driver": "2"}))
    out = _run(img, img, "--capture-meta", tmp_path / "1.json", "--capture-meta", tmp_path / "2.json", "--json")
    assert out["environment"]["comparisons"][0]["verdict"] == "several_variables_changed"
    missing = _run(img, img, "--capture-meta", tmp_path / "1.json", "--json")
    assert missing["error"]["code"] == "capture_meta_count"


def test_new_maps_are_written(tmp_path: Path) -> None:
    img = _save(tmp_path / "a.png", _scene(12))
    out = _run(img, "--maps", "clipping,sharpness", "--out-dir", tmp_path / "m", "--json")
    artifacts = out["results"][0]["artifacts"]
    for key in ("clipping", "sharpness"):
        assert Image.open(artifacts[key]).width >= 480 or key == "clipping"
