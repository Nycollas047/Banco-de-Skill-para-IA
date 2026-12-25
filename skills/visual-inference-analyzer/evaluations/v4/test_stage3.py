"""Frequency, similarity registration and annotated regions, on synthetic images with known answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers import frequency, registration, semantic_roi
from via.core import ValidationError, to_luma

# The common area left after registration must still hold the 4x3 comparability tiles (192x144 px).
WIDTH, HEIGHT = 480, 270


def _view(scale: float = 1.0, rotation: float = 0.0, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """A window of a larger scene with a known similarity transform relative to the default window."""
    big = np.asarray(make_rich_scene(720, 450, seed=1), dtype=np.float32)
    ys, xs = np.mgrid[0:HEIGHT, 0:WIDTH].astype(np.float64)
    cx, cy = (WIDTH - 1) / 2.0, (HEIGHT - 1) / 2.0
    theta = np.radians(rotation)
    dx, dy = xs - cx - shift[0], ys - cy - shift[1]
    source_x = (np.cos(theta) * dx + np.sin(theta) * dy) / scale + cx + 120
    source_y = (-np.sin(theta) * dx + np.cos(theta) * dy) / scale + cy + 90
    values, _ = registration._sample_cubic(big, source_x.astype(np.float32), source_y.astype(np.float32))
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


# --- frequency ---------------------------------------------------------------------------------


@pytest.mark.parametrize("period,band", [(32, "low"), (6, "mid"), (3, "high")])
def test_sinusoid_lands_in_its_band_and_is_reported_as_periodic(period: int, band: str) -> None:
    x = np.tile(np.arange(256), (256, 1))
    result = frequency.measure_frequency((0.5 + 0.3 * np.sin(2 * np.pi * x / period)).astype(np.float32))
    assert result["band_share_pct"][band] > 99.0
    assert result["periodic_candidates"][0]["period_px"] == pytest.approx(period, rel=0.02)
    assert result["periodic_candidates"][0]["stripe_direction_deg"] == pytest.approx(90.0)


def test_a_single_step_is_not_periodic() -> None:
    step = np.zeros((128, 128), dtype=np.float32)
    step[:, 64:] = 1.0
    assert frequency.measure_frequency(step)["periodic_candidates"] == []


def test_variance_is_preserved_and_noise_is_high_frequency() -> None:
    noise = np.random.default_rng(0).random((256, 256)).astype(np.float32)
    result = frequency.measure_frequency(noise)
    assert result["ac_variance"] == pytest.approx(1 / 12, rel=0.05)
    assert result["band_share_pct"]["high"] > 70.0
    assert sum(result["band_share_pct"].values()) == pytest.approx(100.0, abs=0.01)


def test_blur_removes_high_band_power() -> None:
    scene = make_rich_scene(WIDTH, HEIGHT, seed=1)
    sharp = frequency.measure_frequency(to_luma(np.asarray(scene)))
    soft = frequency.measure_frequency(to_luma(np.asarray(scene.filter(ImageFilter.GaussianBlur(2)))))
    ratios = frequency.compare_frequency(sharp, soft)["band_power_ratio"]
    assert ratios["high"] < 0.05 < ratios["low"]
    assert soft["rolloff_95_cpp"] < sharp["rolloff_95_cpp"]


def test_flat_and_tiny_images_say_they_cannot_be_measured() -> None:
    assert not frequency.measure_frequency(np.full((64, 64), 0.5, np.float32))["measurable"]
    assert not frequency.measure_frequency(np.zeros((8, 8), np.float32))["measurable"]
    assert frequency.measure_frequency(np.full((64, 64), 0.5, np.float32), grid=(2, 2))["measurable"] is False


# --- registration ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "scale,rotation,shift",
    [(1.0, 0.0, (7.0, -4.0)), (1.15, 0.0, (0.0, 0.0)), (0.85, 7.0, (5.0, 3.0)), (1.2, -12.0, (-8.0, 4.0))],
)
def test_known_transform_is_recovered(scale: float, rotation: float, shift: tuple[float, float]) -> None:
    result = registration.estimate_similarity(to_luma(_view()), to_luma(_view(scale, rotation, shift)))
    assert result["succeeded"], result["reason"]
    assert result["scale"] == pytest.approx(scale, abs=0.005)
    assert result["rotation_deg"] == pytest.approx(rotation, abs=0.25)
    assert result["shift_xy"] == pytest.approx(list(shift), abs=0.5)


def test_identical_frames_are_left_untouched() -> None:
    luma = to_luma(_view())
    result = registration.estimate_similarity(luma, luma.copy())
    assert result["succeeded"] and result["identity"]


@pytest.mark.parametrize("kind", ["noise", "mirrored", "flat"])
def test_unrelated_frames_are_refused(kind: str) -> None:
    reference = to_luma(_view())
    other = {
        "noise": np.random.default_rng(0).random(reference.shape).astype(np.float32),
        "mirrored": reference[:, ::-1].copy(),
        "flat": np.full_like(reference, 0.5),
    }[kind]
    result = registration.estimate_similarity(reference, other)
    assert not result["succeeded"] and result["reason"]
    assert result["scale"] is None


def test_warp_marks_pixels_without_source_and_the_rectangle_avoids_them() -> None:
    image = _view()
    warped, valid = registration.warp_to_reference(image, {"scale": 0.9, "rotation_deg": 8.0, "shift_xy": [6.0, 0.0]})
    assert warped.shape == image.shape and not valid.all()
    rows, cols = registration.valid_rectangle(valid)
    assert valid[rows, cols].all()
    assert valid[rows, cols].size > 0.4 * valid.size


# --- regions -----------------------------------------------------------------------------------


def _regions_file(folder: Path, *regions: dict) -> Path:
    path = folder / "regions.json"
    path.write_text(json.dumps({"regions": list(regions)}), encoding="utf-8")
    return path


def test_square_on_background_has_the_expected_contrast(tmp_path) -> None:
    rgb = np.full((100, 100, 3), 51, dtype=np.uint8)
    rgb[30:70, 30:70] = 204
    spec = semantic_roi.load_regions(_regions_file(tmp_path, {"name": "box", "rect": [30, 30, 40, 40]}))[0]
    mask = semantic_roi.rasterize(spec, (100, 100))
    assert mask.sum() == 1600
    result = semantic_roi.measure_region(rgb, to_luma(rgb), mask, np.ones((100, 100), bool))
    assert result["area_pct"] == 16.0
    assert result["surround"]["luma_delta"] == pytest.approx(0.6, abs=0.001)
    assert result["weak_boundary_pct"] == 0.0
    assert result["boundary_step_median"] == pytest.approx(0.6, abs=0.001)


def test_region_equal_to_its_surround_has_a_weak_outline() -> None:
    rgb = np.full((80, 80, 3), 120, dtype=np.uint8)
    mask = np.zeros((80, 80), bool)
    mask[20:60, 20:60] = True
    result = semantic_roi.measure_region(rgb, to_luma(rgb), mask, np.ones((80, 80), bool))
    assert result["weak_boundary_pct"] == 100.0
    assert result["surround"]["color_delta_e76"] == 0.0


def test_lab_of_white_black_and_red() -> None:
    lab = semantic_roi.rgb_to_lab(np.array([[255, 255, 255], [0, 0, 0], [255, 0, 0]]))
    assert lab[0] == pytest.approx([100, 0, 0], abs=0.1)
    assert lab[1] == pytest.approx([0, 0, 0], abs=0.1)
    assert lab[2] == pytest.approx([53.2, 80.1, 67.2], abs=0.3)


def test_mask_file_is_read_and_must_match_the_aspect(tmp_path) -> None:
    mask = Image.new("L", (50, 50), 0)
    mask.paste(255, (0, 0, 25, 50))
    mask.save(tmp_path / "half.png")
    spec = semantic_roi.load_regions(_regions_file(tmp_path, {"name": "half", "mask": "half.png"}))[0]
    assert semantic_roi.rasterize(spec, (100, 100)).mean() == 0.5
    with pytest.raises(ValidationError):
        semantic_roi.rasterize(spec, (200, 100))


@pytest.mark.parametrize(
    "region",
    [
        {"name": "x", "rect": [0, 0, 120, 10]},
        {"name": "x", "polygon": [[0, 0], [10, 10]]},
        {"name": "x", "rect": [0, 0, 10, 10], "polygon": [[0, 0], [1, 1], [2, 0]]},
        {"name": "", "rect": [0, 0, 10, 10]},
        {"name": "x", "mask": "../outside.png"},
        {"name": "x", "rect": [0, 0, 10, 10], "role": "delete"},
    ],
)
def test_invalid_region_files_are_refused(tmp_path, region: dict) -> None:
    Image.new("L", (4, 4)).save(tmp_path.parent / "outside.png")
    with pytest.raises(ValidationError) as err:
        semantic_roi.load_regions(_regions_file(tmp_path, region))
    assert err.value.code == "invalid_regions"


# --- command line ------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    folder = tmp_path_factory.mktemp("stage3")
    images = {"a": _view(), "zoom": _view(1.15, 5.0, (6.0, -3.0))}
    images["noise"] = np.random.default_rng(3).integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)
    for name, array in images.items():
        Image.fromarray(array).save(folder / f"{name}.png")
    regions = _regions_file(
        folder,
        {"name": "centro", "entity": "building", "rect": [30, 30, 30, 40]},
        {"name": "hud", "role": "exclude", "rect": [0, 0, 20, 15]},
    )
    return {**{name: folder / f"{name}.png" for name in images}, "regions": regions}


def _run(*argv) -> dict:
    res = run_cli([*argv, "--json"])
    assert res.returncode == 0, res.stderr or res.stdout
    return res.payload


def test_new_analyses_are_opt_in(files) -> None:
    item = _run(files["a"])["results"][0]
    assert not {"frequency", "regions", "registration"} & set(item)


def test_registration_makes_a_zoomed_pair_comparable(files) -> None:
    plain = _run(files["a"], files["zoom"])["results"][1]["pixel_diff_vs_ref"]
    assert not plain["comparability"]["per_pixel_metrics_reliable"]
    item = _run(files["a"], files["zoom"], "--register", "similarity", "--analyzers", "all,edge,frequency")["results"][1]
    assert item["registration"]["applied"]
    assert item["registration"]["scale"] == pytest.approx(1.15, abs=0.005)
    diff = item["pixel_diff_vs_ref"]
    assert diff["registration_applied"] and diff["comparability"]["per_pixel_metrics_reliable"]
    assert diff["mae_0_255"] < plain["mae_0_255"] / 2
    assert item["edges"]["retained_pct"] > 80.0
    assert item["frequency"]["compared_on"] == "registered area"
    assert "not evidence of lost detail" in item["frequency"]["comparison_note"]


def test_registration_does_not_rescue_different_images(files) -> None:
    item = _run(files["a"], files["noise"], "--register", "similarity", "--analyzers", "all,edge,frequency")["results"][1]
    assert not item["registration"]["succeeded"] and not item["registration"]["applied"]
    assert not item["pixel_diff_vs_ref"]["comparability"]["per_pixel_metrics_reliable"]
    assert "registration_applied" not in item["pixel_diff_vs_ref"]
    assert item["edges"]["retained_pct"] is None
    assert item["frequency"]["band_power_ratio"] is None


def test_registration_works_without_the_fidelity_analyzer(files) -> None:
    item = _run(files["a"], files["zoom"], "--register", "similarity", "--analyzers", "edge")["results"][1]
    assert "pixel_diff_vs_ref" not in item
    assert item["edges"]["retained_pct"] > 80.0


def test_regions_are_measured_compared_and_can_exclude(files, tmp_path) -> None:
    payload = _run(
        files["a"], files["zoom"], "--register", "similarity", "--regions", files["regions"],
        "--analyzers", "all,frequency", "--maps", "regions,registration,spectrum,radial_spectrum,frequency_grid",
        "--out-dir", tmp_path,
    )
    first, second = payload["results"]
    assert first["excluded_regions"] == ["hud"] and first["excluded_area_pct"] == pytest.approx(3.0, abs=0.1)
    assert [r["name"] for r in second["regions"]["items"]] == ["centro"]
    change = second["regions"]["items"][0]["change_vs_ref"]
    assert change["mae_0_255"] is not None and abs(change["luma_mean_delta"]) < 0.02
    assert {"regions", "registration", "spectrum", "radial_spectrum", "frequency_grid"} <= set(second["artifacts"])
    for path in second["artifacts"].values():
        with Image.open(path) as image:
            image.verify()


def test_regions_on_unrelated_images_give_no_change(files) -> None:
    second = _run(files["a"], files["noise"], "--regions", files["regions"])["results"][1]
    assert second["regions"]["items"][0]["change_vs_ref"] is None


def test_evidence_query_reaches_the_new_measurements(files) -> None:
    res = run_cli(
        [files["a"], files["zoom"], "--register", "similarity", "--regions", files["regions"],
         "--analyzers", "all,frequency", "--query", "img2:frequency.*,img2:registration.*,img2:region.*"]
    )
    assert res.returncode == 0, res.stderr
    for name in ("frequency.high_share_pct", "registration.scale", "region.centro.surround.luma_delta"):
        assert f"img2:{name}" in res.stdout, name


def test_text_output_and_plan(files) -> None:
    argv = [files["a"], files["zoom"], "--register", "similarity", "--regions", files["regions"]]
    text = run_cli([*argv, "--analyzers", "all,frequency"], expect_json=False).stdout
    for label in ("Registration      :", "Frequency         :", "Region centro", "regions: hud"):
        assert label in text, label
    plan = run_cli([*argv, "--plan"]).payload["plan"]
    assert {"registration", "regions"} <= set(plan["selected"])
    assert plan["skipped"]["frequency"] == "not in --analyzers"
    assert run_cli([files["a"], "--plan"]).payload["plan"]["skipped"]["regions"] == "needs --regions"


def test_register_and_auto_align_together_are_refused(files) -> None:
    res = run_cli([files["a"], files["a"], "--register", "similarity", "--auto-align", "--json"])
    assert res.payload["error"]["code"] == "conflicting_alignment"
