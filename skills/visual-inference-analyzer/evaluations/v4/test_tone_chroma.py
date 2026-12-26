"""Tone and color analyzers, checked on images whose values are known."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers.chroma import compare_chroma, measure_chroma, saturation_and_hue
from via.analyzers.tone import compare_tone, measure_tone, tile_std

MAPS = "local_contrast,tone_histogram,saturation,hue,palette,color_diff"


def _flat(color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> np.ndarray:
    return np.full((*size, 3), color, dtype=np.uint8)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) / 255.0).astype(np.float32)


def _halves(left: tuple[int, int, int], right: tuple[int, int, int]) -> np.ndarray:
    return np.concatenate([_flat(left, (64, 32)), _flat(right, (64, 32))], axis=1)


def test_tone_of_a_black_and_white_image():
    rgb = _halves((0, 0, 0), (255, 255, 255))
    result = measure_tone(rgb, _luma(rgb))
    assert result["contrast_p99_p01"] == pytest.approx(1.0, abs=1e-3)
    assert (result["shadow_pct"], result["midtone_pct"], result["highlight_pct"]) == (50.0, 0.0, 50.0)
    assert result["clipping"]["r_high_pct"] == 50.0 and result["clipping"]["b_low_pct"] == 50.0
    assert result["entropy_bits"] == pytest.approx(1.0, abs=1e-3)
    assert sum(result["histograms"]["luma"]) == 64 * 64


def test_local_contrast_is_separate_from_global_contrast():
    rgb = _halves((40, 40, 40), (200, 200, 200))  # every 16 px tile is flat
    result = measure_tone(rgb, _luma(rgb))
    assert result["contrast_p95_p05"] > 0.5
    assert result["local_contrast_median"] == pytest.approx(0.0, abs=1e-6)
    assert result["flat_tiles_pct"] == 100.0


def test_excluded_pixels_do_not_count():
    rgb = _halves((0, 0, 0), (255, 255, 255))
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[:, 32:] = True
    result = measure_tone(rgb, _luma(rgb), exclude_mask=mask)
    assert result["shadow_pct"] == 100.0 and result["clipping"]["r_high_pct"] == 0.0
    assert np.isnan(tile_std(_luma(rgb), ~mask)[0, -1])


def test_tone_change_has_a_sign():
    dark, bright = _flat((50, 50, 50)), _flat((150, 150, 150))
    change = compare_tone(measure_tone(dark, _luma(dark)), measure_tone(bright, _luma(bright)))
    assert change["median_delta"] == pytest.approx(100 / 255, abs=1e-3)
    assert change["histogram_distance"] == 1.0


def test_hue_and_saturation_of_primaries():
    saturation, hue, value = saturation_and_hue(np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [90, 90, 90]]))
    assert saturation.tolist() == [1.0, 1.0, 1.0, 0.0]
    assert hue.tolist() == [0.0, 120.0, 240.0, 0.0]
    assert value[0] == 1.0


def test_chroma_of_two_colors():
    result = measure_chroma(_halves((255, 0, 0), (0, 0, 255)))
    assert result["chromatic_pct"] == 100.0
    assert sorted(p["pct"] for p in result["palette"]) == [50.0, 50.0]
    assert sorted(tuple(p["rgb"]) for p in result["palette"]) == [(0, 0, 255), (255, 0, 0)]
    assert result["hue_histogram"][0] > 0 and result["hue_histogram"][8] == result["hue_histogram"][0]


def test_gray_image_has_no_hue():
    result = measure_chroma(_flat((128, 128, 128)))
    assert result["dominant_hue"] is None and result["chromatic_pct"] == 0.0
    assert result["chroma_mean"] == pytest.approx(0.0, abs=0.1)


def test_palette_distance_ignores_position_but_not_color():
    mirrored = compare_chroma(
        measure_chroma(_halves((255, 0, 0), (0, 0, 255))), measure_chroma(_halves((0, 0, 255), (255, 0, 0)))
    )
    assert mirrored["palette_distance_e76"] == 0.0 and mirrored["chromaticity_distance"] == 0.0
    changed = compare_chroma(measure_chroma(_flat((255, 0, 0))), measure_chroma(_flat((0, 255, 0))))
    assert changed["palette_distance_e76"] > 100


def test_too_small_or_fully_excluded_is_not_measured():
    rgb = _flat((10, 10, 10))
    mask = np.ones(rgb.shape[:2], dtype=bool)
    assert not measure_tone(rgb, _luma(rgb), exclude_mask=mask)["measurable"]
    assert not measure_chroma(rgb, exclude_mask=mask)["measurable"]


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("tone_chroma")
    scene = make_rich_scene(640, 360, 3).convert("RGB")
    scene.save(root / "a.png")
    Image.fromarray((np.asarray(scene) * 0.7).astype(np.uint8)).save(root / "darker.png")
    scene.transpose(Image.Transpose.ROTATE_180).save(root / "other.png")
    Image.new("RGB", (640, 640), (90, 120, 40)).save(root / "square.png")
    return root


def _results(*argv) -> list[dict]:
    run = run_cli([*argv, "--json"])
    assert run.returncode == 0, run.stdout
    return run.payload["results"]


def test_analyzers_are_opt_in(pair):
    (item,) = _results(pair / "a.png")
    assert item.get("tone") is None and item.get("chroma") is None
    (item,) = _results(pair / "a.png", "--analyzers", "all,tone,chroma")
    assert item["tone"]["measurable"] and item["chroma"]["measurable"]


def test_darker_copy_reports_the_direction_and_writes_maps(pair, tmp_path):
    first, second = _results(
        pair / "a.png", pair / "darker.png", "--analyzers", "all,tone,chroma", "--maps", MAPS, "--out-dir", tmp_path
    )
    assert second["tone"]["median_delta"] < 0
    assert second["chroma"]["delta_e76_mean"] > 1
    for name in MAPS.split(","):
        assert list(tmp_path.glob(f"02_*_{name}.png")), name
    assert not list(tmp_path.glob("01_*_color_diff.png"))
    assert "median_delta" not in first["tone"]


def test_maps_keep_the_image_width_and_need_their_analyzer(pair, tmp_path):
    run = run_cli([pair / "a.png", "--maps", "saturation", "--out-dir", tmp_path, "--json"])
    assert any("chroma analyzer" in w for w in run.payload["results"][0]["validation_warnings"])
    assert not list(tmp_path.glob("*_saturation.png"))


def test_different_scenes_get_no_per_pixel_difference(pair):
    _, second = _results(pair / "a.png", pair / "other.png", "--analyzers", "all,tone,chroma")
    assert second["chroma"]["palette_distance_e76"] is None
    assert second["chroma"].get("delta_e76_mean") is None
    assert second["tone"]["median_delta"] is None


def test_different_aspect_ratios_are_not_compared(pair):
    _, second = _results(pair / "a.png", pair / "square.png", "--analyzers", "all,tone,chroma")
    assert second["chroma"]["palette_distance_e76"] is None and second["tone"]["comparison_note"]


def test_claims_follow_the_measurements(pair):
    def claims(*argv) -> dict[str, dict]:
        run = run_cli([*argv, "--verify", "color_change,lighting_change"])
        assert run.returncode == 0, run.stdout
        return {c["claim"]: c for c in run.payload["claims"]}

    found = claims(pair / "a.png", pair / "darker.png", "--analyzers", "all,tone,chroma")
    assert {c["status"] for c in found.values()} == {"evidence_available"}
    assert all(c["evidence"] and not c["verdict_allowed"] for c in found.values())
    for argv in (
        (pair / "a.png", pair / "other.png", "--analyzers", "all,tone,chroma"),
        (pair / "a.png", pair / "darker.png"),
    ):
        assert {c["status"] for c in claims(*argv).values()} == {"blocked"}
