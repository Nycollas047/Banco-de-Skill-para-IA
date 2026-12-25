"""Edge analysis and colormaps, checked on synthetic images with known answers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers import edge
from via.capabilities import registry
from via.core import ValidationError
from via.visualization import colormaps


def _step(vertical: bool = True, size: int = 64) -> np.ndarray:
    luma = np.zeros((size, size), dtype=np.float32)
    luma[:, size // 2 :] = 1.0
    return luma if vertical else luma.T.copy()


def _measure(luma: np.ndarray, **kwargs) -> dict:
    return edge.measure_edges(luma, edge.detect_edges(luma, **kwargs), **kwargs)


@pytest.mark.parametrize("operator", ["sobel", "scharr"])
def test_gradient_of_a_ramp_is_its_slope(operator: str) -> None:
    ramp = np.tile(np.arange(32, dtype=np.float32) * 0.01, (32, 1))
    gx, gy = edge.gradients(ramp, operator)
    assert np.allclose(gx[1:-1, 1:-1], 0.01, atol=1e-6)
    assert np.allclose(gy, 0.0, atol=1e-6)


@pytest.mark.parametrize("vertical,angle", [(True, "90"), (False, "0")])
def test_step_gives_one_thin_line_with_its_direction(vertical: bool, angle: str) -> None:
    luma = _step(vertical)
    detected = edge.detect_edges(luma)
    edges = detected["edges"] if vertical else detected["edges"].T
    assert np.array_equal(edges.sum(axis=1), np.ones(64))
    result = edge.measure_edges(luma, detected)
    assert result["orientation_share_pct"][angle] == 100.0
    assert result["axis_aligned_pct"] == 100.0


def test_diagonal_edge_is_not_axis_aligned() -> None:
    y, x = np.mgrid[:64, :64]
    result = _measure((x > y).astype(np.float32))
    assert result["orientation_share_pct"]["45"] > 90.0
    assert result["axis_aligned_pct"] < 10.0


def test_flat_image_has_no_edges_and_no_width() -> None:
    result = _measure(np.full((48, 48), 0.5, dtype=np.float32))
    assert result["edge_pixels"] == 0
    assert result["edge_density_pct"] == 0.0
    assert result["edge_width_px_median"] is None
    assert result["axis_aligned_pct"] is None


def test_softer_edge_measures_wider() -> None:
    hard = _step()
    ramp = np.clip((np.arange(64) - 28) / 8.0, 0.0, 1.0).astype(np.float32)
    soft = np.tile(ramp, (64, 1))
    assert _measure(soft)["edge_width_px_median"] > _measure(hard)["edge_width_px_median"]


def test_hysteresis_keeps_weak_pixels_only_when_connected() -> None:
    ridge = np.zeros((5, 12), dtype=np.float32)
    ridge[2, 1:6] = 0.05
    ridge[2, 1] = 0.2
    ridge[2, 8:11] = 0.05
    edges = edge._hysteresis(ridge, 0.03, 0.08)
    assert edges[2, 1:6].all()
    assert not edges[2, 8:11].any()


def test_compare_edges_tolerates_one_pixel_and_counts_changes() -> None:
    reference = np.zeros((20, 20), dtype=bool)
    reference[:, 5] = True
    shifted = np.roll(reference, 1, axis=1)
    same = edge.compare_edges(reference, shifted)
    assert (same["retained_pct"], same["added_pct"]) == (100.0, 0.0)
    moved = edge.compare_edges(reference, np.roll(reference, 6, axis=1))
    assert (moved["retained_pct"], moved["added_pct"]) == (0.0, 100.0)


@pytest.mark.parametrize("thresholds", [(0.0, 0.1), (0.2, 0.1)])
def test_bad_thresholds_are_refused(thresholds) -> None:
    with pytest.raises(ValidationError):
        edge.detect_edges(_step(), thresholds=thresholds)


def test_colormaps_are_fixed_tables() -> None:
    viridis = colormaps.lut("viridis")
    assert viridis.shape == (256, 3)
    assert tuple(viridis[0]) == (68, 1, 84) and tuple(viridis[-1]) == (253, 231, 37)
    for name in colormaps.NAMES:
        assert colormaps.lut(name).shape == (256, 3), name
    values = np.array([[-1.0, 0.0, 1.0, 2.0, np.nan]])
    rgb = colormaps.apply(values, "gray", 0.0, 1.0)
    assert rgb[0, :, 0].tolist() == [0, 0, 255, 255, 128]
    with pytest.raises(ValidationError):
        colormaps.lut("jet")


@pytest.fixture(scope="module")
def pair(tmp_path_factory) -> tuple[Path, Path, Path, Path]:
    """A scene, its blurred copy, a shifted copy and an unrelated image."""
    folder = tmp_path_factory.mktemp("edges")
    scene = make_rich_scene(320, 180, seed=1)
    scene.save(folder / "a.png")
    scene.filter(ImageFilter.GaussianBlur(1.5)).save(folder / "blur.png")
    wide = make_rich_scene(340, 180, seed=1)
    wide.crop((0, 0, 320, 180)).save(folder / "left.png")
    wide.crop((6, 0, 326, 180)).save(folder / "shifted.png")
    noise = np.random.default_rng(3).integers(0, 256, (180, 320, 3), dtype=np.uint8)
    Image.fromarray(noise).save(folder / "noise.png")
    return folder / "a.png", folder / "blur.png", folder / "shifted.png", folder / "noise.png"


def _results(*argv) -> list[dict]:
    res = run_cli([*argv, "--json"])
    assert res.returncode == 0, res.stderr or res.stdout
    return res.payload["results"]


def test_edge_analysis_is_opt_in(pair) -> None:
    assert "edges" not in _results(pair[0])[0]
    assert "edges" in _results(pair[0], "--analyzers", "all,edge")[0]
    assert "edge" not in registry.default_names()


def test_identical_images_keep_every_edge(pair) -> None:
    first, second = _results(pair[0], pair[0], "--analyzers", "edge")
    assert "retained_pct" not in first["edges"]
    assert (second["edges"]["retained_pct"], second["edges"]["added_pct"]) == (100.0, 0.0)


def test_blur_loses_edges_and_widens_them(pair) -> None:
    first, second = _results(pair[0], pair[1], "--analyzers", "all,edge")
    assert second["edges"]["retained_pct"] < 100.0
    assert second["edges"]["edge_width_px_median"] > first["edges"]["edge_width_px_median"]


def test_unrelated_images_are_not_compared(pair) -> None:
    second = _results(pair[0], pair[3], "--analyzers", "edge")[1]["edges"]
    assert second["retained_pct"] is None and second["added_pct"] is None
    assert not second["comparability"]["per_pixel_metrics_reliable"]
    assert second["comparison_note"].startswith("Not compared")


def test_shift_is_undone_with_auto_align(pair, tmp_path) -> None:
    left = pair[0].parent / "left.png"
    second = _results(left, pair[2], "--analyzers", "edge", "--auto-align")[1]["edges"]
    assert second["comparability"]["applied_shift_xy"] != [0, 0]
    assert second["retained_pct"] > 95.0 and second["added_pct"] < 5.0


def test_excluded_area_has_no_edges(pair) -> None:
    everything = _results(pair[0], "--analyzers", "edge")[0]["edges"]["edge_pixels"]
    half = _results(pair[0], "--analyzers", "edge", "--exclude-rect", "0,0,50,100")[0]["edges"]
    assert 0 < half["edge_pixels"] < everything
    assert half["density_grid_pct"][1][0] is None


def test_maps_are_written_and_listed(pair, tmp_path) -> None:
    second = _results(pair[0], pair[1], "--analyzers", "all,edge", "--maps", "all", "--out-dir", tmp_path)[1]
    wanted = {"luminance", "edges", "edge_magnitude", "edge_orientation", "edge_density", "edge_diff"}
    assert wanted <= set(second["artifacts"])
    for name in wanted:
        with Image.open(second["artifacts"][name]) as image:
            assert image.width >= 320 and image.height > 180, name


def test_edge_maps_without_the_analyzer_warn(pair, tmp_path) -> None:
    result = _results(pair[0], "--maps", "edges", "--out-dir", tmp_path)[0]
    assert any("need the edge analyzer" in text for text in result["validation_warnings"])
    assert not list(tmp_path.iterdir())


def test_evidence_query_and_summary_include_edges(pair) -> None:
    res = run_cli([pair[0], pair[1], "--analyzers", "all,edge", "--query", "img2:edge.*"])
    assert res.returncode == 0, res.stderr
    assert "img2:edge.retained_pct" in res.stdout and "img2:edge.edge_width_px_median" in res.stdout
    text = run_cli([pair[0], "--analyzers", "all,edge"], expect_json=False)
    assert "  Edges             : density" in text.stdout


def test_all_keeps_rejecting_unknown_names(pair) -> None:
    res = run_cli([pair[0], "--analyzers", "all,nope", "--json"])
    assert res.payload["error"]["code"] == "invalid_analyzers"
    assert res.payload["error"]["details"]["unknown"] == ["nope"]


def test_plan_with_frames_and_images_fails_like_the_run() -> None:
    res = run_cli(["x.png", "--frames", "somewhere", "--plan"])
    assert res.returncode == 1
    assert res.payload["error"]["code"] == "frames_exclusive"
