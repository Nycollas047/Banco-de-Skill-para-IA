"""SSIM views, homography registration and declared scene goals, on images with known differences."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.analyzers.registration import (
    _project, estimate_similarity, refine_homography, warp_to_reference,
)
from via.analyzers.ssim import measure_ssim
from via.core import to_luma


def _scene(width: int = 640, height: int = 400) -> np.ndarray:
    noise = np.random.default_rng(5).integers(-25, 26, (height, width, 1))
    base = np.asarray(make_rich_scene(width, height, 3).convert("RGB"), dtype=np.int16)
    smooth = Image.fromarray(np.clip(base + noise, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    return np.asarray(smooth).copy()


def _perspective(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """The image whose pixel ``matrix @ p`` shows what ``image`` shows at ``p``."""
    return warp_to_reference(image, {"matrix": np.linalg.inv(matrix).tolist()})[0]


def test_ssim_is_one_for_identical_frames_and_drops_only_where_changed():
    scene = _scene()
    changed = scene.copy()
    changed[20:120, 20:200] = 128
    same, _ = measure_ssim(scene, scene, to_luma(scene), to_luma(scene))
    assert same["luma_mean"] == 1.0 and same["channels"] == {"r": 1.0, "g": 1.0, "b": 1.0}
    result, values = measure_ssim(scene, changed, to_luma(scene), to_luma(changed))
    assert result["lowest_cell"]["col"] == 0 and result["lowest_cell"]["row"] == 0
    assert result["lowest_cell"]["ssim"] < 0.8 < min(c["ssim"] for c in result["cells"] if c["col"] == 2)
    assert values.shape == scene.shape[:2]


def test_a_small_perspective_is_recovered():
    scene = _scene()
    true = np.array([[1.0, 0.0, 4.0], [0.01, 1.0, 0.0], [3e-5, 0.0, 1.0]])
    luma, moved = to_luma(scene), to_luma(_perspective(scene, true))
    similarity = estimate_similarity(luma, moved)
    assert similarity["succeeded"]
    result = refine_homography(luma, moved, similarity)
    assert result["homography"]["accepted"], result["homography"]
    corners = np.array([[40.0, 40.0], [600.0, 40.0], [40.0, 360.0], [600.0, 360.0]])
    expected = _project(true, corners[:, 0], corners[:, 1])
    found = _project(result["matrix"], corners[:, 0], corners[:, 1])
    assert np.hypot(found[0] - expected[0], found[1] - expected[1]).max() < 0.7


def test_a_pure_shift_does_not_justify_a_homography():
    scene = _scene()
    moved = np.roll(scene, 6, axis=1)
    similarity = estimate_similarity(to_luma(scene), to_luma(moved))
    result = refine_homography(to_luma(scene), to_luma(moved), similarity)
    assert result["model"] == "similarity" and not result["homography"]["accepted"]
    assert result["homography"]["reason"]


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("compare_goals")
    scene = _scene()
    Image.fromarray(scene).save(root / "a.png")
    blurred = Image.fromarray(scene).filter(ImageFilter.GaussianBlur(2.0))
    blurred.save(root / "blur.png")
    Image.fromarray(scene).transpose(Image.Transpose.ROTATE_180).save(root / "other.png")
    true = np.array([[1.0, 0.0, 4.0], [0.01, 1.0, 0.0], [3e-5, 0.0, 1.0]])
    Image.fromarray(_perspective(scene, true)).save(root / "perspective.png")
    (root / "regions.json").write_text(json.dumps({"regions": [
        {"name": "hero", "entity": "player", "rect": [10, 10, 25, 30]},
        {"name": "wall", "rect": [60, 50, 30, 30]},
    ]}))
    (root / "goals.json").write_text(json.dumps({
        "provenance": {"backend": "test", "compiler_version": "0"},
        "entities": [
            {"entity": "player", "goals": {
                "silhouette_contrast": {"metric": "local_luminance_difference", "minimum": 0.0},
                "saturation": {"target": "moderate"},
                "preservation": {"enabled": True, "maximum_mae_0_255": 1.0},
                "mean_color": {"maximum_change_e76": 3.0},
            }},
            {"entity": "dragon", "goals": {"luma_mean": {"minimum": 0.1}}},
        ],
    }))
    return root


def _results(*argv) -> list[dict]:
    run = run_cli([*argv, "--json"])
    assert run.returncode == 0, run.stdout
    return run.payload["results"]


def test_ssim_per_region_and_map(files, tmp_path):
    first, second = _results(
        files / "a.png", files / "blur.png", "--analyzers", "all,ssim", "--regions", files / "regions.json",
        "--maps", "ssim_map", "--out-dir", tmp_path,
    )
    assert "ssim" not in first
    assert second["ssim"]["luma_mean"] < 0.98
    assert [r["name"] for r in second["ssim"]["regions"]] == ["hero", "wall"]
    assert list(tmp_path.glob("02_*_ssim_map.png"))


def test_ssim_refuses_different_scenes(files):
    _, second = _results(files / "a.png", files / "other.png", "--analyzers", "all,ssim")
    assert second["ssim"]["luma_mean"] is None and second["ssim"]["comparison_note"]


def test_register_homography_improves_a_perspective_pair(files):
    _, plain = _results(files / "a.png", files / "perspective.png", "--register", "similarity")
    _, full = _results(files / "a.png", files / "perspective.png", "--register", "homography")
    assert full["registration"]["model"] == "homography"
    assert full["pixel_diff_vs_ref"]["psnr_db"] > plain["pixel_diff_vs_ref"]["psnr_db"] + 2


def test_goals_are_declared_measured_or_not_verifiable(files):
    first, second = _results(
        files / "a.png", files / "blur.png", "--regions", files / "regions.json", "--goals", files / "goals.json"
    )
    status = {(i["entity"], i["goal"]): i["status"] for i in second["goals"]["items"]}
    assert status == {
        ("player", "silhouette_contrast"): "measured_pass",
        ("player", "saturation"): "not_verifiable",
        ("player", "preservation"): "measured_fail",
        ("player", "mean_color"): "measured_pass",  # the same blur keeps the mean color
        ("dragon", "luma_mean"): "not_verifiable",
    }
    assert second["goals"]["provenance_as_declared"]["backend"] == "test"
    alone = {(i["entity"], i["goal"]): i["status"] for i in first["goals"]["items"]}
    assert alone[("player", "preservation")] == "not_verifiable"


def test_goals_reach_the_answer_view(files):
    run = run_cli([files / "a.png", "--regions", files / "regions.json", "--goals", files / "goals.json", "--answer"])
    assert run.returncode == 0, run.stdout
    assert run.payload["goals"][0]["counts"]["measured_pass"] == 1


def test_bad_goal_inputs_are_refused(files, tmp_path):
    run = run_cli([files / "a.png", "--goals", files / "goals.json", "--json"])
    assert run.returncode != 0 and run.payload["error"]["code"] == "goals_need_regions"
    (tmp_path / "bad.json").write_text('{"entity": "player", "goals": {"x": {"minimum": "high"}}}')
    run = run_cli([files / "a.png", "--regions", files / "regions.json", "--goals", tmp_path / "bad.json", "--json"])
    assert run.returncode != 0 and run.payload["error"]["code"] == "invalid_goals"
