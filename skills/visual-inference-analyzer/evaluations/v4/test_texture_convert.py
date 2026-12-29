"""``--texture-convert``: the colour map repeats, the guessed maps are marked as guesses and have the right signs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import run_cli
from via.analyzers.texture import height_from_luma, make_seamless, measure_texture, normals_from_height


def _noise(width: int = 320, height: int = 256, *, ramp: float = 0.0, seed: int = 7) -> np.ndarray:
    """A grainy surface with soft blobs; with ``ramp`` it gets brighter to the right, so the sides do not meet."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    grey = 110 + 30 * np.sin(x * 2 * np.pi / 40) * np.sin(y * 2 * np.pi / 32) + rng.normal(0, 8, x.shape) + ramp * x / width
    return np.clip(np.stack([grey, grey * 0.9, grey * 0.8], axis=-1), 0, 255).astype(np.uint8)


def _save(path: Path, rgb: np.ndarray) -> Path:
    Image.fromarray(rgb).save(path)
    return path


def _convert(*args: object) -> tuple[int, dict]:
    done = run_cli(["--texture-convert", *args, "--json"])
    return done.returncode, done.payload


def test_a_visible_seam_is_mixed_away_and_the_files_are_written(tmp_path):
    source = _save(tmp_path / "stone.png", _noise(ramp=70.0))
    code, payload = _convert(source, "--out-dir", tmp_path / "out")
    assert code == 0, payload
    entry = payload["textures"][0]
    assert entry["before"]["seam_left_right"]["status"] == "visible"
    assert entry["after"]["seam_left_right"]["status"] == "no_sign"
    assert entry["seam_fixed"] == {"left_right": True, "top_bottom": False}
    assert (entry["width"], entry["height"]) == (256, 256)
    for key, output in entry["outputs"].items():
        with Image.open(tmp_path / "out" / output["file"]) as made:
            assert made.size == (256, 256) or key == "mosaic", key
    assert "estimate" in entry["outputs"]["height"]["status"] and "guess" in entry["outputs"]["roughness"]["status"]
    with Image.open(tmp_path / "out" / "stone_altura_estimada.png") as made:
        assert made.mode.startswith("I") and np.asarray(made).max() > 40000  # 16-bit
    saved = json.loads((tmp_path / "out" / "textura_conversao.json").read_text(encoding="utf-8"))
    assert saved["textures"][0]["outputs"] == entry["outputs"] and saved["limits_pt"]


def test_keep_leaves_the_pixels_alone(tmp_path):
    rgb = _noise(256, 256, ramp=70.0)
    code, payload = _convert(_save(tmp_path / "a.png", rgb), "--seam", "keep", "--out-dir", tmp_path / "out")
    assert code == 0, payload
    with Image.open(tmp_path / "out" / "a_cor.png") as made:
        assert np.array_equal(np.asarray(made), rgb)
    assert payload["textures"][0]["outputs"]["color"]["status"] == "input pixels"
    assert payload["textures"][0]["after"]["seam_left_right"]["status"] == "visible"


def test_both_directions_continue_after_mixing():
    y, x = np.mgrid[0:200, 0:240]
    rgb = np.repeat((40 + 0.6 * x + 0.5 * y).clip(0, 255).astype(np.uint8)[..., None], 3, axis=2)
    assert measure_texture(rgb)["seam_top_bottom"]["status"] == "visible"
    after = measure_texture(make_seamless(rgb, horizontal=True, vertical=True))
    assert after["seam_left_right"]["status"] == "no_sign" and after["seam_top_bottom"]["status"] == "no_sign"


def test_normals_point_away_from_the_rise():
    y, x = np.mgrid[0:64, 0:64]
    bump = np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / 120.0).astype(np.float32)
    normal = normals_from_height(bump, (True, True), strength=4.0).astype(int)
    assert normal[32, 24, 0] < 128 < normal[32, 40, 0]  # left flank leans left, right flank leans right
    assert normal[24, 32, 1] > 128 > normal[40, 32, 1]  # OpenGL: the flank above the peak leans up
    assert abs(normal[32, 32, 0] - 128) <= 2 and normal[32, 32, 2] > 250


def test_directx_is_the_opengl_map_with_green_flipped_and_invert_turns_the_height(tmp_path):
    source = _save(tmp_path / "a.png", _noise(128, 128))
    assert _convert(source, "--out-dir", tmp_path / "up")[0] == 0
    assert _convert(source, "--height-invert", "--out-dir", tmp_path / "down")[0] == 0
    gl = np.asarray(Image.open(tmp_path / "up" / "a_normal_opengl_estimada.png")).astype(int)
    dx = np.asarray(Image.open(tmp_path / "up" / "a_normal_directx_estimada.png")).astype(int)
    assert np.array_equal(gl[..., 1] + dx[..., 1], np.full(gl.shape[:2], 255)) and np.array_equal(gl[..., 0], dx[..., 0])
    up = np.asarray(Image.open(tmp_path / "up" / "a_altura_estimada.png")).astype(int)
    down = np.asarray(Image.open(tmp_path / "down" / "a_altura_estimada.png")).astype(int)
    assert np.abs(up + down - 65535).max() <= 1


def test_a_flat_picture_gives_flat_maps_and_says_so(tmp_path):
    source = _save(tmp_path / "flat.png", np.full((64, 64, 3), 90, dtype=np.uint8))
    code, payload = _convert(source, "--out-dir", tmp_path / "out")
    assert code == 0, payload
    assert any("planas" in line for line in payload["textures"][0]["findings_pt"])
    normal = np.asarray(Image.open(tmp_path / "out" / "flat_normal_opengl_estimada.png"))
    assert np.abs(normal.astype(int) - (128, 128, 255)).max() <= 1
    assert height_from_luma(np.full((64, 64, 3), 90, dtype=np.uint8), (True, True))[1] is False


def test_size_is_a_power_of_two_and_stretching_is_reported(tmp_path):
    source = _save(tmp_path / "wide.png", _noise(900, 600))
    code, payload = _convert(source, "--texture-size", "512", "--out-dir", tmp_path / "out")
    assert code == 0, payload
    assert (payload["textures"][0]["width"], payload["textures"][0]["height"]) == (512, 256)
    assert any("esticada" in line for line in payload["textures"][0]["findings_pt"])


def test_a_request_limits_the_repeat_to_one_direction(tmp_path):
    pytest.importorskip("yaml")
    request = tmp_path / "r.yaml"
    request.write_text("desc: rodapé\nrepeat: horizontal\n", encoding="utf-8")
    source = _save(tmp_path / "a.png", _noise(256, 128, ramp=70.0))
    code, payload = _convert(source, "--texture-request", request, "--seam", "fix", "--out-dir", tmp_path / "out")
    assert code == 0, payload
    assert payload["textures"][0]["seam_fixed"] == {"left_right": True, "top_bottom": False}
    assert "seam_top_bottom" not in payload["textures"][0]["after"]


@pytest.mark.parametrize(
    "extra, code",
    [
        ([], "missing_out_dir"),
        (["--texture-size", "1000", "--out-dir", "out"], "bad_texture_size"),
        (["--normal-strength", "0", "--out-dir", "out"], "bad_normal_strength"),
        (["--texture", "--out-dir", "out"], "unsupported_option"),
    ],
)
def test_wrong_options_are_refused_and_nothing_is_written(tmp_path, extra, code):
    extra = [tmp_path / "out" if value == "out" else value for value in extra]
    source = _save(tmp_path / "a.png", _noise(64, 64))
    exit_code, payload = _convert(source, *extra)
    assert exit_code == 1 and payload["error"]["code"] == code, payload
    assert not (tmp_path / "out").exists()


def test_converter_options_need_the_converter(tmp_path):
    done = run_cli([_save(tmp_path / "a.png", _noise(64, 64)), "--seam", "fix", "--json"])
    assert done.returncode == 1 and done.payload["error"]["code"] == "unsupported_option"
