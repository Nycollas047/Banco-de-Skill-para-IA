"""Unit tests for image formats, alpha compositing, bit-depth scaling, EXIF orientation, and safe loading."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.synthetic_generators import (
    make_gaussian_noise_image,
    make_linear_ramp_image,
    make_rich_scene,
    make_uniform_image,
    save_16bit_gradient_png,
    save_corrupt_png,
    save_exif_orientation6_jpeg,
    save_float32_gradient_tiff,
    save_palette_transparency_png,
    save_rgba_hidden_rgb_png,
    save_truncated_jpeg,
)
from fixtures.test_helpers import assert_no_traceback, assert_strict_json, run_cli


def test_rgb_and_grayscale_loading(tmp_path: Path) -> None:
    p_rgb = tmp_path / "rgb.png"
    p_gray = tmp_path / "gray.png"
    make_rich_scene(320, 180, seed=1).save(p_rgb, format="PNG")
    make_linear_ramp_image(256, 128, 0, 255).convert("L").save(p_gray, format="PNG")

    res_rgb = run_cli([p_rgb, "--json", "--no-overlay"])
    res_gray = run_cli([p_gray, "--json", "--no-overlay"])
    assert res_rgb.returncode == 0 and res_gray.returncode == 0
    assert res_rgb.payload["results"][0]["color_mode"] == "RGB"
    assert res_gray.payload["results"][0]["color_mode"] == "L"
    assert math.isclose(res_gray.payload["results"][0]["tonal_and_light"]["mean_luma"], 0.5, abs_tol=0.03)


def test_rgba_hidden_rgb_does_not_leak(tmp_path: Path) -> None:
    """Hidden loud checkerboard RGB pixels behind alpha=0 MUST NOT leak when composited onto gray matte."""
    p_rgba = save_rgba_hidden_rgb_png(tmp_path / "hidden_alpha.png", width=256, height=128)
    p_ref = tmp_path / "uniform_gray.png"
    make_uniform_image(256, 128, (128, 128, 128)).save(p_ref, format="PNG")

    # Composited onto default gray (128,128,128) matte, the entire image becomes identical to uniform gray!
    res = run_cli([p_ref, p_rgba, "--alpha-bg", "gray", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    assert cand["color_mode"] == "RGBA"
    assert cand["total_detail_trackers"] == 0, f"Hidden alpha=0 RGB checkerboard leaked into detail trackers: {cand}"
    assert cand["pixel_diff_vs_ref"]["mae_0_255"] == 0.0
    assert cand["pixel_diff_vs_ref"]["psnr_infinite"] is True

    # Also test black matte explicitly changes transparent region to black (not hidden red/green)
    res_blk = run_cli([p_rgba, "--alpha-bg", "black", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_blk.returncode == 0, res_blk.stderr
    td = res_blk.payload["results"][0]["tonal_and_light"]
    # Half gray (0.502), half black (0.0) -> mean luma ~0.251, saturation ~0.0 (no hidden red/green!)
    assert math.isclose(td["mean_luma"], 0.251, abs_tol=0.02)
    assert td["mean_saturation"] < 0.02


def test_palette_p_transparency_does_not_leak(tmp_path: Path) -> None:
    """Palette ('P') PNG with transparent magenta index must composite cleanly without magenta leak."""
    p_pal = save_palette_transparency_png(tmp_path / "palette_alpha.png", width=256, height=128)
    res = run_cli([p_pal, "--alpha-bg", "gray", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    assert item["color_mode"] == "P"
    td = item["tonal_and_light"]
    assert td["mean_saturation"] < 0.02, f"Transparent palette magenta leaked into saturation: {td}"
    assert math.isclose(td["mean_luma"], 0.502, abs_tol=0.02)


def test_16bit_i16_png_scales_properly(tmp_path: Path) -> None:
    """16-bit smooth gradient (0..65535) must scale to ~0.5 mean luma, NOT clip 99.6% to pure white."""
    p16 = save_16bit_gradient_png(tmp_path / "grad16.png", width=256, height=128)
    res = run_cli([p16, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    td = item["tonal_and_light"]
    assert math.isclose(td["mean_luma"], 0.5, abs_tol=0.03), f"16-bit gradient clipped: {td}"
    assert td["blown_highlights_pct"] < 5.0
    assert td["entropy_bits"] > 7.5


def test_float32_f_tiff_scales_properly(tmp_path: Path) -> None:
    """Float32 ('F') TIFF gradient in [0, 1] must scale to ~0.5 mean luma, NOT truncate to pitch black."""
    pf = save_float32_gradient_tiff(tmp_path / "grad_f32.tiff", width=256, height=128)
    res = run_cli([pf, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    td = item["tonal_and_light"]
    assert math.isclose(td["mean_luma"], 0.5, abs_tol=0.03), f"Float32 TIFF truncated to black: {td}"
    assert td["crushed_blacks_pct"] < 6.0
    assert td["entropy_bits"] > 7.5


def test_png_jpeg_webp_formats_and_lossy_flags(tmp_path: Path) -> None:
    scene = make_rich_scene(320, 180, seed=12)
    p_png = tmp_path / "scene.png"
    p_jpg = tmp_path / "scene.jpg"
    p_webp = tmp_path / "scene.webp"
    scene.save(p_png, format="PNG")
    scene.save(p_jpg, format="JPEG", quality=75)
    scene.save(p_webp, format="WEBP", quality=75, lossless=False)

    r_png = run_cli([p_png, "--json", "--no-overlay"])
    r_jpg = run_cli([p_jpg, "--json", "--no-overlay"])
    r_webp = run_cli([p_webp, "--json", "--no-overlay"])
    assert r_png.returncode == 0 and r_jpg.returncode == 0 and r_webp.returncode == 0

    m_png = r_png.payload["results"][0]
    m_jpg = r_jpg.payload["results"][0]
    m_webp = r_webp.payload["results"][0]

    assert m_png["lossy_jpeg_input"] is False
    assert m_jpg["lossy_jpeg_input"] is True
    assert m_webp["format"].upper() == "WEBP"
    assert m_webp.get("lossy_input", True) is True


def test_uniform_gradient_and_noise_loading(tmp_path: Path) -> None:
    p_u = tmp_path / "uniform.png"
    p_g = tmp_path / "gradient.png"
    p_n = tmp_path / "noise.png"
    make_uniform_image(160, 90, (90, 110, 130)).save(p_u)
    make_linear_ramp_image(160, 90, 0, 255).save(p_g)
    make_gaussian_noise_image(160, 90, sigma=30.0, seed=9).save(p_n)

    for p in (p_u, p_g, p_n):
        res = run_cli([p, "--json", "--no-overlay"])
        assert res.returncode == 0, f"{p.name} failed: {res.stderr}"
        assert_strict_json(res.payload)


def test_exif_orientation_6_rotates_dimensions_and_content(tmp_path: Path) -> None:
    """EXIF Orientation=6 (stored 240x120) must transpose to 120x240 AND move left bright bar to top."""
    p_exif = save_exif_orientation6_jpeg(tmp_path / "oriented.jpg", stored_w=240, stored_h=120)
    res = run_cli([p_exif, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    assert item["native_resolution"]["width"] == 120
    assert item["native_resolution"]["height"] == 240

    # Verify pixel content actually rotated: cropping the TOP 20% removes the bright bar (40/240 = 16.7%),
    # leaving pure dark (~40/255 = 0.157). If unrotated, cropping top 20% would keep the left bright bar!
    res_crop = run_cli([p_exif, "--crop", "20,0,0,0", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_crop.returncode == 0, res_crop.stderr
    td = res_crop.payload["results"][0]["tonal_and_light"]
    assert td["mean_luma"] < 0.22, f"EXIF pixel content did not rotate top bar properly: mean_luma={td['mean_luma']}"


def test_corrupt_truncated_and_directory_structured_errors(tmp_path: Path) -> None:
    """Corrupt PNG, truncated JPEG, missing file, and directory path must emit structured errors without tracebacks."""
    p_corrupt = save_corrupt_png(tmp_path / "corrupt.png")
    p_trunc = save_truncated_jpeg(tmp_path / "truncated.jpg")
    p_dir = tmp_path / "a_directory"
    p_dir.mkdir()
    p_missing = tmp_path / "does_not_exist.png"

    for bad in (p_corrupt, p_trunc, p_dir, p_missing):
        res = run_cli([bad, "--json", "--no-overlay"])
        assert res.returncode != 0, f"Expected failure for {bad.name}"
        assert_no_traceback(res)
        # With --json, stdout or stderr should contain structured JSON error
        err_text = res.stdout.strip() or res.stderr.strip()
        assert err_text, f"Empty error output for {bad.name}"
        parsed = json_or_none(res.stdout) or json_or_none(res.stderr)
        assert parsed is not None and "error" in parsed, f"Expected structured JSON error for {bad.name}, got: {err_text}"


def json_or_none(text: str):
    import json

    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def test_tiny_images_4x4_and_16x16(tmp_path: Path) -> None:
    """Tiny 4x4 and 16x16 images must analyze cleanly without empty-slice or hotspot crashes."""
    for size in (4, 16):
        p = tmp_path / f"tiny_{size}.png"
        make_rich_scene(size, size, seed=size).save(p)
        res = run_cli([p, "--json", "--no-overlay", "--analysis-width", "0"])
        assert res.returncode == 0, f"{size}x{size} failed: {res.stderr}"
        assert_no_traceback(res)
        assert_strict_json(res.payload)
        item = res.payload["results"][0]
        assert item["native_resolution"]["width"] == size
        assert item["native_resolution"]["height"] == size


def test_max_megapixels_decompression_bomb_limit(tmp_path: Path) -> None:
    """Exceeding --max-megapixels must raise a clean structured error (no raw DecompressionBombError)."""
    p_big = tmp_path / "one_mp.png"
    make_uniform_image(1000, 1000, (128, 128, 128)).save(p_big)

    # 1.0 MP image with 0.5 MP limit must be rejected cleanly
    res = run_cli([p_big, "--max-megapixels", "0.5", "--json", "--no-overlay"])
    assert res.returncode != 0
    assert_no_traceback(res)
    parsed = json_or_none(res.stdout) or json_or_none(res.stderr)
    assert parsed is not None and "error" in parsed, f"Expected structured JSON error: {res.stdout} / {res.stderr}"
