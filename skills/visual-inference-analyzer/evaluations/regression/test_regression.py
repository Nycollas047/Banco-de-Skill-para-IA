"""Regression tests verifying all preserved v1.2 capabilities, native 3x zoom_check, and legacy CLI/JSON compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from fixtures.synthetic_generators import (
    add_letterbox_bars,
    apply_unsharp_halo,
    make_gaussian_noise_image,
    make_rich_scene,
    make_style_pixel_art,
)
from fixtures.test_helpers import assert_strict_json, is_elevated_risk, run_cli


LEGACY_SINGLE_KEYS = {
    "file",
    "name",
    "native_resolution",
    "format",
    "color_mode",
    "lossy_jpeg_input",
    "analysis_resolution",
    "grid",
    "total_detail_trackers",
    "tier_cell_distribution_pct",
    "weighted_detail_macro_pct",
    "sparse_cells_pct",
    "interest_points",
    "oversharpening",
    "tonal_and_light",
}


def test_v12_single_image_and_heatmap_and_extra_maps(tmp_path: Path) -> None:
    """Preserve single-image analysis, default heatmap+zoom_check, and --extra-maps legacy CLI contract."""
    p = tmp_path / "scene.png"
    out_dir = tmp_path / "out"
    make_rich_scene(640, 360, seed=42).save(p)

    res = run_cli([p, "--grid", "16x9", "--out-dir", out_dir, "--extra-maps", "--json"])
    assert res.returncode == 0, res.stderr
    assert_strict_json(res.payload)

    assert "version" in res.payload
    assert res.payload["mode"] == "single"
    item = res.payload["results"][0]
    missing = LEGACY_SINGLE_KEYS - set(item.keys())
    assert not missing, f"Missing v1.2 legacy JSON keys: {missing}"

    # Verify weighted_detail_macro_pct legacy keys
    macro = item["weighted_detail_macro_pct"]
    assert "Ultra / Alto" in macro and "Medianos" in macro and "Baixos" in macro

    # Verify tonal_and_light legacy keys
    td = item["tonal_and_light"]
    for k in (
        "entropy_bits",
        "otsu_threshold",
        "binary_bright_pct",
        "mean_luma",
        "median_luma",
        "effective_contrast_p95_p05",
        "light_flow_zones_pct",
        "crushed_blacks_pct",
        "blown_highlights_pct",
        "color_temperature",
        "warmth_index_r_minus_b",
        "mean_saturation",
        "flags",
    ):
        assert k in td, f"Missing tonal_and_light key: {k}"

    # Verify artifacts exist and are valid readable PNGs
    artifacts = item["artifacts"]
    for expected_art in ("heatmap", "zoom_check", "keypoints", "light_flow", "binary_entropy"):
        assert expected_art in artifacts, f"Missing artifact '{expected_art}' in {artifacts}"
        art_path = Path(artifacts[expected_art])
        assert art_path.exists() and art_path.stat().st_size > 100
        with Image.open(art_path) as im:
            im.verify()


def test_native_resolution_3x_zoom_check_not_downsampled(tmp_path: Path) -> None:
    """On a 1920x1080 image analyzed at default --analysis-width 1280, zoom_check 3x MUST crop
    from the NATIVE 1920x1080 image (preserving exact 1-pixel alternating stripes/checkerboard),
    NOT from the downsampled 1280x720 work canvas."""
    w, h = 1920, 1080
    # Start with smooth gray background
    arr = np.full((h, w, 3), 120, dtype=np.uint8)
    # Place a sharp 1-pixel native checkerboard hotspot right in the center (200x200)
    # If downsampled to 1280x720 (2/3 scale), 1-pixel black/white checkerboard collapses into muddy gray;
    # at native 1:1 cropped & 3x nearest-neighbor zoomed, pure 0 and 255 pixels stay crisp!
    cy, cx = h // 2, w // 2
    yy, xx = np.indices((200, 200))
    cb = ((yy + xx) % 2) * 255
    arr[cy - 100 : cy + 100, cx - 100 : cx + 100, :] = cb[:, :, None].astype(np.uint8)

    p = tmp_path / "native_1px_hotspot.png"
    out_dir = tmp_path / "zoom_out"
    Image.fromarray(arr, mode="RGB").save(p)

    res = run_cli([p, "--analysis-width", "1280", "--out-dir", out_dir, "--maps", "zoom_check", "--json"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    assert item["analysis_resolution"]["width"] == 1280
    assert item["native_resolution"]["width"] == 1920

    zoom_path = Path(item["artifacts"]["zoom_check"])
    assert zoom_path.exists()
    with Image.open(zoom_path) as z_img:
        z_arr = np.asarray(z_img.convert("RGB"), dtype=np.uint8)
        # Skip the top title banner (~40px) and inspect the zoomed image body
        body = z_arr[45:, :, 0]
        # Native 1px checkerboard has full-range 0 and 255 pixels; downsampled 2/3 would blur to mid-grays!
        has_pure_black = (body <= 5).mean() > 0.05
        has_pure_white = (body >= 250).mean() > 0.05
        assert has_pure_black and has_pure_white, (
            f"zoom_check appears downsampled instead of native 1:1! min={body.min()}, max={body.max()}, "
            f"black_frac={(body<=5).mean():.3f}, white_frac={(body>=250).mean():.3f}"
        )


def test_v12_ab_comparison_and_diff_map_and_flags(tmp_path: Path) -> None:
    """Preserve Mode B A/B comparison keys (relative_inference_pct, pixel_diff_vs_ref, diff_map, oversharpening_inflation_warning)."""
    p_ref = tmp_path / "ref.png"
    p_sharp = tmp_path / "sharp.png"
    out_dir = tmp_path / "ab_out"

    scene = make_rich_scene(640, 360, seed=42)
    scene.save(p_ref)
    apply_unsharp_halo(scene, radius=2.5, percent=400, threshold=0).save(p_sharp)

    res = run_cli([p_ref, p_sharp, "--out-dir", out_dir, "--extra-maps", "--json"])
    assert res.returncode == 0, res.stderr
    assert res.payload["mode"] == "comparison"

    ref, cand = res.payload["results"]
    assert ref["is_reference"] is True
    assert ref["relative_inference_pct"] == 100.0
    assert cand["is_reference"] is False
    assert "pixel_diff_vs_ref" in cand
    assert "mae_0_255" in cand["pixel_diff_vs_ref"]
    assert "psnr_db" in cand["pixel_diff_vs_ref"]
    assert "changed_pixels_over_5pct" in cand["pixel_diff_vs_ref"]
    assert "oversharpening_inflation_warning" in cand
    assert is_elevated_risk(cand["oversharpening"]["risk_level"])

    # Verify diff_map artifact generated on candidate
    assert "diff_map" in cand["artifacts"] or "diff" in cand["artifacts"]
    diff_key = "diff_map" if "diff_map" in cand["artifacts"] else "diff"
    assert Path(cand["artifacts"][diff_key]).exists()


def test_v12_crop_auto_trim_style_and_noise_separation(tmp_path: Path) -> None:
    """Verify --crop, --auto-trim-bars, --style, and noise-vs-detail separation work end-to-end."""
    p_bar = tmp_path / "bar.png"
    add_letterbox_bars(make_style_pixel_art(640, 360), top=40, bottom=40).save(p_bar)

    res = run_cli(
        [
            p_bar,
            "--crop",
            "5,0,5,0",
            "--auto-trim-bars",
            "--style",
            "pixel_art",
            "--no-overlay",
            "--json",
        ]
    )
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    assert "applied_crop_pct" in item
    assert "effective_viewport" in item

    # Noise vs detail separation check
    p_noise = tmp_path / "noise.png"
    make_gaussian_noise_image(320, 180, sigma=35.0, seed=7).save(p_noise)
    res_n = run_cli([p_noise, "--no-overlay", "--json", "--analysis-width", "0"])
    assert res_n.returncode == 0, res_n.stderr
    os_n = res_n.payload["results"][0]["oversharpening"]
    assert os_n["noise_dominated"] is True
    assert os_n["estimated_noise_sigma_255"] > 15.0
    assert os_n["estimated_noise_sigma"] > 0.06


def test_v12_human_readable_text_output_still_works(tmp_path: Path) -> None:
    """Running without --json still prints clean human-readable output and exits 0."""
    p = tmp_path / "scene.png"
    make_rich_scene(320, 180, seed=42).save(p)
    res = run_cli([p, "--no-overlay"], expect_json=False)
    assert res.returncode == 0, res.stderr
    assert "Visual Inference Analysis" in res.stdout
    assert "Oversharpening" in res.stdout
