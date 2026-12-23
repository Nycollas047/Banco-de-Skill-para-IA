"""Integration tests across all 7 artistic styles: intentional style traits vs injected real defects."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from fixtures.synthetic_generators import (
    STYLE_GENERATORS,
    apply_unsharp_halo,
    make_clipping_scene,
    make_gaussian_noise_rgb,
)
from fixtures.test_helpers import assert_strict_json, is_elevated_risk, is_low_risk, run_cli


ALL_SEVEN_STYLES = [
    "pixel_art",
    "cel_npr",
    "low_poly",
    "photorealistic",
    "painterly",
    "photo",
    "ui",
]


@pytest.mark.parametrize("style_name", ALL_SEVEN_STYLES)
def test_clean_style_scene_not_misclassified_as_oversharpening(tmp_path: Path, style_name: str) -> None:
    """Clean synthetic scenes for all 7 styles MUST NOT be falsely flagged as artificial oversharpening."""
    img = STYLE_GENERATORS[style_name](640, 360)
    p = tmp_path / f"clean_{style_name}.png"
    img.save(p, format="PNG")

    res = run_cli([p, "--style", style_name, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, f"Style {style_name} failed: {res.stderr}"
    assert_strict_json(res.payload)

    item = res.payload["results"][0]
    os_info = item["oversharpening"]
    assert is_low_risk(os_info["risk_level"]), (
        f"Clean intentional {style_name} scene falsely flagged as oversharpening: {os_info}"
    )
    assert os_info["noise_dominated"] is False, (
        f"Clean intentional {style_name} scene falsely marked noise_dominated: {os_info}"
    )


@pytest.mark.parametrize("style_name", ALL_SEVEN_STYLES)
def test_injected_unsharp_halo_detected_across_styles(tmp_path: Path, style_name: str) -> None:
    """Injecting real aggressive UnsharpMask halos MUST raise oversharpening risk on every style."""
    clean_img = STYLE_GENERATORS[style_name](640, 360)
    # Slightly soften then apply strong UnsharpMask to produce pronounced bipolar bright/dark halo fringes
    # even on flat-shaded styles like cel/pixel/ui.
    halo_img = apply_unsharp_halo(clean_img, radius=2.8, percent=480, threshold=0)

    p_clean = tmp_path / f"{style_name}_clean.png"
    p_halo = tmp_path / f"{style_name}_halo.png"
    clean_img.save(p_clean)
    halo_img.save(p_halo)

    r_clean = run_cli([p_clean, "--style", style_name, "--json", "--no-overlay", "--analysis-width", "0"])
    r_halo = run_cli([p_halo, "--style", style_name, "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_clean.returncode == 0 and r_halo.returncode == 0

    os_clean = r_clean.payload["results"][0]["oversharpening"]
    os_halo = r_halo.payload["results"][0]["oversharpening"]
    assert os_halo["score"] > os_clean["score"] + 10.0, (
        f"Halo injection did not increase oversharpening score for {style_name}: clean={os_clean}, halo={os_halo}"
    )
    assert is_elevated_risk(os_halo["risk_level"]), (
        f"Real injected halo on {style_name} not elevated: {os_halo}"
    )


def test_stylized_flat_tones_vs_real_clipping_and_noise_defects(tmp_path: Path) -> None:
    """Cel-shading / pixel-art intentional flat palettes must be respected, while real clipping & heavy noise are flagged."""
    import numpy as np

    # 1. Clean cel-shading should NOT trigger crushed_blacks or blown_highlights
    p_cel = tmp_path / "cel_clean.png"
    STYLE_GENERATORS["cel_npr"](640, 360).save(p_cel)
    r_cel = run_cli([p_cel, "--style", "cel_npr", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_cel.returncode == 0
    td_cel = r_cel.payload["results"][0]["tonal_and_light"]
    assert "crushed_blacks" not in td_cel["flags"]
    assert "blown_highlights" not in td_cel["flags"]

    # 2. Inject real clipping defect on photorealistic / photo
    p_clip = tmp_path / "photo_clipped.png"
    make_clipping_scene(640, 360, crushed_black_frac=0.25, blown_white_frac=0.18).save(p_clip)
    r_clip = run_cli([p_clip, "--style", "photo", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_clip.returncode == 0
    td_clip = r_clip.payload["results"][0]["tonal_and_light"]
    assert "crushed_blacks" in td_clip["flags"]
    assert "blown_highlights" in td_clip["flags"]

    # 3. Inject real heavy ISO noise on photography -> must raise noise sigma and flag noise_dominated
    photo_arr = np.asarray(STYLE_GENERATORS["photo"](640, 360), dtype=np.float32)
    noise = make_gaussian_noise_rgb(640, 360, mean=0.0, sigma=38.0, seed=99).astype(np.float32) - 128.0
    # Re-generate zero-mean Gaussian noise cleanly
    rng = np.random.default_rng(99)
    noisy_arr = np.clip(photo_arr + rng.normal(0.0, 38.0, size=photo_arr.shape), 0, 255).astype(np.uint8)
    p_noisy = tmp_path / "photo_noisy.png"
    Image.fromarray(noisy_arr, mode="RGB").save(p_noisy)

    r_noisy = run_cli([p_noisy, "--style", "photo", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_noisy.returncode == 0
    os_noisy = r_noisy.payload["results"][0]["oversharpening"]
    assert os_noisy["estimated_noise_sigma_255"] > 12.0
    assert os_noisy["estimated_noise_sigma"] > 0.04
    assert os_noisy["noise_dominated"] is True
