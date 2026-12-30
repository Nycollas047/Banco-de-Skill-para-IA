"""Unit tests for core mathematical invariants in Visual Inference Analyzer v2.0."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from fixtures.synthetic_generators import (
    apply_unsharp_halo,
    make_bimodal_image,
    make_checkerboard_image,
    make_checkerboard_rgb,
    make_clipping_scene,
    make_clustered_vs_uniform_detail,
    make_coherent_stripes_image,
    make_gaussian_noise_image,
    make_impulse_luma,
    make_linear_ramp_image,
    make_linear_ramp_luma,
    make_per_channel_clip_image,
    make_rich_scene,
    make_step_edge_image,
    make_step_edge_rgb,
    make_straight_line_rgb,
    make_uniform_256_levels_rgb,
    make_uniform_image,
    make_uniform_rgb,
)
from fixtures.test_helpers import is_elevated_risk, is_low_risk, run_cli


def _to_luma(rgb: np.ndarray) -> np.ndarray:
    from via.core import to_luma

    return to_luma(rgb)


# ---------------------------------------------------------------------------
# 1. Shannon Entropy
# ---------------------------------------------------------------------------


def test_shannon_entropy_invariants(tmp_path: Path) -> None:
    """Uniform image -> +0.0 (never -0.0); 50/50 2-level -> 1.0 bits; 256 equal levels -> 8.0 bits."""
    p_uni = tmp_path / "uniform.png"
    p_bi = tmp_path / "bimodal.png"
    p_256 = tmp_path / "levels256.png"

    make_uniform_image(128, 128, (100, 100, 100)).save(p_uni)
    make_bimodal_image(128, 128, low=50, high=200, bright_fraction=0.5).save(p_bi)
    Image.fromarray(make_uniform_256_levels_rgb(256, 256), mode="RGB").save(p_256)

    for path, expected in [(p_uni, 0.0), (p_bi, 1.0), (p_256, 8.0)]:
        res = run_cli([path, "--json", "--no-overlay", "--analysis-width", "0"])
        assert res.returncode == 0, res.stderr
        assert res.payload is not None
        ent = res.payload["results"][0]["tonal_and_light"]["entropy_bits"]
        assert math.isclose(ent, expected, abs_tol=1e-2), f"{path.name}: expected {expected}, got {ent}"
        if expected == 0.0:
            # Must NEVER be negative zero (-0.0)
            assert math.copysign(1.0, ent) > 0.0, f"Entropy produced negative zero: {ent!r}"
            assert "-0.0" not in res.stdout


# ---------------------------------------------------------------------------
# 2. Otsu Threshold & Bimodality
# ---------------------------------------------------------------------------


def test_otsu_bimodal_exact_split_and_uniform_guard(tmp_path: Path) -> None:
    """Bimodal 50/200 splits at ~50% (NOT 100%); uniform image is safe with uniform flag & eta=0."""
    p_bi = tmp_path / "bimodal_50_200.png"
    p_black = tmp_path / "black.png"
    p_mid = tmp_path / "midgray.png"

    make_bimodal_image(200, 100, low=50, high=200, bright_fraction=0.5).save(p_bi)
    make_uniform_image(128, 128, (0, 0, 0)).save(p_black)
    make_uniform_image(128, 128, (128, 128, 128)).save(p_mid)

    res_bi = run_cli([p_bi, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_bi.returncode == 0, res_bi.stderr
    td_bi = res_bi.payload["results"][0]["tonal_and_light"]
    assert 49.0 <= td_bi["binary_bright_pct"] <= 51.0, f"Bimodal split broken: {td_bi}"
    assert 50 <= td_bi["otsu_threshold"] < 200
    assert td_bi["otsu_uniform"] is False
    assert td_bi["otsu_bimodality_eta"] > 0.95

    for p_uni in (p_black, p_mid):
        res_u = run_cli([p_uni, "--json", "--no-overlay", "--analysis-width", "0"])
        assert res_u.returncode == 0, res_u.stderr
        td_u = res_u.payload["results"][0]["tonal_and_light"]
        assert td_u["otsu_uniform"] is True
        assert td_u["binary_bright_pct"] == 0.0, f"Uniform image should not be 100% bright: {td_u}"
        assert td_u["otsu_bimodality_eta"] == 0.0


# ---------------------------------------------------------------------------
# 3. PSNR Monotonicity & Infinite Handling
# ---------------------------------------------------------------------------


def test_psnr_monotonicity_and_zero_mse() -> None:
    """PSNR must be strictly monotonic: identical (inf/None) > 1px(+1) > 10px(+1) > large diff."""
    from via.analyzers.fidelity import compute_pixel_diff

    base = make_uniform_rgb(640, 360, (120, 120, 120))
    diff_1px = base.copy()
    diff_1px[0, 0, 0] = 121

    diff_10px = base.copy()
    diff_10px[0, :10, 0] = 121

    diff_large = base.copy()
    diff_large[:, :100, :] = 200

    m_same, _ = compute_pixel_diff(base, base, need_diff_map=False, compute_ssim=False)
    m_1px, _ = compute_pixel_diff(base, diff_1px, need_diff_map=False, compute_ssim=False)
    m_10px, _ = compute_pixel_diff(base, diff_10px, need_diff_map=False, compute_ssim=False)
    m_large, _ = compute_pixel_diff(base, diff_large, need_diff_map=False, compute_ssim=False)

    assert m_same["psnr_infinite"] is True
    assert m_same["psnr_db"] is None
    assert m_same["mae_0_255"] == 0.0

    assert m_1px["psnr_infinite"] is False and m_1px["psnr_db"] is not None
    assert m_10px["psnr_infinite"] is False and m_10px["psnr_db"] is not None
    assert m_large["psnr_infinite"] is False and m_large["psnr_db"] is not None

    # Strict monotonicity: 1px(+1) > 10px(+1) > large diff (and 1px must exceed legacy broken 99.99)
    assert m_1px["psnr_db"] > m_10px["psnr_db"] > m_large["psnr_db"]
    assert m_1px["psnr_db"] > 100.0


# ---------------------------------------------------------------------------
# 4. MAE Exact Delta & Luma/Chroma Split
# ---------------------------------------------------------------------------


def test_mae_exact_delta_and_luma_chroma_split() -> None:
    """Exact MAE on known uniform offset, and proper separation of luma vs chroma deltas."""
    from via.analyzers.fidelity import compute_pixel_diff

    ref = make_uniform_rgb(128, 128, (100, 100, 100))
    luma_shifted = make_uniform_rgb(128, 128, (110, 110, 110))
    m_luma, _ = compute_pixel_diff(ref, luma_shifted, need_diff_map=False, compute_ssim=False)

    assert math.isclose(m_luma["mae_0_255"], 10.0, abs_tol=1e-2)
    assert math.isclose(m_luma["mae_luma_0_255"], 10.0, abs_tol=0.15)
    assert m_luma["mae_chroma_0_255"] < 0.2

    # Near-isoluminant color shift: Y = 0.2126*170 + 0.7152*72 + 0.0722*170 ~= 99.91
    chroma_shifted = make_uniform_rgb(128, 128, (170, 72, 170))
    m_chroma, _ = compute_pixel_diff(ref, chroma_shifted, need_diff_map=False, compute_ssim=False)
    assert m_chroma["mae_luma_0_255"] < 1.0
    assert m_chroma["mae_chroma_0_255"] > 15.0


# ---------------------------------------------------------------------------
# 5. Sobel Gradients
# ---------------------------------------------------------------------------


def test_sobel_gradients_invariants() -> None:
    """Sobel is 0 on uniform, constant non-zero on interior of linear ramp, peaks on step edge."""
    from via.analyzers import sobel_gradients

    uni = np.full((64, 64), 0.5, dtype=np.float32)
    gx, gy, mag = sobel_gradients(uni)
    assert np.allclose(gx, 0.0)
    assert np.allclose(gy, 0.0)
    assert np.allclose(mag, 0.0)

    ramp = make_linear_ramp_luma(100, 64, 0.0, 1.0, axis=1)
    gx_r, gy_r, _ = sobel_gradients(ramp)
    interior_gx = gx_r[2:-2, 2:-2]
    interior_gy = gy_r[2:-2, 2:-2]
    assert np.allclose(interior_gy, 0.0, atol=1e-6)
    assert np.all(interior_gx > 0.0)
    assert float(np.std(interior_gx)) < 1e-5

    step = _to_luma(make_step_edge_rgb(64, 64, low=20, high=220, vertical=True))
    _, _, mag_s = sobel_gradients(step)
    assert float(mag_s[32, 31:33].max()) > 0.3
    assert np.allclose(mag_s[:, :20], 0.0)
    assert np.allclose(mag_s[:, 44:], 0.0)


# ---------------------------------------------------------------------------
# 6. Laplacian Response
# ---------------------------------------------------------------------------


def test_laplacian_invariants() -> None:
    """Laplacian is zero on interior of a linear ramp and strong on an isolated impulse or edge."""
    from via.analyzers import laplacian_response

    ramp = make_linear_ramp_luma(64, 64, 0.0, 1.0, axis=1)
    lap_r = laplacian_response(ramp)
    assert np.allclose(lap_r[2:-2, 2:-2], 0.0, atol=1e-5)

    imp = make_impulse_luma(64, 64, bg=0.5, val=1.0)
    lap_i = laplacian_response(imp)
    # 4*(0.5) - 4*(1.0) = -2.0
    assert math.isclose(float(lap_i[32, 32]), -2.0, abs_tol=1e-5)
    assert float(np.abs(lap_i[32, 32])) > 1.5


# ---------------------------------------------------------------------------
# 7. Harris Corners & int64 Safety
# ---------------------------------------------------------------------------


def test_harris_corners_and_int64_safety() -> None:
    """Harris returns 0 on uniform & straight edge, >0 on checkerboard, and is int64-safe on tall coords."""
    from via.analyzers.spatial import detect_interest_points

    uni_luma = _to_luma(make_uniform_rgb(128, 128, (128, 128, 128)))
    cnt_u, pts_u = detect_interest_points(uni_luma)
    assert cnt_u == 0 and len(pts_u) == 0

    line_luma = _to_luma(make_straight_line_rgb(128, 128))
    cnt_l, _ = detect_interest_points(line_luma)
    assert cnt_l == 0, f"Straight line without corners should yield 0 Harris corners, got {cnt_l}"

    cb_luma = _to_luma(make_checkerboard_rgb(160, 160, cell=16))
    cnt_cb, pts_cb = detect_interest_points(cb_luma)
    assert cnt_cb >= 30, f"Expected substantial Harris corners on checkerboard, got {cnt_cb}"
    assert pts_cb.shape == (cnt_cb, 3)

    # Tall strip exercising large Y coordinates cleanly with int64 dynamic stride
    tall = np.full((2400, 64), 0.2, dtype=np.float32)
    cb_patch = _to_luma(make_checkerboard_rgb(48, 48, cell=8))
    tall[16:64, 8:56] = cb_patch
    tall[2320:2368, 8:56] = cb_patch
    cnt_tall, pts_tall = detect_interest_points(tall)
    assert cnt_tall >= 10
    assert float(pts_tall[:, 1].max()) > 2300.0


# ---------------------------------------------------------------------------
# 8. Spatial Density Distribution & Gini
# ---------------------------------------------------------------------------


def test_density_distribution_and_spatial_gini(tmp_path: Path) -> None:
    """Clustered detail yields high Gini & high sparse_cells_pct; uniform detail yields low Gini."""
    clustered_img, uniform_img = make_clustered_vs_uniform_detail(320, 180)
    p_c = tmp_path / "clustered.png"
    p_u = tmp_path / "uniform_detail.png"
    clustered_img.save(p_c)
    uniform_img.save(p_u)

    res_c = run_cli([p_c, "--json", "--no-overlay", "--analysis-width", "0"])
    res_u = run_cli([p_u, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_c.returncode == 0 and res_u.returncode == 0

    m_c = res_c.payload["results"][0]
    m_u = res_u.payload["results"][0]

    assert m_c["detail_gini"] > 0.6
    assert m_u["detail_gini"] < 0.25
    assert m_c["detail_gini"] > m_u["detail_gini"] + 0.4
    assert m_c["sparse_cells_pct"] > 70.0
    assert m_u["sparse_cells_pct"] < 10.0


# ---------------------------------------------------------------------------
# 9. Luma-Gated Saturation
# ---------------------------------------------------------------------------


def test_saturation_luma_gated(tmp_path: Path) -> None:
    """Near-black RGB(1, 0, 0) MUST NOT report saturation ~1.0; vivid mid-luma red must be high."""
    p_near_black = tmp_path / "near_black_red.png"
    p_vivid_red = tmp_path / "vivid_red.png"
    make_uniform_image(128, 128, (1, 0, 0)).save(p_near_black)
    make_uniform_image(128, 128, (220, 30, 30)).save(p_vivid_red)

    res_nb = run_cli([p_near_black, "--json", "--no-overlay", "--analysis-width", "0"])
    res_vr = run_cli([p_vivid_red, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_nb.returncode == 0 and res_vr.returncode == 0

    sat_nb = res_nb.payload["results"][0]["tonal_and_light"]["mean_saturation"]
    sat_vr = res_vr.payload["results"][0]["tonal_and_light"]["mean_saturation"]

    assert sat_nb < 0.05, f"Near-black RGB(1,0,0) falsely reported high saturation: {sat_nb}"
    assert sat_vr > 0.70, f"Vivid red should have high saturation, got: {sat_vr}"


# ---------------------------------------------------------------------------
# 10. Effective Contrast (P95 - P05)
# ---------------------------------------------------------------------------


def test_effective_contrast_p95_p05(tmp_path: Path) -> None:
    """P95-P05 should be ~0.0 on uniform and ~0.90 on a full 0..255 linear ramp."""
    p_uni = tmp_path / "uni.png"
    p_ramp = tmp_path / "ramp.png"
    make_uniform_image(128, 128, (120, 120, 120)).save(p_uni)
    make_linear_ramp_image(256, 128, low=0, high=255, axis=1).save(p_ramp)

    res_u = run_cli([p_uni, "--json", "--no-overlay", "--analysis-width", "0"])
    res_r = run_cli([p_ramp, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_u.returncode == 0 and res_r.returncode == 0

    c_u = res_u.payload["results"][0]["tonal_and_light"]["effective_contrast_p95_p05"]
    c_r = res_r.payload["results"][0]["tonal_and_light"]["effective_contrast_p95_p05"]
    assert math.isclose(c_u, 0.0, abs_tol=1e-3)
    assert math.isclose(c_r, 0.90, abs_tol=0.03)


# ---------------------------------------------------------------------------
# 11. Shadow/Highlight & Per-Channel Clipping
# ---------------------------------------------------------------------------


def test_clipping_luma_and_per_channel(tmp_path: Path) -> None:
    """Exact shadow/highlight clipping fractions + per-channel red clip detection when luma is mid."""
    p_clip = tmp_path / "clip.png"
    p_rclip = tmp_path / "red_clip.png"
    make_clipping_scene(400, 100, crushed_black_frac=0.25, blown_white_frac=0.15).save(p_clip)
    make_per_channel_clip_image(200, 100).save(p_rclip)

    res_c = run_cli([p_clip, "--json", "--no-overlay", "--analysis-width", "0"])
    res_r = run_cli([p_rclip, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_c.returncode == 0 and res_r.returncode == 0

    td_c = res_c.payload["results"][0]["tonal_and_light"]
    assert math.isclose(td_c["crushed_blacks_pct"], 25.0, abs_tol=1.0)
    assert math.isclose(td_c["blown_highlights_pct"], 15.0, abs_tol=1.0)
    assert "crushed_blacks" in td_c["flags"]
    assert "blown_highlights" in td_c["flags"]

    td_r = res_r.payload["results"][0]["tonal_and_light"]
    assert td_r["blown_highlights_pct"] < 1.0  # Luma is mid-range, not blown
    ch_hi = td_r["channel_highlight_clip_pct"]
    assert ch_hi["r"] > 95.0, f"Red channel highlight clip not detected: {ch_hi}"
    assert ch_hi["g"] < 1.0 and ch_hi["b"] < 1.0
    assert "channel_highlight_clipping" in td_r["flags"]


# ---------------------------------------------------------------------------
# 12. Oversharpening: Clean Step/Checkerboard = Low, Real UnsharpMask Halo = Elevated
# ---------------------------------------------------------------------------


def test_oversharpening_clean_steps_vs_real_halo(tmp_path: Path) -> None:
    """Clean step edge & checkerboard must score Low; real UnsharpMask halos must score Elevated."""
    p_step = tmp_path / "clean_step.png"
    p_cb = tmp_path / "clean_checkerboard.png"
    p_halo = tmp_path / "unsharp_halo.png"

    make_step_edge_image(320, 180, low=35, high=220).save(p_step)
    make_checkerboard_image(320, 180, cell=16, low=30, high=225).save(p_cb)
    scene = make_rich_scene(640, 360, seed=42)
    apply_unsharp_halo(scene, radius=2.5, percent=400, threshold=0).save(p_halo)

    res_step = run_cli([p_step, "--json", "--no-overlay", "--analysis-width", "0"])
    res_cb = run_cli([p_cb, "--json", "--no-overlay", "--analysis-width", "0"])
    res_halo = run_cli([p_halo, "--json", "--no-overlay", "--analysis-width", "0"])

    assert res_step.returncode == 0 and res_cb.returncode == 0 and res_halo.returncode == 0

    os_step = res_step.payload["results"][0]["oversharpening"]
    os_cb = res_cb.payload["results"][0]["oversharpening"]
    os_halo = res_halo.payload["results"][0]["oversharpening"]

    assert is_low_risk(os_step["risk_level"]), f"Clean step edge falsely flagged: {os_step}"
    assert is_low_risk(os_cb["risk_level"]), f"Clean checkerboard falsely flagged: {os_cb}"
    assert is_elevated_risk(os_halo["risk_level"]), f"Real UnsharpMask halo missed: {os_halo}"
    assert os_halo["score"] > os_cb["score"] + 15.0


# ---------------------------------------------------------------------------
# 13. Noise vs Detail Separation (Immerkaer Sigma + Structure-Tensor Coherence)
# ---------------------------------------------------------------------------


def test_noise_vs_detail_separation(tmp_path: Path) -> None:
    """Pure Gaussian noise -> high sigma, low coherence, noise_dominated=True;
    Coherent directional stripes -> low sigma, high coherence, noise_dominated=False."""
    p_noise = tmp_path / "gaussian_noise.png"
    p_stripes = tmp_path / "coherent_stripes.png"

    make_gaussian_noise_image(320, 180, mean=128.0, sigma=36.0, seed=42).save(p_noise)
    make_coherent_stripes_image(320, 180, period=12, low=50, high=210, angle_deg=30.0).save(p_stripes)

    res_n = run_cli([p_noise, "--json", "--no-overlay", "--analysis-width", "0"])
    res_s = run_cli([p_stripes, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_n.returncode == 0 and res_s.returncode == 0

    os_n = res_n.payload["results"][0]["oversharpening"]
    os_s = res_s.payload["results"][0]["oversharpening"]

    assert os_n["estimated_noise_sigma_255"] > 15.0, f"Expected high noise sigma on Gaussian noise: {os_n}"
    assert os_s["estimated_noise_sigma_255"] < 4.0, f"Expected low noise sigma on clean stripes: {os_s}"
    assert os_n["edge_coherence"] < 0.35, f"Expected low coherence on isotropic noise: {os_n}"
    assert os_s["edge_coherence"] > 0.70, f"Expected high coherence on coherent stripes: {os_s}"
    assert os_n["noise_dominated"] is True
    assert os_s["noise_dominated"] is False


def test_banded_gaussian_blur_matches_the_full_frame_formula_bit_for_bit() -> None:
    """The blur works one band of rows at a time; band edges must not change a single bit."""
    from via.analyzers import BLUR_BAND_ROWS, gaussian_blur_1d

    def full_frame(arr: np.ndarray, sigma: float, axis: int) -> np.ndarray:
        radius = max(1, int(round(3.0 * sigma)))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        kernel = np.exp(-(x * x) / np.float32(2.0 * sigma * sigma))
        kernel /= kernel.sum()
        padded = np.pad(arr, [(radius, radius) if a == axis else (0, 0) for a in (0, 1)], mode="edge")
        length = arr.shape[axis]
        out = arr * kernel[radius]
        for k in range(1, radius + 1):
            before = padded.take(range(radius - k, radius - k + length), axis=axis)
            after = padded.take(range(radius + k, radius + k + length), axis=axis)
            out += (before + after) * kernel[radius + k]
        return out

    rng = np.random.default_rng(3)
    for height in (1, BLUR_BAND_ROWS - 1, BLUR_BAND_ROWS, BLUR_BAND_ROWS + 1, 3 * BLUR_BAND_ROWS + 5):
        arr = (rng.random((height, 23)) * 255).astype(np.float32)
        for sigma in (1.0, 6.0):
            for axis in (0, 1):
                got = gaussian_blur_1d(arr, sigma, axis)
                assert got.dtype == np.float32
                assert np.array_equal(got, full_frame(arr, sigma, axis)), (height, sigma, axis)
