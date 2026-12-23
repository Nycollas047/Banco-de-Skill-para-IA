"""Mode B A/B fidelity comparison: geometric parity guard, float64 PSNR, luma/chroma MAE, SSIM-lite."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from via.analyzers import gaussian_blur


def check_geometric_parity(
    ref_size: tuple[int, int],
    cand_size: tuple[int, int],
    tolerance: float = 0.02,
) -> dict[str, Any]:
    """Compare aspect ratios between reference and candidate effective viewports."""
    rw, rh = ref_size
    cw, ch = cand_size
    ar_ref = rw / max(1.0, float(rh))
    ar_cand = cw / max(1.0, float(ch))
    ar_rel_delta = abs(ar_cand - ar_ref) / max(ar_ref, 1e-9)
    mismatch = ar_rel_delta > tolerance
    return {
        "geometric_mismatch": bool(mismatch),
        "ref_aspect_ratio": round(ar_ref, 4),
        "cand_aspect_ratio": round(ar_cand, 4),
        "aspect_ratio_delta_pct": round(ar_rel_delta * 100.0, 2),
        "exact_resolution_match": (rw == cw and rh == ch),
    }


def compute_ssim_lite(ref_luma: np.ndarray, cand_luma: np.ndarray) -> float:
    """Pure-NumPy Wang et al. (2004) luminance SSIM using separable Gaussian window (sigma=1.5)."""
    c1 = np.float32(0.01 * 0.01)
    c2 = np.float32(0.03 * 0.03)

    mu1 = gaussian_blur(ref_luma, 1.5)
    mu2 = gaussian_blur(cand_luma, 1.5)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = np.maximum(np.float32(0.0), gaussian_blur(ref_luma * ref_luma, 1.5) - mu1_sq)
    sigma2_sq = np.maximum(np.float32(0.0), gaussian_blur(cand_luma * cand_luma, 1.5) - mu2_sq)
    sigma12 = gaussian_blur(ref_luma * cand_luma, 1.5) - mu1_mu2

    num = (np.float32(2.0) * mu1_mu2 + c1) * (np.float32(2.0) * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_val = float(np.mean(num / den, dtype=np.float64))
    return round(float(max(-1.0, min(1.0, ssim_val))), 4)


def compute_pixel_diff(
    ref_arr: np.ndarray,
    cand_arr: np.ndarray,
    *,
    ref_luma: np.ndarray | None = None,
    cand_luma: np.ndarray | None = None,
    need_diff_map: bool = True,
    compute_ssim: bool = True,
    native_pixel_exact: bool = False,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Chunked low-RAM pixel diff with strictly monotonic float64 PSNR, luma/chroma MAE, and SSIM-lite."""
    h, w = ref_arr.shape[:2]
    per_px_diff = np.empty((h, w), dtype=np.float32) if need_diff_map else None

    sum_abs = 0.0
    sum_sq = 0.0
    sum_luma_abs = 0.0
    sum_chroma_abs = 0.0
    changed_count = 0

    # Process in 256-row strips to avoid allocating 3-4 full-frame float32 RGB arrays at 4K
    strip = 256
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        r_s = ref_arr[y0:y1].astype(np.float32)
        c_s = cand_arr[y0:y1].astype(np.float32)
        signed = r_s - c_s
        abs_d = np.abs(signed)

        sum_abs += float(abs_d.sum(dtype=np.float64))
        sum_sq += float(np.sum(signed.astype(np.float64) ** 2, dtype=np.float64))

        # Luma and chroma (Rec.709 Cb/Cr) absolute deltas
        d_y = (
            np.float32(0.2126) * signed[:, :, 0]
            + np.float32(0.7152) * signed[:, :, 1]
            + np.float32(0.0722) * signed[:, :, 2]
        )
        d_cb = (
            np.float32(-0.1146) * signed[:, :, 0]
            - np.float32(0.3854) * signed[:, :, 1]
            + np.float32(0.5000) * signed[:, :, 2]
        )
        d_cr = (
            np.float32(0.5000) * signed[:, :, 0]
            - np.float32(0.4542) * signed[:, :, 1]
            - np.float32(0.0458) * signed[:, :, 2]
        )
        sum_luma_abs += float(np.abs(d_y).sum(dtype=np.float64))
        sum_chroma_abs += float((0.5 * (np.abs(d_cb) + np.abs(d_cr))).sum(dtype=np.float64))

        px_mean = abs_d.mean(axis=2)
        changed_count += int((px_mean > np.float32(12.75)).sum())
        if per_px_diff is not None:
            per_px_diff[y0:y1] = px_mean

    total_px = max(1, h * w)
    total_vals = total_px * 3
    mae = sum_abs / total_vals
    mse = sum_sq / total_vals
    mae_luma = sum_luma_abs / total_px
    mae_chroma = sum_chroma_abs / total_px
    changed_5pct = 100.0 * changed_count / total_px

    # Strictly monotonic PSNR: identical images return psnr_db=None, psnr_infinite=True
    if mse == 0.0:
        psnr_db: float | None = None
        psnr_infinite = True
    else:
        psnr_db = round(float(10.0 * math.log10((255.0 * 255.0) / mse)), 2)
        psnr_infinite = False

    ssim_lite: float | None = None
    if compute_ssim:
        if mse == 0.0:
            ssim_lite = 1.0
        elif ref_luma is not None and cand_luma is not None:
            ssim_lite = compute_ssim_lite(ref_luma, cand_luma)

    metrics: dict[str, Any] = {
        "pixel_diff_valid": True,
        "geometric_mismatch": False,
        "native_pixel_exact": native_pixel_exact,
        "mae_0_255": round(mae, 2),
        "mae_luma_0_255": round(mae_luma, 2),
        "mae_chroma_0_255": round(mae_chroma, 2),
        "psnr_db": psnr_db,
        "psnr_infinite": psnr_infinite,
        "ssim_lite": ssim_lite,
        "changed_pixels_over_5pct": round(changed_5pct, 2),
        "changed_pixels_pct": round(changed_5pct, 2),
    }
    return metrics, per_px_diff


def compute_relative_inference(
    ref_ip: int,
    item_ip: int,
    idx: int,
) -> tuple[float | None, float | None, str | None]:
    """Safe relative interest-point retention (%) when reference has 0 interest points."""
    if ref_ip == 0:
        if idx == 0:
            return 100.0, 0.0, None
        return (
            None,
            None,
            "Reference image has 0 interest points; relative_inference_pct is undefined for candidate.",
        )
    rel_pct = round(100.0 * item_ip / ref_ip, 2)
    return rel_pct, round(rel_pct - 100.0, 2), None


def evaluate_oversharpening_warnings(
    ref_metrics: dict[str, Any],
    item_metrics: dict[str, Any],
    idx: int,
) -> tuple[bool, bool]:
    """Compute viewport-aware oversharpening_inflation_warning and upscaled_oversharpening_warning."""
    if idx == 0:
        return False, False

    ref_vp = ref_metrics.get("effective_viewport", ref_metrics["native_resolution"])
    item_vp = item_metrics.get("effective_viewport", item_metrics["native_resolution"])
    ref_px = int(ref_vp["width"]) * int(ref_vp["height"])
    item_px = int(item_vp["width"]) * int(item_vp["height"])

    os_info = item_metrics.get("oversharpening")
    if not os_info:
        return False, False
    os_en = os_info.get("risk_level_en", "Low")
    os_elevated = os_en in ("Moderate", "High")

    ref_ua = ref_metrics.get("weighted_detail_macro_pct", {}).get("Ultra / Alto", 0.0)
    item_ua = item_metrics.get("weighted_detail_macro_pct", {}).get("Ultra / Alto", 0.0)
    rel_pct = item_metrics.get("relative_inference_pct")
    beats_ref = (item_ua > ref_ua) or (rel_pct is not None and rel_pct > 100.0)

    inflation_warn = bool(item_px <= ref_px and beats_ref and os_elevated)
    upscaled_warn = bool(item_px > ref_px and os_elevated)
    return inflation_warn, upscaled_warn
