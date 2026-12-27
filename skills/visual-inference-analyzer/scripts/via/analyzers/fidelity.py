"""Mode B A/B fidelity comparison: geometric parity guard, float64 PSNR, luma/chroma MAE, SSIM-lite."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from PIL import Image

from via.analyzers import gaussian_blur


def _rgb_to_luma_f32(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 float32 luminance in [0, 1] without allocating a 3-channel float32 copy."""
    h, w = rgb.shape[:2]
    out = np.empty((h, w), dtype=np.float32)
    tmp = np.empty((h, w), dtype=np.float32)
    np.multiply(rgb[:, :, 0], np.float32(0.2126 / 255.0), out=out)
    np.multiply(rgb[:, :, 1], np.float32(0.7152 / 255.0), out=tmp)
    out += tmp
    np.multiply(rgb[:, :, 2], np.float32(0.0722 / 255.0), out=tmp)
    out += tmp
    return out


def _overlap_slices(
    h: int,
    w: int,
    dx: int,
    dy: int,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """Return ((ry0, ry1, rx0, rx1), (cy0, cy1, cx0, cx1)) for shift (dx, dy) where cand[y+dy, x+dx] ~= ref[y, x]."""
    rx0 = max(0, -dx)
    rx1 = min(w, w - dx)
    ry0 = max(0, -dy)
    ry1 = min(h, h - dy)
    cx0 = rx0 + dx
    cx1 = rx1 + dx
    cy0 = ry0 + dy
    cy1 = ry1 + dy
    return (ry0, ry1, rx0, rx1), (cy0, cy1, cx0, cx1)


def _overlap_ncc(
    ref_luma: np.ndarray,
    cand_luma: np.ndarray,
    dx: int,
    dy: int,
    *,
    stride: int = 1,
) -> tuple[float, float]:
    """Strip-chunked normalized cross-correlation and overlap % on the valid shift overlap."""
    h, w = ref_luma.shape
    (ry0, ry1, rx0, rx1), (cy0, cy1, cx0, cx1) = _overlap_slices(h, w, dx, dy)
    if rx1 <= rx0 or ry1 <= ry0:
        return 0.0, 0.0

    overlap_px = (ry1 - ry0) * (rx1 - rx0)
    overlap_pct = 100.0 * float(overlap_px) / float(max(1, h * w))

    r_view = ref_luma[ry0:ry1:stride, rx0:rx1:stride]
    c_view = cand_luma[cy0:cy1:stride, cx0:cx1:stride]
    n = r_view.size
    if n == 0:
        return 0.0, 0.0

    # Two-pass strip-chunked float64 accumulation keeps RAM tiny even at 4K
    r_mean = float(r_view.mean(dtype=np.float64))
    c_mean = float(c_view.mean(dtype=np.float64))

    sum_rr = 0.0
    sum_cc = 0.0
    sum_rc = 0.0
    vh = r_view.shape[0]
    strip = 256
    r_m32 = np.float32(r_mean)
    c_m32 = np.float32(c_mean)
    for y0 in range(0, vh, strip):
        y1 = min(vh, y0 + strip)
        rz = r_view[y0:y1] - r_m32
        cz = c_view[y0:y1] - c_m32
        sum_rr += float(np.sum(rz * rz, dtype=np.float64))
        sum_cc += float(np.sum(cz * cz, dtype=np.float64))
        sum_rc += float(np.sum(rz * cz, dtype=np.float64))

    if sum_rr <= 1e-12 and sum_cc <= 1e-12:
        return (1.0 if abs(r_mean - c_mean) < 1e-3 else 0.0), overlap_pct
    if sum_rr <= 1e-12 or sum_cc <= 1e-12:
        return 0.0, overlap_pct

    corr = sum_rc / math.sqrt(sum_rr * sum_cc)
    return max(-1.0, min(1.0, float(corr))), overlap_pct


def _phase_corr_candidates(
    ref_proxy: np.ndarray,
    cand_proxy: np.ndarray,
    *,
    top_k: int = 3,
    max_shift_frac: float = 0.65,
) -> list[tuple[int, int]]:
    """Estimate top-K coarse integer (dx, dy) shifts on proxy luma via windowed FFT phase correlation."""
    ph, pw = ref_proxy.shape
    if ph < 4 or pw < 4:
        return [(0, 0)]

    r_z = ref_proxy - np.float32(ref_proxy.mean(dtype=np.float64))
    c_z = cand_proxy - np.float32(cand_proxy.mean(dtype=np.float64))
    if float(np.std(r_z)) <= 1e-6 or float(np.std(c_z)) <= 1e-6:
        return [(0, 0)]

    # 2D separable Hann window suppresses cyclic wrap-around border artifacts
    wy = np.hanning(ph).astype(np.float32)
    wx = np.hanning(pw).astype(np.float32)
    win = wy[:, None] * wx[None, :]
    r_w = r_z * win
    c_w = c_z * win

    f_r = np.fft.rfft2(r_w)
    f_c = np.fft.rfft2(c_w)
    cross = f_c * np.conj(f_r)
    mag = np.abs(cross)
    max_mag = float(mag.max())
    if max_mag <= 1e-12:
        return [(0, 0)]

    # Regularized phase spectrum prevents high-frequency noise from swamping structural phase
    eps = 1e-4 * max_mag
    surface = np.fft.irfft2(cross / (mag + eps), s=(ph, pw)).real

    max_dx = max(1, int(round(pw * max_shift_frac)))
    max_dy = max(1, int(round(ph * max_shift_frac)))

    work = surface.copy()
    candidates: list[tuple[int, int]] = [(0, 0)]
    seen: set[tuple[int, int]] = {(0, 0)}
    suppress_r = max(2, min(ph, pw) // 20)

    for _ in range(top_k * 2):
        if len(candidates) >= top_k + 1:
            break
        flat_idx = int(np.argmax(work))
        py, px = divmod(flat_idx, pw)
        if work[py, px] <= 0.0:
            break

        # Suppress local neighborhood around found peak before next pick
        for sy in range(py - suppress_r, py + suppress_r + 1):
            yy = sy % ph
            for sx in range(px - suppress_r, px + suppress_r + 1):
                work[yy, sx % pw] = -1.0

        dx = px if px <= pw // 2 else px - pw
        dy = py if py <= ph // 2 else py - ph
        if abs(dx) <= max_dx and abs(dy) <= max_dy and (dx, dy) not in seen:
            seen.add((dx, dy))
            candidates.append((int(dx), int(dy)))

    return candidates


def _alignment_representation(luma: np.ndarray) -> np.ndarray:
    """Local-contrast normalization in [0, 1]: z = (L - mean) / (std + 0.02), Gaussian window sigma=6.

    Removes local brightness and contrast, so correlation compares structure instead of
    lighting. z is clipped to [-3, 3] and mapped linearly to [0, 1] (NCC is unaffected).
    A perfectly flat image maps to the constant 0.5.
    """
    mean = gaussian_blur(luma, 6.0)
    var = np.maximum(gaussian_blur(luma * luma, 6.0) - mean * mean, np.float32(0.0))
    z = (luma - mean) / (np.sqrt(var) + np.float32(0.02))
    return ((np.clip(z, -3.0, 3.0) + np.float32(3.0)) / np.float32(6.0)).astype(np.float32)


def align_images_auto(
    ref_luma: np.ndarray,
    cand_luma: np.ndarray,
    ref_rgb: np.ndarray | None = None,
    cand_rgb: np.ndarray | None = None,
    *,
    min_align_corr: float = 0.45,
    min_overlap_pct: float = 50.0,
) -> dict[str, Any]:
    """Pure-NumPy translational auto-alignment (FFT phase correlation proxy + local NCC refinement).

    Estimates integer shift ``(dx, dy)`` such that ``cand[y + dy, x + dx]`` aligns with ``ref[y, x]``.
    If post-alignment normalized cross-correlation is below ``min_align_corr`` or valid overlap area
    is below ``min_overlap_pct``, marks ``alignment["succeeded"] = False`` with explicit warnings.
    """
    if ref_luma.shape != cand_luma.shape:
        raise ValueError(
            f"ref_luma shape {ref_luma.shape} does not match cand_luma shape {cand_luma.shape}."
        )
    h, w = ref_luma.shape
    warnings_list: list[str] = []

    # Search and accept/reject on a lighting-invariant representation; return original pixels.
    # Flat frames have no structure to normalize, so they keep the plain luminance comparison.
    source_ref_luma, source_cand_luma = ref_luma, cand_luma
    method = "luma_ncc"
    if h >= 8 and w >= 8 and float(ref_luma.std()) > 0.004 and float(cand_luma.std()) > 0.004:
        ref_luma = _alignment_representation(ref_luma)
        cand_luma = _alignment_representation(cand_luma)
        method = "local_contrast_ncc"

    if h < 8 or w < 8:
        corr0, ov0 = _overlap_ncc(ref_luma, cand_luma, 0, 0)
        succeeded = bool(corr0 >= min_align_corr and ov0 >= min_overlap_pct)
        if not succeeded:
            warnings_list.append(
                f"Auto-alignment failed on small image ({w}x{h}): correlation={corr0:.3f} < {min_align_corr:.2f}."
            )
        sl = (0, h, 0, w)
        return {
            "alignment": {
                "enabled": True,
                "succeeded": succeeded,
                "shift_xy": [0, 0],
                "correlation": round(corr0, 4),
                "overlap_pct": round(ov0, 2),
                "warnings": warnings_list,
            },
            "ref_slice": sl,
            "cand_slice": sl,
            "aligned_ref_luma": ref_luma if succeeded else None,
            "aligned_cand_luma": cand_luma if succeeded else None,
            "aligned_ref_rgb": ref_rgb if (succeeded and ref_rgb is not None) else None,
            "aligned_cand_rgb": cand_rgb if (succeeded and cand_rgb is not None) else None,
        }

    # Stage 1: Coarse shift estimation on <=320px proxy via FFT phase correlation
    max_proxy = 320.0
    scale = min(1.0, max_proxy / float(max(h, w)))
    pw = max(16, int(round(w * scale)))
    ph = max(16, int(round(h * scale)))

    if scale < 1.0:
        r_u8 = np.clip(np.rint(ref_luma * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        c_u8 = np.clip(np.rint(cand_luma * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)
        r_proxy = (
            np.asarray(Image.fromarray(r_u8, mode="L").resize((pw, ph), Image.Resampling.BOX), dtype=np.float32)
            / np.float32(255.0)
        )
        c_proxy = (
            np.asarray(Image.fromarray(c_u8, mode="L").resize((pw, ph), Image.Resampling.BOX), dtype=np.float32)
            / np.float32(255.0)
        )
    else:
        r_proxy = ref_luma
        c_proxy = cand_luma

    proxy_cands = _phase_corr_candidates(r_proxy, c_proxy, top_k=3, max_shift_frac=0.65)
    inv_scale_x = w / float(pw)
    inv_scale_y = h / float(ph)

    # Pick best coarse candidate by strided NCC at full-res coordinates
    eval_stride = max(1, int(round(max(h, w) / 320.0)))
    best_dx, best_dy = 0, 0
    best_score = -2.0
    for pdx, pdy in proxy_cands:
        cdx = int(round(pdx * inv_scale_x))
        cdy = int(round(pdy * inv_scale_y))
        corr, ov = _overlap_ncc(ref_luma, cand_luma, cdx, cdy, stride=eval_stride)
        if ov >= 20.0 and corr > best_score:
            best_score = corr
            best_dx, best_dy = cdx, cdy

    # Stage 2: Local refinement around coarse shift
    if scale < 1.0:
        rad = max(2, int(math.ceil(max(inv_scale_x, inv_scale_y) * 1.25)))
        coarse_step = 2 if rad >= 4 else 1
        refine_stride = max(1, min(2, eval_stride))
        cx, cy = best_dx, best_dy
        for dy in range(cy - rad, cy + rad + 1, coarse_step):
            for dx in range(cx - rad, cx + rad + 1, coarse_step):
                corr, ov = _overlap_ncc(ref_luma, cand_luma, dx, dy, stride=refine_stride)
                if ov >= 20.0 and corr > best_score:
                    best_score = corr
                    best_dx, best_dy = dx, dy

    # Final exact 1-pixel neighborhood search (3x3) at full resolution
    fx, fy = best_dx, best_dy
    final_corr, final_ov = _overlap_ncc(ref_luma, cand_luma, fx, fy, stride=1)
    for dy in range(fy - 1, fy + 2):
        for dx in range(fx - 1, fx + 2):
            if dx == fx and dy == fy:
                continue
            corr, ov = _overlap_ncc(ref_luma, cand_luma, dx, dy, stride=1)
            if ov >= 20.0 and corr > final_corr:
                final_corr = corr
                final_ov = ov
                best_dx, best_dy = dx, dy

    # Also verify (0, 0) at full resolution in case exact zero shift beats noisy peak
    corr0, ov0 = _overlap_ncc(ref_luma, cand_luma, 0, 0, stride=1)
    if corr0 >= final_corr - 1e-5:
        final_corr = corr0
        final_ov = ov0
        best_dx, best_dy = 0, 0

    succeeded = bool(final_corr >= min_align_corr and final_ov >= min_overlap_pct)
    if final_ov < min_overlap_pct:
        warnings_list.append(
            f"Auto-alignment failed: overlapping area {final_ov:.1f}% is below minimum {min_overlap_pct:.1f}% "
            f"(estimated shift dx={best_dx}, dy={best_dy})."
        )
    if final_corr < min_align_corr:
        warnings_list.append(
            f"Auto-alignment failed: post-alignment correlation {final_corr:.3f} is below minimum {min_align_corr:.2f} "
            f"(estimated shift dx={best_dx}, dy={best_dy})."
        )

    ref_sl, cand_sl = _overlap_slices(h, w, best_dx, best_dy)
    ry0, ry1, rx0, rx1 = ref_sl
    cy0, cy1, cx0, cx1 = cand_sl

    alignment_info: dict[str, Any] = {
        "enabled": True,
        "succeeded": succeeded,
        "shift_xy": [int(best_dx), int(best_dy)],
        "correlation": round(float(final_corr), 4),
        "correlation_method": method,
        "overlap_pct": round(float(final_ov), 2),
        "warnings": warnings_list,
    }
    return {
        "alignment": alignment_info,
        "ref_slice": ref_sl,
        "cand_slice": cand_sl,
        "aligned_ref_luma": source_ref_luma[ry0:ry1, rx0:rx1] if succeeded else None,
        "aligned_cand_luma": source_cand_luma[cy0:cy1, cx0:cx1] if succeeded else None,
        "aligned_ref_rgb": ref_rgb[ry0:ry1, rx0:rx1] if (succeeded and ref_rgb is not None) else None,
        "aligned_cand_rgb": cand_rgb[cy0:cy1, cx0:cx1] if (succeeded and cand_rgb is not None) else None,
    }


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


def ssim_map(ref_luma: np.ndarray, cand_luma: np.ndarray) -> np.ndarray:
    """Wang et al. (2004) SSIM of each pixel's Gaussian window (sigma=1.5), values 0..1 inputs."""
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
    return num / den


def compute_ssim_lite(ref_luma: np.ndarray, cand_luma: np.ndarray) -> float:
    """Mean luminance SSIM of the whole frame."""
    ssim_val = float(np.mean(ssim_map(ref_luma, cand_luma), dtype=np.float64))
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
    auto_align: bool = False,
    min_align_corr: float = 0.45,
) -> tuple[dict[str, Any], np.ndarray | None]:
    """Chunked low-RAM pixel diff with strictly monotonic float64 PSNR, luma/chroma MAE, SSIM-lite, and optional translational auto-alignment."""
    orig_h, orig_w = ref_arr.shape[:2]

    alignment_info: dict[str, Any] = {
        "enabled": False,
        "succeeded": False,
        "shift_xy": [0, 0],
        "correlation": None,
        "overlap_pct": None,
        "warnings": [],
    }
    ssim_refused_reason: str | None = None
    ref_slice = (0, orig_h, 0, orig_w)
    work_ref = ref_arr
    work_cand = cand_arr
    work_ref_luma = ref_luma
    work_cand_luma = cand_luma
    eff_native_exact = native_pixel_exact

    if auto_align:
        r_luma = ref_luma if ref_luma is not None else _rgb_to_luma_f32(ref_arr)
        c_luma = cand_luma if cand_luma is not None else _rgb_to_luma_f32(cand_arr)
        align_res = align_images_auto(
            r_luma,
            c_luma,
            ref_arr,
            cand_arr,
            min_align_corr=min_align_corr,
        )
        alignment_info = align_res["alignment"]
        if alignment_info["succeeded"]:
            ref_slice = align_res["ref_slice"]
            assert align_res["aligned_ref_rgb"] is not None
            assert align_res["aligned_cand_rgb"] is not None
            work_ref = align_res["aligned_ref_rgb"]
            work_cand = align_res["aligned_cand_rgb"]
            work_ref_luma = align_res["aligned_ref_luma"]
            work_cand_luma = align_res["aligned_cand_luma"]
            if alignment_info["shift_xy"] != [0, 0]:
                eff_native_exact = False
        else:
            ssim_refused_reason = "alignment_failed"
            eff_native_exact = False
            work_ref_luma = r_luma
            work_cand_luma = c_luma

    h, w = work_ref.shape[:2]
    per_px_diff = np.zeros((orig_h, orig_w), dtype=np.float32) if need_diff_map else None
    ry0_off, _, rx0_off, _ = ref_slice

    sum_abs = 0.0
    sum_sq = 0.0
    sum_luma_abs = 0.0
    sum_chroma_abs = 0.0
    changed_count = 0

    # Process in 256-row strips to avoid allocating 3-4 full-frame float32 RGB arrays at 4K
    strip = 256
    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        r_s = work_ref[y0:y1].astype(np.float32)
        c_s = work_cand[y0:y1].astype(np.float32)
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
            per_px_diff[ry0_off + y0 : ry0_off + y1, rx0_off : rx0_off + w] = px_mean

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
    if compute_ssim and ssim_refused_reason is None:
        if mse == 0.0:
            ssim_lite = 1.0
        elif work_ref_luma is not None and work_cand_luma is not None:
            ssim_lite = compute_ssim_lite(work_ref_luma, work_cand_luma)

    metrics: dict[str, Any] = {
        "pixel_diff_valid": True,
        "geometric_mismatch": False,
        "native_pixel_exact": eff_native_exact,
        "mae_0_255": round(mae, 2),
        "mae_luma_0_255": round(mae_luma, 2),
        "mae_chroma_0_255": round(mae_chroma, 2),
        "psnr_db": psnr_db,
        "psnr_infinite": psnr_infinite,
        "ssim_lite": ssim_lite,
        "changed_pixels_over_5pct": round(changed_5pct, 2),
        "changed_pixels_pct": round(changed_5pct, 2),
        "alignment": alignment_info,
    }
    if auto_align:
        metrics["alignment_succeeded"] = bool(alignment_info["succeeded"])
        if ssim_refused_reason is not None:
            metrics["ssim_refused_reason"] = ssim_refused_reason
            if alignment_info["warnings"]:
                metrics["warning"] = " ".join(alignment_info["warnings"])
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


_HALO_RISE_PP, _HALO_RISE_RATIO = 1.0, 1.15  # frames of one game version already differed by 0.8 points


def _halo_rose(reference: dict[str, Any] | None, candidate: dict[str, Any]) -> bool:
    """Whether the candidate overshoots clearly more than the reference; True when the reference is unknown."""
    before, after = (reference or {}).get("overshoot_edge_pct"), candidate.get("overshoot_edge_pct")
    if before is None or after is None:
        return True
    return after - before >= _HALO_RISE_PP and after >= before * _HALO_RISE_RATIO


def halo_rose_against(reference: dict[str, Any], item: dict[str, Any]) -> bool:
    """A clear rise in overshoot measured against a reference that shows the same content."""
    verdict = ((item.get("pixel_diff_vs_ref") or {}).get("comparability") or {}).get("verdict")
    before = reference.get("oversharpening")
    return bool(
        before and item.get("oversharpening") and verdict not in (None, "not_matched", "not_pixel_comparable")
        and _halo_rose(before, item["oversharpening"])
    )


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

    # Different content also changes detail counts, so a pair known not to correspond says nothing here.
    verdict = ((item_metrics.get("pixel_diff_vs_ref") or {}).get("comparability") or {}).get("verdict")
    unrelated = verdict in ("not_matched", "not_pixel_comparable")
    inflation_warn = bool(
        item_px <= ref_px and beats_ref and os_elevated and not unrelated
        and _halo_rose(ref_metrics.get("oversharpening"), os_info)
    )
    upscaled_warn = bool(
        item_px > ref_px and os_elevated and _halo_rose(ref_metrics.get("oversharpening"), os_info)
    )
    return inflation_warn, upscaled_warn
