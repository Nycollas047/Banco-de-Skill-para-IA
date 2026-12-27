"""Sharpness analyzer: noise-first estimation, blur/defocus detection, step-edge-safe halo detection, and integral hotspot."""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import dilate_3x3, gaussian_blur, sobel_gradients


def _prepare_exclude_mask(
    exclude_mask: np.ndarray | None,
    shape: tuple[int, int],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate optional boolean exclude_mask (True = excluded) and return (excl, excl_dilated_1px)."""
    if exclude_mask is None:
        return None, None
    excl = np.asarray(exclude_mask, dtype=np.bool_)
    if excl.shape != shape:
        raise ValueError(f"exclude_mask shape {excl.shape} does not match luma shape {shape}.")
    if not np.any(excl):
        return None, None
    return excl, dilate_3x3(excl)


def estimate_noise_sigma(
    luma: np.ndarray,
    strong_edges: np.ndarray | None = None,
    *,
    exclude_mask: np.ndarray | None = None,
) -> float:
    """Immerkaer (1996) separable 3x3 MAD noise estimator in [0, 1] luminance units.

    Uses the separable kernel [1, -2, 1]^T * [1, -2, 1] (L2 norm = 6) with robust MAD
    scaling (sigma = MAD / (6 * 0.67448975)). Excludes strong edges when they occupy
    less than half the valid frame so sharp geometry does not bias the noise estimate.
    When ``exclude_mask`` is provided (True = excluded pixel), any 3x3 stencil touching
    an excluded pixel is omitted.
    """
    h, w = luma.shape
    if h < 3 or w < 3:
        return 0.0

    _, excl_1 = _prepare_exclude_mask(exclude_mask, (h, w))

    # Separable 1D [1, -2, 1] vertically then horizontally
    v = luma[:-2, :] - np.float32(2.0) * luma[1:-1, :] + luma[2:, :]
    resp = np.abs(v[:, :-2] - np.float32(2.0) * v[:, 1:-1] + v[:, 2:])
    del v

    if excl_1 is not None:
        valid_int = ~excl_1[1:-1, 1:-1]
        valid_total = int(valid_int.sum())
        if valid_total == 0:
            return 0.0
    else:
        valid_int = None
        valid_total = resp.size

    if strong_edges is not None:
        interior_edges = strong_edges[1:-1, 1:-1]
        non_edge = ~interior_edges if valid_int is None else (valid_int & (~interior_edges))
        # Only mask out edges if enough flat/non-edge area remains (>= 35% of valid frame)
        if int(non_edge.sum()) >= max(64, int(0.35 * valid_total)):
            sample = resp[non_edge]
        elif valid_int is not None:
            sample = resp[valid_int]
        else:
            sample = resp.ravel()
    elif valid_int is not None:
        sample = resp[valid_int]
    else:
        sample = resp.ravel()

    if sample.size == 0:
        return 0.0

    mad = float(np.median(sample))
    sigma = mad / (6.0 * 0.67448975)
    return float(max(0.0, sigma))


def _compute_coherence_metrics(
    gx: np.ndarray,
    gy: np.ndarray,
    strong_edges: np.ndarray | None = None,
    *,
    excl_1: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute (global_edge_coherence, non_edge_coherence) in one Structure Tensor pass.

    Coherent edges/outlines/stripes -> ~0.7-1.0; isotropic random noise -> ~0.05-0.30.
    ``non_edge_coherence`` isolates flat/textured regions away from strong edges so that
    weak isotropic noise in flat areas is not masked by high-energy scene outlines.
    """
    h, w = gx.shape
    if h < 3 or w < 3:
        return 0.0, 0.0

    gx2 = gx * gx
    if excl_1 is not None:
        gx2[excl_1] = np.float32(0.0)
    jxx = gaussian_blur(gx2, 1.5)
    del gx2

    gy2 = gy * gy
    if excl_1 is not None:
        gy2[excl_1] = np.float32(0.0)
    jyy = gaussian_blur(gy2, 1.5)
    del gy2

    gxy = gx * gy
    if excl_1 is not None:
        gxy[excl_1] = np.float32(0.0)
    jxy = gaussian_blur(gxy, 1.5)
    del gxy

    trace = jxx + jyy
    # Reuse jxx as (jxx - jyy)^2 + 4 * jxy^2 in-place to minimize 4K peak RAM
    np.subtract(jxx, jyy, out=jxx)
    del jyy
    np.multiply(jxx, jxx, out=jxx)
    np.multiply(jxy, jxy, out=jxy)
    jxy *= np.float32(4.0)
    jxx += jxy
    del jxy

    # weighted_coh = C * trace = num * trace / (trace + eps)^2  (computed in-place in jxx)
    denom = trace + np.float32(1e-8)
    np.multiply(denom, denom, out=denom)
    np.divide(jxx, denom, out=jxx)
    del denom
    np.multiply(jxx, trace, out=jxx)
    weighted_coh = jxx

    if excl_1 is not None:
        valid = ~excl_1
        energy_sum = float(trace[valid].sum(dtype=np.float64))
        if energy_sum <= 1e-9:
            return 0.0, 0.0
        global_coh = float(weighted_coh[valid].sum(dtype=np.float64) / energy_sum)
    else:
        valid = None
        energy_sum = float(trace.sum(dtype=np.float64))
        if energy_sum <= 1e-9:
            return 0.0, 0.0
        global_coh = float(weighted_coh.sum(dtype=np.float64) / energy_sum)

    global_coh = float(max(0.0, min(1.0, global_coh)))

    # Non-edge coherence: dilate strong edges by 2px so edge blur in Jxx/Jyy doesn't bleed in
    if strong_edges is not None:
        se_dil = dilate_3x3(dilate_3x3(strong_edges))
        non_edge = (~se_dil) if valid is None else (valid & (~se_dil))
        del se_dil
        valid_px = int(valid.sum()) if valid is not None else (h * w)
        if int(non_edge.sum()) >= max(64, int(0.05 * valid_px)):
            e_ne = float(trace[non_edge].sum(dtype=np.float64))
            if e_ne > 1e-9:
                ne_coh = float(weighted_coh[non_edge].sum(dtype=np.float64) / e_ne)
                ne_coh = float(max(0.0, min(1.0, ne_coh)))
            else:
                ne_coh = 0.0
        else:
            ne_coh = global_coh
    else:
        ne_coh = global_coh

    del weighted_coh, trace
    return global_coh, ne_coh


def compute_edge_coherence(
    gx: np.ndarray,
    gy: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
) -> float:
    """Energy-weighted Structure Tensor Coherence in [0, 1].

    Coherent edges/outlines -> ~0.7-1.0; isotropic random noise/dithering -> ~0.05-0.25.
    """
    _, excl_1 = _prepare_exclude_mask(exclude_mask, gx.shape)
    global_coh, _ = _compute_coherence_metrics(gx, gy, None, excl_1=excl_1)
    return global_coh


def _median3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Fast branchless elementwise median of 3 float32 arrays."""
    return (a + b + c) - np.minimum(np.minimum(a, b), c) - np.maximum(np.maximum(a, b), c)


def _sobel_mag_at_coords(arr: np.ndarray, ey: np.ndarray, ex: np.ndarray) -> np.ndarray:
    """Exact Sobel gradient magnitude (scale=0.25) evaluated sparsely at (ey, ex) coordinates."""
    h, w = arr.shape
    ym = np.maximum(ey - 1, 0)
    yp = np.minimum(ey + 1, h - 1)
    xm = np.maximum(ex - 1, 0)
    xp = np.minimum(ex + 1, w - 1)

    gx = np.float32(0.25) * (
        (arr[ym, xp] + np.float32(2.0) * arr[ey, xp] + arr[yp, xp])
        - (arr[ym, xm] + np.float32(2.0) * arr[ey, xm] + arr[yp, xm])
    )
    gy = np.float32(0.25) * (
        (arr[yp, xm] + np.float32(2.0) * arr[yp, ex] + arr[yp, xp])
        - (arr[ym, xm] + np.float32(2.0) * arr[ym, ex] + arr[ym, xp])
    )
    return np.sqrt(gx * gx + gy * gy)


def _find_hotspot_integral(
    heat: np.ndarray,
    exclude_mask: np.ndarray | None = None,
) -> tuple[int, int]:
    """Exact O(H*W) 2D summed-area-table hotspot finder including right/bottom borders."""
    h, w = heat.shape
    if exclude_mask is not None:
        if np.all(exclude_mask):
            return w // 2, h // 2
        heat = np.where(exclude_mask, np.float32(0.0), heat)

    bh = max(1, min(96, max(16, h // 8), h))
    bw = max(1, min(96, max(16, w // 8), w))

    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    np.cumsum(heat, axis=0, out=sat[1:, 1:])
    np.cumsum(sat[1:, 1:], axis=1, out=sat[1:, 1:])

    win_sum = sat[bh:, bw:] - sat[:-bh, bw:] - sat[bh:, :-bw] + sat[:-bh, :-bw]
    flat_idx = int(np.argmax(win_sum))
    best_y, best_x = divmod(flat_idx, win_sum.shape[1])
    cx = min(w - 1, int(best_x + bw // 2))
    cy = min(h - 1, int(best_y + bh // 2))

    # Ensure returned hotspot never lands inside an excluded HUD/webcam rectangle
    if exclude_mask is not None and bool(exclude_mask[cy, cx]):
        vy, vx = np.nonzero(~exclude_mask)
        if vy.size > 0:
            vh = heat[vy, vx]
            max_i = int(np.argmax(vh))
            if float(vh[max_i]) > 0.0:
                cx, cy = int(vx[max_i]), int(vy[max_i])
            else:
                cx = int(np.round(float(vx.mean())))
                cy = int(np.round(float(vy.mean())))
                if bool(exclude_mask[cy, cx]):
                    cx, cy = int(vx[vy.size // 2]), int(vy[vy.size // 2])

    return cx, cy


def map_hotspot_to_native(
    hotspot_xy: tuple[int, int],
    analysis_size: tuple[int, int],
    viewport_size: tuple[int, int],
) -> tuple[int, int]:
    """Map an analysis-canvas hotspot coordinate back to the native cropped viewport."""
    aw, ah = analysis_size
    vw, vh = viewport_size
    if (aw, ah) == (vw, vh):
        return hotspot_xy
    nx = int(round((hotspot_xy[0] + 0.5) * vw / max(1, aw) - 0.5))
    ny = int(round((hotspot_xy[1] + 0.5) * vh / max(1, ah) - 0.5))
    return max(0, min(vw - 1, nx)), max(0, min(vh - 1, ny))


BLUR_BORDERLINE_MIN = 15.0
BLUR_DETECT_MIN = 22.0


def _two_tone_share(luma: np.ndarray, ys: np.ndarray, xs: np.ndarray, tile: int = 16) -> float:
    """Percent of the given pixels that sit in tiles made of two flat tones far apart.

    Letters on a panel look like this, and so do thin branches against a plain sky: one frame
    cannot tell them apart, so the figure lowers how strongly an alert speaks and never removes it.
    """
    h, w = luma.shape
    rows, cols = -(-h // tile), -(-w // tile)
    padded = np.pad(luma, ((0, rows * tile - h), (0, cols * tile - w)), mode="edge")
    tiles = padded.reshape(rows, tile, cols, tile).swapaxes(1, 2).reshape(rows * cols, tile * tile)
    ids, counts = np.unique((ys // tile) * cols + (xs // tile), return_counts=True)
    picked = tiles[ids]
    low, high = np.percentile(picked, (3.0, 97.0), axis=1, keepdims=True)
    span = high - low
    near = (np.abs(picked - low) < 0.12 * span) | (np.abs(picked - high) < 0.12 * span)
    two_tone = (span[:, 0] > 0.3) & (near.mean(axis=1) >= 0.6)
    return round(float(100.0 * counts[two_tone].sum() / counts.sum()), 2)


def classify_blur(score: float) -> tuple[str, bool]:
    """Return (blur_level, borderline). Scores in [15, 22) are inconclusive.

    Unblurred screenshots reached 19 in the 2026-12-24 audit and a sigma=0.6 blur started
    at 16, so this band cannot separate a soft original from mild blur.
    """
    if score >= 65.0:
        return "severe", False
    if score >= 35.0:
        return "moderate", False
    if score >= BLUR_DETECT_MIN:
        return "mild", False
    return "none", score >= BLUR_BORDERLINE_MIN


def _compute_blur_metrics(
    luma: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    grad_mag: np.ndarray,
    lap: np.ndarray,
    noise_sigma: float,
    *,
    excl: np.ndarray | None = None,
    excl_1: np.ndarray | None = None,
) -> dict[str, Any]:
    """Objective blur/defocus analyzer calibrated across Gaussian blur 0.3 / 0.6 / 1.0 / 1.5 px.

    Combines three complementary, contrast-invariant cues on genuine edge peaks:
      1. Noise-compensated high-frequency energy ratio (RMS Laplacian / RMS Sobel gradient).
      2. Local sharpness (P75 re-blurring gradient decay under a sigma=1.0 reference blur,
         resistant to partial depth-of-field bokeh).
      3. Directional edge transition width (pixels) measured at strict local gradient maxima.

    Flat/minimalist regions or smooth linear ramps with too few genuine edge peaks return
    ``blur_measurable=False``, ``blur_score=0.0``, ``blur_level="none"``, ``blur_detected=False``.
    """
    h, w = luma.shape
    unmeasurable = {
        "blur_score": 0.0,
        "blur_level": "none",
        "blur_detected": False,
        "blur_measurable": False,
        "blur_borderline": False,
        "local_sharpness": 0.0,
        "hf_energy_ratio": 0.0,
        "edge_transition_width_px": 0.0,
        "edge_laplacian_variance": 0.0,
        "blur_edge_count": 0,
    }
    if h < 5 or w < 5:
        return unmeasurable

    edge_thr = np.float32(max(0.03, 3.0 * noise_sigma))
    blur_edges = grad_mag > edge_thr
    if excl_1 is not None:
        blur_edges = blur_edges & (~excl_1)

    blur_edge_count = int(blur_edges.sum())
    if blur_edge_count < 50:
        unmeasurable["blur_edge_count"] = blur_edge_count
        return unmeasurable

    ey, ex = np.nonzero(blur_edges)
    m0 = grad_mag[ey, ex]
    inv_m = np.float32(1.0) / np.maximum(m0, np.float32(1e-6))
    ux = gx[ey, ex] * inv_m
    uy = gy[ey, ex] * inv_m

    def _sample_arr(arr2d: np.ndarray, k: int) -> np.ndarray:
        sx = np.clip(np.rint(ex + k * ux).astype(np.intp), 0, w - 1)
        sy = np.clip(np.rint(ey + k * uy).astype(np.intp), 0, h - 1)
        return arr2d[sy, sx]

    # Strict local gradient peaks along edge normal, excluding 3px frame borders where
    # one-sided Sobel differences drop by 2x (rejects smooth linear ramps even with 8-bit quantization)
    interior = (ey >= 3) & (ey < h - 3) & (ex >= 3) & (ex < w - 3)
    m_m1 = _sample_arr(grad_mag, -1)
    m_p1 = _sample_arr(grad_mag, 1)
    m_m2 = _sample_arr(grad_mag, -2)
    m_p2 = _sample_arr(grad_mag, 2)
    min_drop = np.maximum(np.float32(0.01), np.float32(0.08) * m0)
    is_peak = interior & (m0 >= m_m1) & (m0 >= m_p1) & ((m0 - np.minimum(m_m2, m_p2)) > min_drop)
    del interior, m_m1, m_p1, m_m2, m_p2, min_drop
    if int(is_peak.sum()) < 25:
        unmeasurable["blur_edge_count"] = blur_edge_count
        return unmeasurable

    # 1. Noise-compensated HF energy ratio & Laplacian variance on blur edges
    lap_e = lap[ey, ex]
    lap_ms = float(np.mean(lap_e * lap_e, dtype=np.float64))
    mag_ms = float(np.mean(m0 * m0, dtype=np.float64))
    lap_var = float(np.var(lap_e, dtype=np.float64))
    del lap_e
    if lap_var < 1e-5:
        unmeasurable["blur_edge_count"] = blur_edge_count
        unmeasurable["edge_laplacian_variance"] = round(max(0.0, lap_var), 6)
        return unmeasurable
    sig2 = noise_sigma * noise_sigma
    # Expected isotropic noise energy: E[lap^2] = 20*sigma^2, E[sobel_mag^2] = 1.5*sigma^2
    hf_energy_ratio = float(
        np.sqrt(max(0.0, lap_ms - 20.0 * sig2) / max(1e-8, mag_ms - 1.5 * sig2))
    )

    # 2. Directional edge transition width (px) at strict local gradient maxima
    #    Computed BEFORE full-frame reblur so peak arrays can be freed first.
    ey_p = ey[is_peak]
    ex_p = ex[is_peak]
    ux_p = ux[is_peak]
    uy_p = uy[is_peak]
    m_pk = m0[is_peak]
    del is_peak, ux, uy, inv_m

    if excl is not None:
        # Exclude peaks whose normal profile crosses into excluded HUD/webcam pixels
        peak_ok = np.ones(ey_p.shape[0], dtype=np.bool_)
        for k in (-6, -4, -2, 2, 4, 6):
            sx = np.clip(np.rint(ex_p + k * ux_p).astype(np.intp), 0, w - 1)
            sy = np.clip(np.rint(ey_p + k * uy_p).astype(np.intp), 0, h - 1)
            peak_ok &= ~excl[sy, sx]
        if int(peak_ok.sum()) >= 25:
            ey_p = ey_p[peak_ok]
            ex_p = ex_p[peak_ok]
            ux_p = ux_p[peak_ok]
            uy_p = uy_p[peak_ok]
            m_pk = m_pk[peak_ok]
        del peak_ok

    def _sample_peak_luma(k: int) -> np.ndarray:
        sx = np.clip(np.rint(ex_p + k * ux_p).astype(np.intp), 0, w - 1)
        sy = np.clip(np.rint(ey_p + k * uy_p).astype(np.intp), 0, h - 1)
        return luma[sy, sx]

    hi = _sample_peak_luma(1)
    lo = _sample_peak_luma(-1)
    for k in (2, 3, 4, 5, 6):
        hi = np.maximum(hi, _sample_peak_luma(k))
        lo = np.minimum(lo, _sample_peak_luma(-k))

    span = np.maximum(hi - lo - np.float32(2.0 * noise_sigma), np.float32(0.0))
    widths = span / np.maximum(np.float32(0.5) * m_pk, np.float32(1e-5))
    w_med = float(np.median(widths))
    w_p25 = float(np.percentile(widths, 25))
    del ey_p, ex_p, ux_p, uy_p, m_pk, hi, lo, span, widths
    # Blend median and sharpest quartile so bokeh backgrounds do not falsely trigger global blur
    eff_width = 0.6 * w_med + 0.4 * w_p25

    # 3. Local sharpness via single sigma=1.0 reference re-blur evaluated sparsely at edge coords
    if excl is not None:
        valid_mask = ~excl
        fill_val = np.float32(np.median(luma[valid_mask])) if np.any(valid_mask) else np.float32(0.0)
        luma_for_blur = np.where(excl, fill_val, luma)
        luma_reblur = gaussian_blur(luma_for_blur, 1.0)
        del luma_for_blur
    else:
        luma_reblur = gaussian_blur(luma, 1.0)
    mag_reblur = _sobel_mag_at_coords(luma_reblur, ey, ex)
    del luma_reblur, ey, ex

    per_drop = np.clip(
        np.float32(1.0) - mag_reblur / np.maximum(m0, np.float32(1e-5)),
        np.float32(0.0),
        np.float32(1.0),
    )
    local_sharpness = float(np.percentile(per_drop, 75))
    del mag_reblur, per_drop, m0

    # Calibrated blur score (0..100):
    # - r=0.0..0.3 (sharp / subtle AA): ~0..8 ("none")
    # - r=0.6 (mild softness on antialiased scenes): ~15..28 ("mild")
    # - r=1.0 (moderate defocus): ~35..62 ("moderate")
    # - r=1.5+ (severe defocus): ~72..100 ("severe")
    comp_hf = max(0.0, min(1.0, (0.94 - hf_energy_ratio) / 0.72))
    comp_ls = max(0.0, min(1.0, (0.40 - local_sharpness) / 0.28))
    comp_w = max(0.0, min(1.0, (eff_width - 2.05) / 2.15))
    blur_score = round(100.0 * (0.40 * comp_hf + 0.30 * comp_ls + 0.30 * comp_w), 2)

    blur_level, blur_borderline = classify_blur(blur_score)

    return {
        "blur_score": float(blur_score),
        "blur_level": blur_level,
        "blur_detected": blur_level != "none",
        "blur_measurable": True,
        "blur_borderline": blur_borderline,
        "local_sharpness": round(max(0.0, min(1.0, local_sharpness)), 3),
        "hf_energy_ratio": round(max(0.0, hf_energy_ratio), 3),
        "edge_transition_width_px": round(max(0.0, w_med), 2),
        "edge_laplacian_variance": round(max(0.0, lap_var), 6),
        "blur_edge_count": blur_edge_count,
    }


def _classify_noise(
    noise_sigma: float,
    noise_sigma_255: float,
    edge_coherence: float,
    non_edge_coherence: float,
    mean_grad_all: float,
) -> dict[str, Any]:
    """Calibrated noise classification distinguishing isotropic noise from structured fine texture."""
    # Directional fine textures (diagonal stripes, grass blades, sand ripples) show high
    # non_edge_coherence (>= 0.65); isotropic noise in flat/midtone areas shows low coherence (<= 0.45).
    if non_edge_coherence <= 0.48:
        iso_factor = 1.0
    elif non_edge_coherence >= 0.72:
        iso_factor = 0.0
    else:
        iso_factor = (0.72 - non_edge_coherence) / 0.24

    isotropic_sigma_255 = noise_sigma_255 * iso_factor

    if isotropic_sigma_255 >= 10.0:
        noise_level = "high"
    elif isotropic_sigma_255 >= 5.0:
        noise_level = "moderate"
    elif isotropic_sigma_255 >= 2.8:
        noise_level = "low"
    else:
        noise_level = "none"

    noise_detected = noise_level != "none"

    # Legacy noise_dominated flag: entire HF signal dominated by heavy isotropic noise/grain
    noise_dominated = bool(
        (noise_sigma >= 0.025 and edge_coherence < 0.35)
        or (
            noise_sigma >= 0.04
            and edge_coherence < 0.48
            and (noise_sigma / max(mean_grad_all, 1e-4)) > 0.45
        )
    )

    return {
        "noise_sigma_255": round(noise_sigma_255, 2),
        "isotropic_noise_sigma_255": round(isotropic_sigma_255, 2),
        "non_edge_coherence": round(non_edge_coherence, 3),
        "noise_level": noise_level,
        "noise_detected": noise_detected,
        "noise_dominated": noise_dominated,
    }


_DENSE_TILE_EDGE_FRACTION = 0.30


def compute_oversharpening(
    luma: np.ndarray,
    grad_mag: np.ndarray,
    lap: np.ndarray,
    *,
    gx: np.ndarray | None = None,
    gy: np.ndarray | None = None,
    viewport_size: tuple[int, int] | None = None,
    lang: str = "pt",
    exclude_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detect noise, blur/defocus, and true edge overshoot halos (noise-discounted & step-edge safe).

    Execution order:
      1. Estimate noise sigma & directional coherence FIRST (honoring ``exclude_mask``).
      2. Compute calibrated blur/defocus metrics (independent of strong-edge count).
      3. Compute tangent-averaged, noise-discounted directional edge overshoot / halo risk.
    """
    h, w = luma.shape
    if gx is None or gy is None:
        gx, gy, _ = sobel_gradients(luma, return_mag=False)

    excl, excl_1 = _prepare_exclude_mask(exclude_mask, (h, w))
    vp_size = viewport_size if viewport_size is not None else (w, h)
    low_label = "Low" if lang == "en" else "Baixo"

    # Handle degenerate all-excluded mask safely
    if excl is not None and np.all(excl):
        center = (w // 2, h // 2)
        return {
            "score": 0.0,
            "risk_level": low_label,
            "risk_level_en": "Low",
            "hf_gradient_ratio": 0.0,
            "overshoot_edge_pct": 0.0,
            "edge_clip_pct": 0.0,
            "strong_edge_count": 0,
            "estimated_noise_sigma": 0.0,
            "estimated_noise_sigma_255": 0.0,
            "noise_sigma_255": 0.0,
            "isotropic_noise_sigma_255": 0.0,
            "edge_coherence": 0.0,
            "non_edge_coherence": 0.0,
            "noise_level": "none",
            "noise_detected": False,
            "noise_dominated": False,
            "blur_score": 0.0,
            "blur_level": "none",
            "blur_detected": False,
            "blur_measurable": False,
            "local_sharpness": 0.0,
            "hf_energy_ratio": 0.0,
            "edge_transition_width_px": 0.0,
            "edge_laplacian_variance": 0.0,
            "blur_edge_count": 0,
            "hotspot_xy": center,
            "hotspot_native_xy": map_hotspot_to_native(center, (w, h), vp_size),
        }

    # ------------------------------------------------------------------
    # Step 1: Estimate noise & coherence FIRST (before halo or blur)
    # ------------------------------------------------------------------
    strong_edges = grad_mag > np.float32(0.08)
    if excl_1 is not None:
        strong_edges = strong_edges & (~excl_1)
    edge_count = int(strong_edges.sum())

    noise_sigma = estimate_noise_sigma(luma, strong_edges, exclude_mask=excl)
    noise_sigma_255 = noise_sigma * 255.0
    edge_coherence, non_edge_coherence = _compute_coherence_metrics(
        gx, gy, strong_edges, excl_1=excl_1
    )

    if excl_1 is not None:
        valid_inner = ~excl_1
        mean_grad_all = float(grad_mag[valid_inner].mean()) if np.any(valid_inner) else 0.0
    else:
        mean_grad_all = float(grad_mag.mean())

    noise_info = _classify_noise(
        noise_sigma,
        noise_sigma_255,
        edge_coherence,
        non_edge_coherence,
        mean_grad_all,
    )
    noise_dominated = bool(noise_info["noise_dominated"])

    # ------------------------------------------------------------------
    # Step 2: Compute calibrated blur / defocus metrics
    # ------------------------------------------------------------------
    blur_info = _compute_blur_metrics(
        luma,
        gx,
        gy,
        grad_mag,
        lap,
        noise_sigma,
        excl=excl,
        excl_1=excl_1,
    )

    # ------------------------------------------------------------------
    # Step 3: Directional overshoot / halo detection (noise-discounted)
    # ------------------------------------------------------------------
    if edge_count < 50:
        if excl is not None:
            zero_heat = np.zeros((h, w), dtype=np.float32)
            center = _find_hotspot_integral(zero_heat, exclude_mask=excl)
        else:
            center = (w // 2, h // 2)
        notes_early: list[str] = []
        if noise_dominated:
            notes_early.append(
                f"Noise-dominated high-frequency signal (sigma={noise_sigma:.4f}, coherence={edge_coherence:.2f}): "
                "apparent edge density reflects isotropic noise/grain rather than coherent scene detail."
            )
        elif noise_info["noise_detected"]:
            notes_early.append(
                f"Isotropic noise detected (level={noise_info['noise_level']}, "
                f"sigma={noise_info['noise_sigma_255']:.2f}/255, non_edge_coherence={non_edge_coherence:.2f})."
            )
        if blur_info["blur_detected"]:
            notes_early.append(
                f"Blur/defocus detected (level={blur_info['blur_level']}, score={blur_info['blur_score']:.1f}, "
                f"width={blur_info['edge_transition_width_px']:.2f}px, hf_ratio={blur_info['hf_energy_ratio']:.3f})."
            )
        res_early: dict[str, Any] = {
            "score": 0.0,
            "risk_level": low_label,
            "risk_level_en": "Low",
            "hf_gradient_ratio": 0.0,
            "overshoot_edge_pct": 0.0,
            "edge_clip_pct": 0.0,
            "strong_edge_count": edge_count,
            "estimated_noise_sigma": round(noise_sigma, 4),
            "estimated_noise_sigma_255": round(noise_sigma_255, 2),
            "edge_coherence": round(edge_coherence, 3),
            **noise_info,
            **blur_info,
            "hotspot_xy": center,
            "hotspot_native_xy": map_hotspot_to_native(center, (w, h), vp_size),
        }
        if notes_early:
            res_early["note"] = " ".join(notes_early)
            res_early["notes"] = notes_early
        return res_early

    ey, ex = np.nonzero(strong_edges)
    abs_lap_e = np.abs(lap[ey, ex])
    hf_ratio = float(np.mean(abs_lap_e) / (np.mean(grad_mag[ey, ex]) + 1e-6))

    # Tangent-averaged directional edge-normal overshoot check evaluated ONLY on strong_edges.
    # Averaging 3 samples along the edge tangent (t=-1, 0, +1) at each normal step k preserves
    # spatially coherent sharpening halos while cutting isotropic noise variance by 3x.
    inv_mag = np.float32(1.0) / np.maximum(grad_mag[ey, ex], np.float32(1e-6))
    ux = gx[ey, ex] * inv_mag
    uy = gy[ey, ex] * inv_mag
    del inv_mag
    tx = -uy
    ty = ux

    sample_valid = np.ones(ey.shape[0], dtype=np.bool_)

    def _sample_tangent(k: int) -> np.ndarray:
        bx = ex + k * ux
        by = ey + k * uy
        sx0 = np.clip(np.rint(bx).astype(np.intp), 0, w - 1)
        sy0 = np.clip(np.rint(by).astype(np.intp), 0, h - 1)
        sxm = np.clip(np.rint(bx - tx).astype(np.intp), 0, w - 1)
        sym = np.clip(np.rint(by - ty).astype(np.intp), 0, h - 1)
        sxp = np.clip(np.rint(bx + tx).astype(np.intp), 0, w - 1)
        syp = np.clip(np.rint(by + ty).astype(np.intp), 0, h - 1)
        if excl is not None:
            sample_valid[:] &= (~excl[sy0, sx0]) & (~excl[sym, sxm]) & (~excl[syp, sxp])
        return (luma[sy0, sx0] + luma[sym, sxm] + luma[syp, sxp]) * np.float32(1.0 / 3.0)

    # Sample along normal: -5..-3 dark plateau, -2..0 dark shoulder, 0..+2 bright shoulder, +3..+5 bright plateau
    p_m5 = _sample_tangent(-5)
    p_m4 = _sample_tangent(-4)
    p_m3 = _sample_tangent(-3)
    outer_lo = _median3(p_m5, p_m4, p_m3)
    ref_lo = np.minimum(outer_lo, np.maximum(p_m3, np.minimum(p_m4, p_m5)))
    del p_m5, p_m4, p_m3

    p_p3 = _sample_tangent(3)
    p_p4 = _sample_tangent(4)
    p_p5 = _sample_tangent(5)
    outer_hi = _median3(p_p3, p_p4, p_p5)
    ref_hi = np.maximum(outer_hi, np.minimum(p_p3, np.maximum(p_p4, p_p5)))
    del p_p3, p_p4, p_p5

    step = outer_hi - outer_lo
    del outer_hi, outer_lo

    p_0 = _sample_tangent(0)
    near_lo = np.minimum(p_0, np.minimum(_sample_tangent(-1), _sample_tangent(-2)))
    near_hi = np.maximum(p_0, np.maximum(_sample_tangent(1), _sample_tangent(2)))
    del p_0, ux, uy, tx, ty

    # Discount estimated noise BEFORE overshoot thresholds so weak/moderate noise (e.g. sigma=4..10)
    # never produces false-positive oversharpening halos.
    noise_margin = np.float32(1.8 * noise_sigma)
    os_hi = np.maximum(np.float32(0.0), near_hi - ref_hi - noise_margin)
    os_lo = np.maximum(np.float32(0.0), ref_lo - near_lo - noise_margin)
    del ref_hi, ref_lo

    noise_floor = np.float32(max(0.025, 2.2 * noise_sigma))
    valid_step = sample_valid & (step > np.float32(max(0.06, 3.0 * noise_sigma)))
    rel_sum = (os_hi + os_lo) / np.maximum(step, np.float32(0.06))

    # True bipolar halo OR strong one-sided halo when opposite side hits 0/1 clip
    bipolar_halo = (
        valid_step
        & (os_hi > noise_floor)
        & (os_lo > noise_floor)
        & (rel_sum > np.float32(0.14))
    )
    clipped_one_sided_halo = (
        valid_step
        & (step > np.float32(max(0.12, 4.0 * noise_sigma)))
        & (
            ((os_hi > np.float32(max(0.045, 2.8 * noise_sigma))) & (near_lo <= np.float32(0.015)))
            | ((os_lo > np.float32(max(0.045, 2.8 * noise_sigma))) & (near_hi >= np.float32(0.985)))
        )
    )
    # Strong local overshoot peaking sharply on either side with opposing dip/peak above noise floor
    opp_floor = np.float32(max(0.012, 1.2 * noise_sigma))
    asymmetric_halo = (
        valid_step
        & (
            ((os_hi > np.float32(max(0.055, 3.0 * noise_sigma))) & (os_lo > opp_floor))
            | ((os_lo > np.float32(max(0.055, 3.0 * noise_sigma))) & (os_hi > opp_floor))
        )
        & (rel_sum > np.float32(0.18))
    )

    is_overshoot = bipolar_halo | clipped_one_sided_halo | asymmetric_halo
    del bipolar_halo, clipped_one_sided_halo, asymmetric_halo, valid_step, os_hi, os_lo, step, rel_sum
    eval_edge_count = int(sample_valid.sum()) if excl is not None else edge_count
    del sample_valid
    # Suppress overshoot false positives when image is dominated by random isotropic noise
    if noise_dominated or eval_edge_count == 0:
        overshoot_pct = 0.0
        is_overshoot = np.zeros_like(is_overshoot)
    else:
        overshoot_pct = float(100.0 * is_overshoot.sum() / max(1, eval_edge_count))

    if excl is not None:
        valid_luma = luma[~excl]
        global_extreme_frac = float(((valid_luma <= 0.01) | (valid_luma >= 0.99)).mean()) if valid_luma.size else 0.0
        del valid_luma
    else:
        global_extreme_frac = float(((luma <= 0.01) | (luma >= 0.99)).mean())

    clipped_halo = is_overshoot & ((near_lo <= np.float32(0.008)) | (near_hi >= np.float32(0.992)))
    del near_lo, near_hi
    raw_clip_pct = float(100.0 * clipped_halo.sum() / max(1, eval_edge_count))
    del clipped_halo
    edge_clip_pct = raw_clip_pct * (0.25 if global_extreme_frac > 0.35 else 1.0)

    # Gate HF contribution by actual overshoot presence so clean crisp step edges stay Low
    os_gate = min(1.0, overshoot_pct / 4.0)
    comp_hf = max(0.0, min(1.0, (hf_ratio - 0.62) / 0.45)) * os_gate
    comp_os = max(0.0, min(1.0, overshoot_pct / 22.0))
    comp_clip = max(0.0, min(1.0, edge_clip_pct / 10.0))
    score = round(100.0 * (0.15 * comp_hf + 0.60 * comp_os + 0.25 * comp_clip), 2)

    if score >= 52.0 or overshoot_pct >= 18.0:
        risk_pt, risk_en = "Alto", "High"
    elif score >= 28.0 or overshoot_pct >= 8.0:
        risk_pt, risk_en = "Moderado", "Moderate"
    else:
        risk_pt, risk_en = "Baixo", "Low"
    risk_label = risk_en if lang == "en" else risk_pt

    # Where the overshoot sits: leaf cutouts and pixel textures pack strong edges tightly.
    dense_share = two_tone_share = None
    if is_overshoot.any():
        tile = 16
        rows_n, cols_n = -(-h // tile), -(-w // tile)
        counts = np.zeros((rows_n, cols_n), dtype=np.int64)
        np.add.at(counts, (ey // tile, ex // tile), 1)
        area = np.outer(
            np.minimum(tile, h - np.arange(rows_n) * tile), np.minimum(tile, w - np.arange(cols_n) * tile)
        )
        dense = counts >= _DENSE_TILE_EDGE_FRACTION * area
        dense_share = round(float(100.0 * dense[ey[is_overshoot] // tile, ex[is_overshoot] // tile].mean()), 2)
        two_tone_share = _two_tone_share(luma, ey[is_overshoot], ex[is_overshoot])

    # Build heat map and locate optimal hotspot via O(H*W) 2D integral image
    heat = np.zeros((h, w), dtype=np.float32)
    heat[ey, ex] = abs_lap_e * (np.float32(1.0) + np.float32(3.0) * is_overshoot.astype(np.float32))
    del abs_lap_e, is_overshoot, ey, ex
    best_xy = _find_hotspot_integral(heat, exclude_mask=excl)
    del heat
    native_xy = map_hotspot_to_native(best_xy, (w, h), vp_size)

    notes: list[str] = []
    if noise_dominated:
        notes.append(
            f"Noise-dominated high-frequency signal (sigma={noise_sigma:.4f}, coherence={edge_coherence:.2f}): "
            "apparent edge density reflects isotropic noise/grain rather than coherent scene detail."
        )
    elif noise_info["noise_detected"]:
        notes.append(
            f"Isotropic noise detected (level={noise_info['noise_level']}, "
            f"sigma={noise_info['noise_sigma_255']:.2f}/255, non_edge_coherence={non_edge_coherence:.2f})."
        )
    if blur_info["blur_detected"]:
        notes.append(
            f"Blur/defocus detected (level={blur_info['blur_level']}, score={blur_info['blur_score']:.1f}, "
            f"width={blur_info['edge_transition_width_px']:.2f}px, hf_ratio={blur_info['hf_energy_ratio']:.3f})."
        )
    if global_extreme_frac > 0.35:
        notes.append(
            "High flat pure-white/black background ratio (diagram/UI); verify edge metrics visually."
        )
    if hf_ratio >= 0.85 and edge_clip_pct < 1.5 and not noise_dominated:
        notes.append(
            "Crisp high-frequency edge signature with low clipping: check native 3x zoom crop to distinguish "
            "artificial oversharpening from pixel art, cel-shading ink outlines, or retro dithering."
        )

    result: dict[str, Any] = {
        "score": float(score),
        "risk_level": risk_label,
        "risk_level_en": risk_en,
        "hf_gradient_ratio": round(hf_ratio, 3),
        "overshoot_edge_pct": round(overshoot_pct, 2),
        "edge_clip_pct": round(edge_clip_pct, 2),
        "strong_edge_count": edge_count,
        "overshoot_in_dense_texture_pct": dense_share,
        "overshoot_in_two_tone_areas_pct": two_tone_share,
        "estimated_noise_sigma": round(noise_sigma, 4),
        "estimated_noise_sigma_255": round(noise_sigma_255, 2),
        "edge_coherence": round(edge_coherence, 3),
        **noise_info,
        **blur_info,
        "hotspot_xy": best_xy,
        "hotspot_native_xy": native_xy,
    }
    if notes:
        result["note"] = " ".join(notes)
        result["notes"] = notes
    return result
