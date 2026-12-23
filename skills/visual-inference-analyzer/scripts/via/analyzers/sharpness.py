"""Oversharpening halo detection (step-edge safe), noise-vs-detail separation, and fast integral hotspot."""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import gaussian_blur, sobel_gradients


def estimate_noise_sigma(luma: np.ndarray, strong_edges: np.ndarray | None = None) -> float:
    """Immerkaer (1996) separable 3x3 MAD noise estimator in [0, 1] luminance units.

    Uses the separable kernel [1, -2, 1]^T * [1, -2, 1] (L2 norm = 6) with robust MAD
    scaling (sigma = MAD / (6 * 0.67448975)). Excludes strong edges when they occupy
    less than half the frame so sharp geometry does not bias the noise estimate.
    """
    h, w = luma.shape
    if h < 3 or w < 3:
        return 0.0

    # Separable 1D [1, -2, 1] vertically then horizontally
    v = luma[:-2, :] - np.float32(2.0) * luma[1:-1, :] + luma[2:, :]
    resp = np.abs(v[:, :-2] - np.float32(2.0) * v[:, 1:-1] + v[:, 2:])
    del v

    if strong_edges is not None:
        interior_edges = strong_edges[1:-1, 1:-1]
        non_edge = ~interior_edges
        # Only mask out edges if enough flat/non-edge area remains (>= 35% of frame)
        if int(non_edge.sum()) >= max(64, int(0.35 * resp.size)):
            sample = resp[non_edge]
        else:
            sample = resp.ravel()
    else:
        sample = resp.ravel()

    if sample.size == 0:
        return 0.0

    mad = float(np.median(sample))
    sigma = mad / (6.0 * 0.67448975)
    return float(max(0.0, sigma))


def compute_edge_coherence(gx: np.ndarray, gy: np.ndarray) -> float:
    """Energy-weighted Structure Tensor Coherence in [0, 1].

    Coherent edges/outlines -> ~0.7-1.0; isotropic random noise/dithering -> ~0.05-0.25.
    """
    h, w = gx.shape
    if h < 3 or w < 3:
        return 0.0

    jxx = gaussian_blur(gx * gx, 1.5)
    jyy = gaussian_blur(gy * gy, 1.5)
    jxy = gaussian_blur(gx * gy, 1.5)

    trace = jxx + jyy
    energy_sum = float(trace.sum(dtype=np.float64))
    if energy_sum <= 1e-9:
        return 0.0

    diff = jxx - jyy
    del jxx, jyy
    num = diff * diff + np.float32(4.0) * (jxy * jxy)
    del diff, jxy

    # C = ((Jxx - Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy + eps)^2
    denom = trace + np.float32(1e-8)
    coherence_map = num / (denom * denom)
    weighted = float(np.sum(coherence_map * trace, dtype=np.float64) / energy_sum)
    return float(max(0.0, min(1.0, weighted)))


def _median3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Fast branchless elementwise median of 3 float32 arrays."""
    return (a + b + c) - np.minimum(np.minimum(a, b), c) - np.maximum(np.maximum(a, b), c)


def _find_hotspot_integral(heat: np.ndarray) -> tuple[int, int]:
    """Exact O(H*W) 2D summed-area-table hotspot finder including right/bottom borders."""
    h, w = heat.shape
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


def compute_oversharpening(
    luma: np.ndarray,
    grad_mag: np.ndarray,
    lap: np.ndarray,
    *,
    gx: np.ndarray | None = None,
    gy: np.ndarray | None = None,
    viewport_size: tuple[int, int] | None = None,
    lang: str = "pt",
) -> dict[str, Any]:
    """Detect true edge overshoot halos (zero false positive on clean step edges) + noise separation."""
    h, w = luma.shape
    if gx is None or gy is None:
        gx, gy, _ = sobel_gradients(luma, return_mag=False)

    strong_edges = grad_mag > np.float32(0.08)
    edge_count = int(strong_edges.sum())

    noise_sigma = estimate_noise_sigma(luma, strong_edges)
    noise_sigma_255 = noise_sigma * 255.0
    edge_coherence = compute_edge_coherence(gx, gy)
    mean_grad_all = float(grad_mag.mean())

    noise_dominated = bool(
        (noise_sigma >= 0.025 and edge_coherence < 0.35)
        or (
            noise_sigma >= 0.04
            and edge_coherence < 0.48
            and (noise_sigma / max(mean_grad_all, 1e-4)) > 0.45
        )
    )

    vp_size = viewport_size if viewport_size is not None else (w, h)
    low_label = "Low" if lang == "en" else "Baixo"

    if edge_count < 50:
        center = (w // 2, h // 2)
        return {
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
            "noise_dominated": noise_dominated,
            "hotspot_xy": center,
            "hotspot_native_xy": map_hotspot_to_native(center, (w, h), vp_size),
        }

    abs_lap = np.abs(lap)
    hf_ratio = float(np.mean(abs_lap[strong_edges]) / (np.mean(grad_mag[strong_edges]) + 1e-6))

    # Directional edge-normal overshoot check evaluated ONLY on strong_edges pixels.
    # For a clean monotonic step edge (e.g., checkerboard, UI, pixel art), luma near the
    # edge stays strictly within [outer_lo, outer_hi], giving 0.0% overshoot.
    # For a real UnsharpMask / sharpening halo, luma peaks above outer_hi on the bright
    # side and/or dips below outer_lo on the dark side.
    ey, ex = np.nonzero(strong_edges)
    inv_mag = np.float32(1.0) / np.maximum(grad_mag[ey, ex], np.float32(1e-6))
    ux = gx[ey, ex] * inv_mag
    uy = gy[ey, ex] * inv_mag

    def _sample(k: int) -> np.ndarray:
        sx = np.clip(np.rint(ex + k * ux).astype(np.intp), 0, w - 1)
        sy = np.clip(np.rint(ey + k * uy).astype(np.intp), 0, h - 1)
        return luma[sy, sx]

    # Sample along normal: -5..-3 dark plateau, -2..0 dark shoulder, 0..+2 bright shoulder, +3..+5 bright plateau
    p_m5 = _sample(-5)
    p_m4 = _sample(-4)
    p_m3 = _sample(-3)
    p_m2 = _sample(-2)
    p_m1 = _sample(-1)
    p_0 = luma[ey, ex]
    p_p1 = _sample(1)
    p_p2 = _sample(2)
    p_p3 = _sample(3)
    p_p4 = _sample(4)
    p_p5 = _sample(5)

    # Outer plateaus: median of 3 outer samples resists isolated texture spikes while
    # also rejecting thin 1-4px strokes (where outer_hi drops back to outer_lo).
    outer_lo = _median3(p_m5, p_m4, p_m3)
    outer_hi = _median3(p_p3, p_p4, p_p5)
    step = outer_hi - outer_lo

    # Also compare against immediate plateau boundary (p_p3, p_m3) to ensure monotonicity
    # on smooth ramps/gradients (where outer_hi > near_hi so overshoot <= 0).
    ref_hi = np.maximum(outer_hi, np.minimum(p_p3, np.maximum(p_p4, p_p5)))
    ref_lo = np.minimum(outer_lo, np.maximum(p_m3, np.minimum(p_m4, p_m5)))

    near_hi = np.maximum(p_0, np.maximum(p_p1, p_p2))
    near_lo = np.minimum(p_0, np.minimum(p_m1, p_m2))

    os_hi = np.maximum(np.float32(0.0), near_hi - ref_hi)
    os_lo = np.maximum(np.float32(0.0), ref_lo - near_lo)

    # Require genuine directional step (outer_hi > outer_lo) and overshoot exceeding noise floor
    noise_floor = np.float32(max(0.025, 2.2 * noise_sigma))
    valid_step = step > np.float32(0.06)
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
        & (step > np.float32(0.12))
        & (
            ((os_hi > np.float32(max(0.045, 2.8 * noise_sigma))) & (near_lo <= np.float32(0.015)))
            | ((os_lo > np.float32(max(0.045, 2.8 * noise_sigma))) & (near_hi >= np.float32(0.985)))
        )
    )
    # Also detect strong local overshoot peaking sharply (>0.055 and >18% of step) on either side
    # when the other side shows at least a small opposing dip/peak (>0.012)
    asymmetric_halo = (
        valid_step
        & (
            ((os_hi > np.float32(max(0.055, 3.0 * noise_sigma))) & (os_lo > np.float32(0.012)))
            | ((os_lo > np.float32(max(0.055, 3.0 * noise_sigma))) & (os_hi > np.float32(0.012)))
        )
        & (rel_sum > np.float32(0.18))
    )

    is_overshoot = bipolar_halo | clipped_one_sided_halo | asymmetric_halo
    # Suppress overshoot false positives when image is dominated by random isotropic noise
    if noise_dominated:
        overshoot_pct = 0.0
        is_overshoot = np.zeros_like(is_overshoot)
    else:
        overshoot_pct = float(100.0 * is_overshoot.sum() / max(1, edge_count))

    global_extreme_frac = float(((luma <= 0.01) | (luma >= 0.99)).mean())
    clipped_halo = is_overshoot & ((near_lo <= np.float32(0.008)) | (near_hi >= np.float32(0.992)))
    raw_clip_pct = float(100.0 * clipped_halo.sum() / max(1, edge_count))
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

    # Build heat map and locate optimal hotspot via O(H*W) 2D integral image
    heat = np.zeros((h, w), dtype=np.float32)
    heat[ey, ex] = abs_lap[ey, ex] * (np.float32(1.0) + np.float32(3.0) * is_overshoot.astype(np.float32))
    best_xy = _find_hotspot_integral(heat)
    native_xy = map_hotspot_to_native(best_xy, (w, h), vp_size)

    notes: list[str] = []
    if noise_dominated:
        notes.append(
            f"Noise-dominated high-frequency signal (sigma={noise_sigma:.4f}, coherence={edge_coherence:.2f}): "
            "apparent edge density reflects isotropic noise/grain rather than coherent scene detail."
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
        "score": score,
        "risk_level": risk_label,
        "risk_level_en": risk_en,
        "hf_gradient_ratio": round(hf_ratio, 3),
        "overshoot_edge_pct": round(overshoot_pct, 2),
        "edge_clip_pct": round(edge_clip_pct, 2),
        "strong_edge_count": edge_count,
        "estimated_noise_sigma": round(noise_sigma, 4),
        "estimated_noise_sigma_255": round(noise_sigma_255, 2),
        "edge_coherence": round(edge_coherence, 3),
        "noise_dominated": noise_dominated,
        "hotspot_xy": best_xy,
        "hotspot_native_xy": native_xy,
    }
    if notes:
        result["note"] = " ".join(notes)
        result["notes"] = notes
    return result
