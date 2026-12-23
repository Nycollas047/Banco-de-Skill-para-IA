"""Photometric, tonal entropy, Otsu bimodality, light-flow, clipping, and color analysis."""

from __future__ import annotations

from typing import Any

import numpy as np


def otsu_threshold_detailed(luma_u8: np.ndarray) -> tuple[int, bool, float]:
    """Compute Otsu threshold with midpoint tie-breaking, uniform guard, and bimodality eta.

    Returns (threshold, is_uniform, bimodality_eta).
    Convention: dark class is ``luma_u8 <= threshold``, bright class is ``luma_u8 > threshold``.
    For uniform images (zero variance), returns ``(int(luma_u8.flat[0]), True, 0.0)`` so that
    ``luma_u8 > threshold`` cleanly produces 0.0% bright pixels with ``otsu_uniform=True``.
    """
    hist = np.bincount(luma_u8.ravel(), minlength=256).astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 128, True, 0.0

    probs = hist / total
    bins = np.arange(256, dtype=np.float64)
    global_mean = float(np.sum(probs * bins))
    total_var = float(np.sum(probs * ((bins - global_mean) ** 2)))

    if total_var <= 1e-12:
        val = int(luma_u8.flat[0]) if luma_u8.size > 0 else 0
        return val, True, 0.0

    w0 = np.cumsum(probs)
    w1 = 1.0 - w0
    cum_m = np.cumsum(probs * bins)
    denom = w0 * w1
    valid = denom > 1e-12

    var_between = np.zeros(256, dtype=np.float64)
    var_between[valid] = ((global_mean * w0[valid] - cum_m[valid]) ** 2) / denom[valid]

    max_vb = float(var_between.max())
    if max_vb <= 1e-12:
        val = int(luma_u8.flat[0]) if luma_u8.size > 0 else 0
        return val, True, 0.0

    # Midpoint tie-breaking across tied argmax bins (e.g., bimodal valleys)
    tied = np.flatnonzero(var_between >= max_vb * (1.0 - 1e-12))
    otsu_t = int(round(0.5 * (int(tied[0]) + int(tied[-1]))))
    eta = float(max(0.0, min(1.0, max_vb / total_var)))
    return otsu_t, False, round(eta, 4)


def otsu_threshold(luma_u8: np.ndarray) -> int:
    """Backward-compatible Otsu threshold returning integer bin in [0, 255]."""
    t, _, _ = otsu_threshold_detailed(luma_u8)
    return t


def _compute_warm_cool_spread(rgb: np.ndarray, luma_u8: np.ndarray) -> float:
    """Per-cell exposure-normalized warmth std to detect local warm/cool contrast."""
    h, w = luma_u8.shape
    cols = max(1, min(8, w))
    rows = max(1, min(6, h))
    if cols * rows <= 1:
        return 0.0

    cell_warmths = np.empty(rows * cols, dtype=np.float64)
    idx = 0
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = max(y0 + 1, int(round((r + 1) * h / rows)))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = max(x0 + 1, int(round((c + 1) * w / cols)))
            r_m = float(rgb[y0:y1, x0:x1, 0].mean())
            b_m = float(rgb[y0:y1, x0:x1, 2].mean())
            l_m = max(float(luma_u8[y0:y1, x0:x1].mean()), 12.75)
            cell_warmths[idx] = (r_m - b_m) / l_m
            idx += 1
    return round(float(cell_warmths.std()), 3)


def compute_light_entropy_color(
    rgb: np.ndarray,
    luma: np.ndarray,
    *,
    luma_u8: np.ndarray | None = None,
    sparse_cells_pct: float | None = None,
    lang: str = "pt",
) -> tuple[dict[str, Any], int]:
    """Fast uint8-direct tonal, entropy, Otsu bimodality, light-flow, clipping, and color metrics."""
    if luma_u8 is None:
        luma_u8 = np.clip(np.rint(luma * 255.0), 0.0, 255.0).astype(np.uint8)

    hist = np.bincount(luma_u8.ravel(), minlength=256).astype(np.float64)
    total = max(1.0, float(hist.sum()))
    probs = hist / total
    nz = probs > 0.0
    # + 0.0 prevents JSON '-0.0' on uniform images
    entropy_bits = float(-np.sum(probs[nz] * np.log2(probs[nz]))) + 0.0

    otsu_t, otsu_uniform, otsu_eta = otsu_threshold_detailed(luma_u8)
    # Matches Otsu class definition: dark <= otsu_t, bright > otsu_t
    binary_bright_pct = 0.0 if otsu_uniform else float(100.0 * hist[otsu_t + 1 :].sum() / total)

    # Histogram-derived percentiles (eliminates np.percentile float32 copy & partition!)
    cdf = np.cumsum(probs)
    p01_b, p05_b, p50_b, p95_b, p99_b = np.searchsorted(
        cdf, [0.01, 0.05, 0.50, 0.95, 0.99], side="left"
    )
    p01 = float(min(255, p01_b)) / 255.0
    p05 = float(min(255, p05_b)) / 255.0
    p50 = float(min(255, p50_b)) / 255.0
    p95 = float(min(255, p95_b)) / 255.0
    p99 = float(min(255, p99_b)) / 255.0
    effective_contrast = float(p95 - p05)

    bins = np.arange(256, dtype=np.float64)
    mean_luma_255 = float(np.sum(probs * bins))
    mean_luma = mean_luma_255 / 255.0

    # Histogram-derived clipping & S/M/H zones (O(256), zero extra full-frame scans!)
    crushed_blacks_pct = float(100.0 * hist[:8].sum() / total)       # ~ luma < 0.03
    blown_highlights_pct = float(100.0 * hist[248:].sum() / total)   # ~ luma > 0.97
    shadows_pct = float(100.0 * hist[:64].sum() / total)             # luma < 0.25
    midtones_pct = float(100.0 * hist[64:192].sum() / total)         # 0.25 <= luma <= 0.75
    highlights_pct = float(100.0 * hist[192:].sum() / total)         # luma > 0.75

    if p50 < 0.30 and shadows_pct >= 50.0:
        key_type = "low_key"
    elif p50 > 0.70 and highlights_pct >= 45.0:
        key_type = "high_key"
    else:
        key_type = "mid_key"

    # uint8-direct saturation & per-channel clipping (eliminates 3-channel float32 copy!)
    r_ch = rgb[:, :, 0]
    g_ch = rgb[:, :, 1]
    b_ch = rgb[:, :, 2]

    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    chroma = (cmax - cmin).astype(np.float32)

    # Gate near-black pixels (cmax > 12, ~0.05) so 8-bit dark noise like RGB(1,0,0) doesn't read 1.0
    sat_mask = cmax > 12
    sat_vals = np.zeros(chroma.shape, dtype=np.float32)
    np.divide(chroma, np.maximum(cmax, np.uint8(1)), out=sat_vals, where=sat_mask)
    mean_sat = float(sat_vals.mean())
    chroma_weighted_sat = float(chroma.sum(dtype=np.float64) / max(float(cmax.sum(dtype=np.float64)), 1.0))

    ch_hi_r = float(100.0 * (r_ch >= 254).mean())
    ch_hi_g = float(100.0 * (g_ch >= 254).mean())
    ch_hi_b = float(100.0 * (b_ch >= 254).mean())
    any_ch_hi = float(100.0 * (cmax >= 254).mean())

    ch_lo_r = float(100.0 * (r_ch <= 1).mean())
    ch_lo_g = float(100.0 * (g_ch <= 1).mean())
    ch_lo_b = float(100.0 * (b_ch <= 1).mean())
    any_ch_lo = float(100.0 * (cmin <= 1).mean())

    # Exposure-normalized warmth + legacy raw R-B warmth + per-cell warm/cool spread
    r_mean_255 = float(r_ch.mean())
    b_mean_255 = float(b_ch.mean())
    raw_warmth = (r_mean_255 - b_mean_255) / 255.0
    norm_warmth = (r_mean_255 - b_mean_255) / max(mean_luma_255, 12.75)
    warm_cool_spread = _compute_warm_cool_spread(rgb, luma_u8)

    if norm_warmth > 0.08:
        temp_pt, temp_en = "Quente", "Warm"
    elif norm_warmth < -0.08:
        temp_pt, temp_en = "Fria", "Cool"
    else:
        temp_pt, temp_en = "Neutra", "Neutral"

    temp_label = temp_en if lang == "en" else temp_pt

    flags: list[str] = []
    if crushed_blacks_pct >= 12.0:
        flags.append("crushed_blacks")
    if blown_highlights_pct >= 6.0:
        flags.append("blown_highlights")
    if any_ch_hi >= 6.0 and blown_highlights_pct < 6.0:
        flags.append("channel_highlight_clipping")
    if effective_contrast < 0.35:
        flags.append("low_contrast_flat")
    if entropy_bits < 5.2:
        flags.append("low_tonal_entropy")
    elif entropy_bits < 6.0:
        flags.append("moderate_tonal_entropy")

    unbalanced_lf = (
        midtones_pct > 90.0
        or (shadows_pct > 75.0 and highlights_pct < 2.0)
        or (highlights_pct > 75.0 and shadows_pct < 2.0)
    )
    if unbalanced_lf:
        flags.append("unbalanced_light_flow")

    if abs(norm_warmth) < 0.04 and warm_cool_spread < 0.06:
        flags.append("flat_temperature")

    if mean_sat > 0.62:
        flags.append("very_high_saturation")
    elif mean_sat < 0.14:
        flags.append("desaturated_palette")

    if sparse_cells_pct is not None and sparse_cells_pct > 40.0:
        flags.append("high_sparse_area")

    diag: dict[str, Any] = {
        "entropy_bits": round(entropy_bits, 2) + 0.0,
        "otsu_threshold": otsu_t,
        "otsu_uniform": otsu_uniform,
        "otsu_bimodality_eta": otsu_eta,
        "binary_bright_pct": round(binary_bright_pct, 2),
        "mean_luma": round(mean_luma, 3),
        "median_luma": round(p50, 3),
        "percentiles_luma": {
            "p01": round(p01, 3),
            "p05": round(p05, 3),
            "p50": round(p50, 3),
            "p95": round(p95, 3),
            "p99": round(p99, 3),
        },
        "effective_contrast_p95_p05": round(effective_contrast, 3),
        "key_type": key_type,
        "light_flow_zones_pct": {
            "shadows": round(shadows_pct, 2),
            "midtones": round(midtones_pct, 2),
            "highlights": round(highlights_pct, 2),
        },
        "crushed_blacks_pct": round(crushed_blacks_pct, 2),
        "blown_highlights_pct": round(blown_highlights_pct, 2),
        "channel_highlight_clip_pct": {
            "r": round(ch_hi_r, 2),
            "g": round(ch_hi_g, 2),
            "b": round(ch_hi_b, 2),
            "any": round(any_ch_hi, 2),
        },
        "channel_shadow_clip_pct": {
            "r": round(ch_lo_r, 2),
            "g": round(ch_lo_g, 2),
            "b": round(ch_lo_b, 2),
            "any": round(any_ch_lo, 2),
        },
        "color_temperature": temp_label,
        "color_temperature_en": temp_en,
        "warmth_index_r_minus_b": round(raw_warmth, 3) + 0.0,
        "normalized_warmth_index": round(norm_warmth, 3) + 0.0,
        "warm_cool_spread": warm_cool_spread,
        "mean_saturation": round(mean_sat, 3),
        "chroma_weighted_saturation": round(chroma_weighted_sat, 3),
        "flags": flags,
    }
    return diag, otsu_t
