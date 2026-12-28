"""Photometric, tonal entropy, Otsu bimodality, light-flow, clipping, and color analysis."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _normalize_exclude_mask(
    exclude_mask: np.ndarray | None,
    expected_shape: tuple[int, int],
) -> np.ndarray | None:
    """Validate optional boolean exclude_mask (True = excluded); return None if absent or all-False."""
    if exclude_mask is None:
        return None
    mask = np.asarray(exclude_mask, dtype=np.bool_)
    if mask.shape != expected_shape:
        raise ValueError(
            f"exclude_mask shape {mask.shape} does not match expected image shape {expected_shape}."
        )
    if not bool(mask.any()):
        return None
    return mask


def _otsu_from_hist(hist: np.ndarray) -> tuple[int, bool, float]:
    """Compute Otsu threshold, uniform guard, and bimodality eta from a 256-bin histogram."""
    total = float(hist.sum())
    if total <= 0.0:
        return 128, True, 0.0

    probs = hist / total
    bins = np.arange(256, dtype=np.float64)
    global_mean = float(np.sum(probs * bins))
    total_var = float(np.sum(probs * ((bins - global_mean) ** 2)))

    if total_var <= 1e-12:
        nz = np.flatnonzero(hist)
        val = int(nz[0]) if nz.size > 0 else 0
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
        nz = np.flatnonzero(hist)
        val = int(nz[0]) if nz.size > 0 else 0
        return val, True, 0.0

    # Midpoint tie-breaking across tied argmax bins (e.g., bimodal valleys)
    tied = np.flatnonzero(var_between >= max_vb * (1.0 - 1e-12))
    otsu_t = int(round(0.5 * (int(tied[0]) + int(tied[-1]))))
    eta = float(max(0.0, min(1.0, max_vb / total_var)))
    return otsu_t, False, round(eta, 4)


def otsu_threshold_detailed(
    luma_u8: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
) -> tuple[int, bool, float]:
    """Compute Otsu threshold with midpoint tie-breaking, uniform guard, and bimodality eta.

    Returns (threshold, is_uniform, bimodality_eta).
    Convention: dark class is ``luma_u8 <= threshold``, bright class is ``luma_u8 > threshold``.
    For uniform images (zero variance), returns ``(int(first_valid_pixel), True, 0.0)`` so that
    ``luma_u8 > threshold`` cleanly produces 0.0% bright pixels with ``otsu_uniform=True``.
    """
    exc = _normalize_exclude_mask(exclude_mask, luma_u8.shape)
    if exc is None:
        hist = np.bincount(luma_u8.ravel(), minlength=256).astype(np.float64)
    else:
        hist = np.bincount(luma_u8[~exc], minlength=256).astype(np.float64)
    return _otsu_from_hist(hist)


def otsu_threshold(
    luma_u8: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
) -> int:
    """Backward-compatible Otsu threshold returning integer bin in [0, 255]."""
    t, _, _ = otsu_threshold_detailed(luma_u8, exclude_mask=exclude_mask)
    return t


def _compute_warm_cool_spread(
    rgb: np.ndarray,
    luma_u8: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> float:
    """Per-cell exposure-normalized warmth std to detect local warm/cool contrast."""
    h, w = luma_u8.shape
    cols = max(1, min(8, w))
    rows = max(1, min(6, h))
    if cols * rows <= 1:
        return 0.0

    cell_warmths: list[float] = []
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = max(y0 + 1, int(round((r + 1) * h / rows)))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = max(x0 + 1, int(round((c + 1) * w / cols)))
            if valid_mask is None:
                r_m = float(rgb[y0:y1, x0:x1, 0].mean())
                b_m = float(rgb[y0:y1, x0:x1, 2].mean())
                l_m = max(float(luma_u8[y0:y1, x0:x1].mean()), 12.75)
            else:
                v_sub = valid_mask[y0:y1, x0:x1]
                if not bool(v_sub.any()):
                    continue
                r_m = float(rgb[y0:y1, x0:x1, 0][v_sub].mean())
                b_m = float(rgb[y0:y1, x0:x1, 2][v_sub].mean())
                l_m = max(float(luma_u8[y0:y1, x0:x1][v_sub].mean()), 12.75)
            cell_warmths.append((r_m - b_m) / l_m)
    if len(cell_warmths) <= 1:
        return 0.0
    return round(float(np.std(np.asarray(cell_warmths, dtype=np.float64))), 3)


def compute_light_entropy_color(
    rgb: np.ndarray,
    luma: np.ndarray,
    *,
    luma_u8: np.ndarray | None = None,
    sparse_cells_pct: float | None = None,
    lang: str = "pt",
    exclude_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], int]:
    """Fast uint8-direct tonal, entropy, Otsu bimodality, light-flow, clipping, and color metrics."""
    if luma_u8 is None:
        luma_u8 = np.clip(np.rint(luma * 255.0), 0.0, 255.0).astype(np.uint8)

    h, w = luma_u8.shape
    exc = _normalize_exclude_mask(exclude_mask, (h, w))
    valid_mask = None if exc is None else ~exc

    if valid_mask is None:
        hist = np.bincount(luma_u8.ravel(), minlength=256).astype(np.float64)
        valid_count = h * w
    else:
        valid_count = int(valid_mask.sum())
        if valid_count == 0:
            temp_pt, temp_en = "Neutra", "Neutral"
            temp_label = temp_en if lang == "en" else temp_pt
            empty_diag: dict[str, Any] = {
                "entropy_bits": 0.0,
                "entropy_scale": "0-8 bits (256 luma bins)",
                "otsu_threshold": 128,
                "otsu_uniform": True,
                "otsu_bimodality_eta": 0.0,
                "binary_bright_pct": 0.0,
                "mean_luma": 0.0,
                "median_luma": 0.0,
                "percentiles_luma": {
                    "p01": 0.0,
                    "p05": 0.0,
                    "p50": 0.0,
                    "p95": 0.0,
                    "p99": 0.0,
                },
                "effective_contrast_p95_p05": 0.0,
                "effective_contrast_p99_p01": 0.0,
                "p99_minus_p50": 0.0,
                "bright_accent_pct": 0.0,
                "dark_silhouette_candidate": False,
                "key_type": "mid_key",
                "light_flow_zones_pct": {
                    "shadows": 0.0,
                    "midtones": 0.0,
                    "highlights": 0.0,
                },
                "crushed_blacks_pct": 0.0,
                "blown_highlights_pct": 0.0,
                "channel_highlight_clip_pct": {"r": 0.0, "g": 0.0, "b": 0.0, "any": 0.0},
                "channel_shadow_clip_pct": {"r": 0.0, "g": 0.0, "b": 0.0, "any": 0.0},
                "color_temperature": temp_label,
                "color_temperature_en": temp_en,
                "warmth_index_r_minus_b": 0.0,
                "normalized_warmth_index": 0.0,
                "warm_cool_spread": 0.0,
                "mean_saturation": 0.0,
                "chroma_weighted_saturation": 0.0,
                "flags": [],
            }
            return empty_diag, 128
        hist = np.bincount(luma_u8[valid_mask], minlength=256).astype(np.float64)

    total = max(1.0, float(hist.sum()))
    probs = hist / total
    nz = probs > 0.0
    # + 0.0 prevents JSON '-0.0' on uniform images
    entropy_bits = float(-np.sum(probs[nz] * np.log2(probs[nz]))) + 0.0

    otsu_t, otsu_uniform, otsu_eta = _otsu_from_hist(hist)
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
    effective_contrast_p99_p01 = float(p99 - p01)
    p99_minus_p50 = float(p99 - p50)

    bins = np.arange(256, dtype=np.float64)
    mean_luma_255 = float(np.sum(probs * bins))
    mean_luma = mean_luma_255 / 255.0

    # Histogram-derived clipping, bright accents & S/M/H zones (O(256), zero extra full-frame scans!)
    crushed_blacks_pct = float(100.0 * hist[:8].sum() / total)       # ~ luma < 0.03
    blown_highlights_pct = float(100.0 * hist[248:].sum() / total)   # ~ luma > 0.97
    shadows_pct = float(100.0 * hist[:64].sum() / total)             # luma < 0.25
    midtones_pct = float(100.0 * hist[64:192].sum() / total)         # 0.25 <= luma <= 0.75
    highlights_pct = float(100.0 * hist[192:].sum() / total)         # luma > 0.75
    bright_accent_pct = float(100.0 * hist[153:].sum() / total)      # luma >= 0.60

    if p50 < 0.30 and shadows_pct >= 50.0:
        key_type = "low_key"
    elif p50 > 0.70 and highlights_pct >= 45.0:
        key_type = "high_key"
    else:
        key_type = "mid_key"

    # Intentional dark-silhouette / chiaroscuro cue (e.g. Hollow Knight, Limbo):
    # Low-key scene without massive highlight blow-out that either:
    # (a) exhibits strong P99-P01 contrast & P99-P50 lift backed by focal bright accents (0.5%-12%), or
    # (b) is deeply dark (>=75% shadows, p50<=0.15) with crisp small bright highlights (0.25%-12%).
    # Truly flat or broken-gamma darkened scenes have no bright focal accents and low P99-P01.
    dark_silhouette_candidate = bool(
        key_type == "low_key"
        and blown_highlights_pct < 6.0
        and (
            (
                shadows_pct >= 60.0
                and p50 < 0.25
                and 0.50 <= bright_accent_pct <= 12.0
                and effective_contrast_p99_p01 >= 0.50
                and p99_minus_p50 >= 0.40
            )
            or (
                shadows_pct >= 75.0
                and p50 <= 0.15
                and 0.25 <= highlights_pct <= 12.0
            )
        )
    )

    # uint8-direct saturation & per-channel clipping (eliminates 3-channel float32 copy!)
    if valid_mask is None:
        r_ch = rgb[:, :, 0]
        g_ch = rgb[:, :, 1]
        b_ch = rgb[:, :, 2]
    else:
        r_ch = rgb[:, :, 0][valid_mask]
        g_ch = rgb[:, :, 1][valid_mask]
        b_ch = rgb[:, :, 2][valid_mask]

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
    warm_cool_spread = _compute_warm_cool_spread(rgb, luma_u8, valid_mask=valid_mask)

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
    if effective_contrast < 0.35 and not dark_silhouette_candidate:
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
        "entropy_scale": "0-8 bits (256 luma bins)",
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
        "effective_contrast_p99_p01": round(effective_contrast_p99_p01, 3),
        "p99_minus_p50": round(p99_minus_p50, 3),
        "bright_accent_pct": round(bright_accent_pct, 2),
        "dark_silhouette_candidate": dark_silhouette_candidate,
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


def analyze_neutral_sample(
    rgb_u8: np.ndarray,
    *,
    point_pct: tuple[float, float] | None = None,
    box_pct: tuple[float, float, float, float] | None = None,
    radius_pct: float = 2.0,
    exclude_mask: np.ndarray | None = None,
    lang: str = "pt",
) -> dict[str, Any]:
    """Measure scene illumination temperature and green-magenta tint strictly from a user-specified neutral patch.

    Accepts either ``point_pct=(x_pct, y_pct)`` with ``radius_pct`` (default 2.0% of min image side)
    or ``box_pct=(x_pct, y_pct, w_pct, h_pct)`` in percentage coordinates [0, 100].
    Flags patches that are clipped, too dark, overly saturated (non-neutral surface), or empty as unreliable.
    """
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
        raise ValueError(f"Expected RGB uint8 array of shape (H, W, 3); got {rgb_u8.shape}.")
    h, w = rgb_u8.shape[:2]
    exc = _normalize_exclude_mask(exclude_mask, (h, w))

    if box_pct is None and point_pct is None:
        raise ValueError("Either point_pct=(x, y) or box_pct=(x, y, w, h) must be provided.")

    sample_mask = np.zeros((h, w), dtype=np.bool_)
    if box_pct is not None:
        xp, yp, wp, hp = [float(v) for v in box_pct]
        if not all(math.isfinite(v) for v in (xp, yp, wp, hp)):
            raise ValueError("box_pct values must be finite numbers.")
        if (
            xp < 0.0
            or yp < 0.0
            or wp <= 0.0
            or hp <= 0.0
            or (xp + wp) > 100.0 + 1e-6
            or (yp + hp) > 100.0 + 1e-6
        ):
            raise ValueError(
                f"box_pct must satisfy x,y>=0, w,h>0, x+w<=100, y+h<=100; got {box_pct!r}."
            )
        x0 = max(0, min(w - 1, int(round(w * xp / 100.0))))
        y0 = max(0, min(h - 1, int(round(h * yp / 100.0))))
        x1 = max(x0 + 1, min(w, int(round(w * (xp + wp) / 100.0))))
        y1 = max(y0 + 1, min(h, int(round(h * (yp + hp) / 100.0))))
        sample_mask[y0:y1, x0:x1] = True
        sample_mode = "box"
    else:
        assert point_pct is not None
        xp, yp = float(point_pct[0]), float(point_pct[1])
        rad_p = float(radius_pct)
        if not all(math.isfinite(v) for v in (xp, yp, rad_p)):
            raise ValueError("point_pct and radius_pct must be finite numbers.")
        if xp < 0.0 or xp > 100.0 or yp < 0.0 or yp > 100.0:
            raise ValueError(f"point_pct must be within [0, 100]; got {point_pct!r}.")
        if rad_p <= 0.0 or rad_p > 50.0:
            raise ValueError(f"radius_pct must be in (0, 50]; got {radius_pct!r}.")
        cx = (w - 1) * (xp / 100.0) if w > 1 else 0.0
        cy = (h - 1) * (yp / 100.0) if h > 1 else 0.0
        rad_px = max(1.0, min(w, h) * (rad_p / 100.0))
        x0 = max(0, int(math.floor(cx - rad_px)))
        x1 = min(w, max(x0 + 1, int(math.ceil(cx + rad_px)) + 1))
        y0 = max(0, int(math.floor(cy - rad_px)))
        y1 = min(h, max(y0 + 1, int(math.ceil(cy + rad_px)) + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        circle = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad_px * rad_px)
        if not bool(circle.any()):
            py_c = max(0, min(h - 1, int(round(cy))))
            px_c = max(0, min(w - 1, int(round(cx))))
            sample_mask[py_c, px_c] = True
        else:
            sample_mask[y0:y1, x0:x1] = circle
        sample_mode = "point"

    if exc is not None:
        sample_mask &= ~exc

    box_px = [x0, y0, x1, y1]
    box_pct_out = [
        round(100.0 * x0 / max(1, w), 2),
        round(100.0 * y0 / max(1, h), 2),
        round(100.0 * (x1 - x0) / max(1, w), 2),
        round(100.0 * (y1 - y0) / max(1, h), 2),
    ]

    sample_count = int(sample_mask.sum())
    if sample_count == 0:
        undet_label = "Undetermined" if lang == "en" else "Indeterminada"
        return {
            "sample_mode": sample_mode,
            "box_px": box_px,
            "box_pct": box_pct_out,
            "sample_pixel_count": 0,
            "neutral_rgb_mean": None,
            "neutral_luma_mean": None,
            "neutral_mean_saturation": None,
            "neutral_warmth_index": None,
            "neutral_tint_gm": None,
            "neutral_temperature_label": undet_label,
            "neutral_temperature_label_en": "Undetermined",
            "neutral_tint_label": undet_label,
            "neutral_tint_label_en": "Undetermined",
            "clipped_highlight_pct": 0.0,
            "crushed_shadow_pct": 0.0,
            "sample_reliable": False,
            "unreliable_reasons": ["empty_sample"],
            "warnings": ["Neutral reference patch contains 0 valid non-excluded pixels."],
        }

    r_vals = rgb_u8[:, :, 0][sample_mask]
    g_vals = rgb_u8[:, :, 1][sample_mask]
    b_vals = rgb_u8[:, :, 2][sample_mask]

    r_mean = float(r_vals.mean(dtype=np.float64))
    g_mean = float(g_vals.mean(dtype=np.float64))
    b_mean = float(b_vals.mean(dtype=np.float64))
    luma_mean_255 = 0.2126 * r_mean + 0.7152 * g_mean + 0.0722 * b_mean

    cmax = np.maximum(np.maximum(r_vals, g_vals), b_vals)
    cmin = np.minimum(np.minimum(r_vals, g_vals), b_vals)
    chroma = (cmax - cmin).astype(np.float32)
    sat_gate = cmax > 12
    sat_vals = np.zeros(chroma.shape, dtype=np.float32)
    np.divide(chroma, np.maximum(cmax, np.uint8(1)), out=sat_vals, where=sat_gate)
    mean_sat = float(sat_vals.mean(dtype=np.float64))

    clipped_hi_pct = float(100.0 * (cmax >= 253).mean())
    crushed_lo_pct = float(100.0 * (cmin <= 3).mean())

    denom = max(luma_mean_255, 12.75)
    warmth = (r_mean - b_mean) / denom
    tint_gm = (g_mean - 0.5 * (r_mean + b_mean)) / denom

    if warmth > 0.06:
        temp_pt, temp_en = "Quente", "Warm"
    elif warmth < -0.06:
        temp_pt, temp_en = "Fria", "Cool"
    else:
        temp_pt, temp_en = "Neutra", "Neutral"

    if tint_gm > 0.05:
        tint_pt, tint_en = "Verde", "Green"
    elif tint_gm < -0.05:
        tint_pt, tint_en = "Magenta", "Magenta"
    else:
        tint_pt, tint_en = "Neutro", "Neutral"

    warnings_list: list[str] = []
    unreliable_reasons: list[str] = []

    if sample_count < 4:
        unreliable_reasons.append("insufficient_pixels")
        warnings_list.append(
            f"Neutral reference patch has only {sample_count} valid pixel(s) (< 4); reading is noisy/unreliable."
        )
    if clipped_hi_pct >= 10.0 or max(r_mean, g_mean, b_mean) >= 245.0:
        unreliable_reasons.append("clipped_highlights")
        warnings_list.append(
            f"Neutral reference patch has clipped highlights ({clipped_hi_pct:.1f}% pixels >= 253, "
            f"max channel mean {max(r_mean, g_mean, b_mean):.1f}/255); light temperature reading is unreliable."
        )
    if luma_mean_255 < 20.0 or crushed_lo_pct >= 25.0:
        unreliable_reasons.append("too_dark")
        warnings_list.append(
            f"Neutral reference patch is too dark (mean luma {luma_mean_255 / 255.0:.3f}, "
            f"{crushed_lo_pct:.1f}% pixels <= 3); reading is dominated by dark noise and unreliable."
        )
    if mean_sat > 0.50:
        unreliable_reasons.append("too_saturated")
        warnings_list.append(
            f"Neutral reference patch has high chromatic saturation (mean_sat={mean_sat:.3f} > 0.50); "
            "surface may be colored rather than neutral gray/stone."
        )

    sample_reliable = len(unreliable_reasons) == 0

    return {
        "sample_mode": sample_mode,
        "box_px": box_px,
        "box_pct": box_pct_out,
        "sample_pixel_count": sample_count,
        "neutral_rgb_mean": [round(r_mean, 2), round(g_mean, 2), round(b_mean, 2)],
        "neutral_luma_mean": round(luma_mean_255 / 255.0, 3),
        "neutral_mean_saturation": round(mean_sat, 3),
        "neutral_warmth_index": round(warmth, 3) + 0.0,
        "neutral_tint_gm": round(tint_gm, 3) + 0.0,
        "neutral_temperature_label": temp_en if lang == "en" else temp_pt,
        "neutral_temperature_label_en": temp_en,
        "neutral_tint_label": tint_en if lang == "en" else tint_pt,
        "neutral_tint_label_en": tint_en,
        "clipped_highlight_pct": round(clipped_hi_pct, 2),
        "crushed_shadow_pct": round(crushed_lo_pct, 2),
        "sample_reliable": sample_reliable,
        "unreliable_reasons": unreliable_reasons,
        "warnings": warnings_list,
    }
