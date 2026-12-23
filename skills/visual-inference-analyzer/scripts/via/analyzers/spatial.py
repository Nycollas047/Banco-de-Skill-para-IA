"""Spatial detail density grid, Harris interest points, and lightweight ROI analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from via.analyzers import gaussian_blur, local_max_5x5, sobel_gradients

TIERS: list[tuple[str, tuple[int, int, int]]] = [
    ("Ultra Alto", (34, 197, 94)),
    ("Alto", (37, 99, 235)),
    ("Médio/Alto", (244, 114, 182)),
    ("Médio", (219, 39, 119)),
    ("Médio/Baixo", (249, 115, 22)),
    ("Baixo", (234, 179, 8)),
    ("Ultra Baixo", (147, 51, 234)),
    ("Pouco Visível", (248, 250, 252)),
]

TIER_THRESHOLDS: list[tuple[str, float]] = [
    ("Ultra Alto", 0.56),
    ("Alto", 0.40),
    ("Médio/Alto", 0.28),
    ("Médio", 0.18),
    ("Médio/Baixo", 0.11),
    ("Baixo", 0.055),
    ("Ultra Baixo", 0.018),
    ("Pouco Visível", -1.0),
]


def classify_tier(density: float) -> str:
    """Classify a cell's tracker density into one of the 8 spatial tiers."""
    for name, thr in TIER_THRESHOLDS:
        if density >= thr:
            return name
    return "Pouco Visível"


def _compute_gini(values: np.ndarray) -> float:
    """Gini coefficient in [0, 1] measuring spatial clustering vs uniform clutter."""
    n = values.size
    if n <= 1:
        return 0.0
    total = float(values.sum())
    if total <= 1e-12:
        return 0.0
    xs = np.sort(values.astype(np.float64))
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(idx * xs)) / (n * total)) - ((n + 1.0) / n)
    return round(float(max(0.0, min(1.0, gini))), 4)


def compute_spatial_grid(
    tracker_mask: np.ndarray,
    grid_cols: int,
    grid_rows: int,
    *,
    need_cells_matrix: bool = False,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]] | None, list[str]]:
    """Compute 8-tier spatial density grid with small-image clamping, Gini, and center/periphery ratio."""
    h, w = tracker_mask.shape
    eff_cols = max(1, min(grid_cols, w))
    eff_rows = max(1, min(grid_rows, h))
    warnings_list: list[str] = []
    if (eff_cols, eff_rows) != (grid_cols, grid_rows):
        warnings_list.append(
            f"Requested grid {grid_cols}x{grid_rows} clamped to {eff_cols}x{eff_rows} "
            f"for {w}x{h} image to prevent empty cells."
        )

    tier_cell_counts = {name: 0 for name, _ in TIERS}
    tier_tracker_sums = {name: 0 for name, _ in TIERS}
    cells_matrix: list[list[dict[str, Any]]] | None = [] if need_cells_matrix else None

    total_cells = eff_cols * eff_rows
    densities = np.empty(total_cells, dtype=np.float64)
    total_trackers = 0
    cell_idx = 0

    for r in range(eff_rows):
        y0 = int(round(r * h / eff_rows))
        y1 = int(round((r + 1) * h / eff_rows))
        if y1 <= y0:
            y1 = min(h, y0 + 1)
        row_cells: list[dict[str, Any]] = []
        for c in range(eff_cols):
            x0 = int(round(c * w / eff_cols))
            x1 = int(round((c + 1) * w / eff_cols))
            if x1 <= x0:
                x1 = min(w, x0 + 1)
            sub = tracker_mask[y0:y1, x0:x1]
            area = max(1, sub.size)
            count = int(sub.sum())
            density = count / float(area)
            densities[cell_idx] = density
            cell_idx += 1

            tier = classify_tier(density)
            tier_cell_counts[tier] += 1
            tier_tracker_sums[tier] += count
            total_trackers += count
            if need_cells_matrix:
                row_cells.append(
                    {"box": (x0, y0, x1, y1), "count": count, "density": density, "tier": tier}
                )
        if cells_matrix is not None:
            cells_matrix.append(row_cells)

    tier_cell_pct = {
        name: round(100.0 * tier_cell_counts[name] / max(1, total_cells), 2)
        for name, _ in TIERS
    }
    denom_t = max(1, total_trackers)
    macro_weighted = {
        "Ultra / Alto": round(
            100.0 * (tier_tracker_sums["Ultra Alto"] + tier_tracker_sums["Alto"]) / denom_t, 2
        ),
        "Medianos": round(
            100.0
            * (
                tier_tracker_sums["Médio/Alto"]
                + tier_tracker_sums["Médio"]
                + tier_tracker_sums["Médio/Baixo"]
            )
            / denom_t,
            2,
        ),
        "Baixos": round(
            100.0
            * (
                tier_tracker_sums["Baixo"]
                + tier_tracker_sums["Ultra Baixo"]
                + tier_tracker_sums["Pouco Visível"]
            )
            / denom_t,
            2,
        ),
    }

    sparse_cells_pct = round(tier_cell_pct["Ultra Baixo"] + tier_cell_pct["Pouco Visível"], 2)
    detail_gini = _compute_gini(densities)

    # Center (~50% area: inner 70.7% x 70.7%) vs periphery detail density
    cx0 = int(round(w * 0.15))
    cx1 = max(cx0 + 1, int(round(w * 0.85)))
    cy0 = int(round(h * 0.15))
    cy1 = max(cy0 + 1, int(round(h * 0.85)))
    center_sub = tracker_mask[cy0:cy1, cx0:cx1]
    center_px = max(1, center_sub.size)
    center_sum = int(center_sub.sum())
    periph_px = max(0, tracker_mask.size - center_px)
    periph_sum = max(0, total_trackers - center_sum)

    center_density = center_sum / float(center_px)
    periph_density = (periph_sum / float(periph_px)) if periph_px > 0 else center_density
    if center_density < 1e-6 and periph_density < 1e-6:
        center_periphery_ratio = 1.0
    else:
        center_periphery_ratio = round(
            min(99.99, center_density / max(periph_density, 0.005)), 3
        )

    flags: list[str] = []
    if sparse_cells_pct > 40.0:
        flags.append("high_sparse_area")

    spatial_metrics: dict[str, Any] = {
        "grid": f"{eff_cols}x{eff_rows}",
        "requested_grid": f"{grid_cols}x{grid_rows}",
        "total_detail_trackers": total_trackers,
        "tier_cell_distribution_pct": tier_cell_pct,
        "weighted_detail_macro_pct": macro_weighted,
        "sparse_cells_pct": sparse_cells_pct,
        "detail_gini": detail_gini,
        "center_periphery_ratio": center_periphery_ratio,
        "center_detail_density": round(center_density, 4),
        "periphery_detail_density": round(periph_density, 4),
        "spatial_flags": flags,
    }
    return spatial_metrics, cells_matrix, warnings_list


def detect_interest_points(luma: np.ndarray) -> tuple[int, np.ndarray]:
    """Multi-scale Harris corner detector with low peak RAM and overflow-safe int64 grid keys."""
    h, w = luma.shape
    if h < 7 or w < 7:
        return 0, np.empty((0, 3), dtype=np.float32)

    all_pts: list[np.ndarray] = []
    for sigma_pre, sigma_win, threshold in ((0.6, 1.2, 4.5e-5), (1.3, 2.0, 2.5e-5)):
        smooth = gaussian_blur(luma, sigma_pre)
        gx, gy, _ = sobel_gradients(smooth, return_mag=False)
        del smooth

        ixx = gaussian_blur(gx * gx, sigma_win)
        iyy = gaussian_blur(gy * gy, sigma_win)
        ixy = gaussian_blur(gx * gy, sigma_win)
        del gx, gy

        # response = det - 0.04 * trace^2, computed with minimal live temporaries
        trace = ixx + iyy
        response = ixx * iyy
        del ixx, iyy
        response -= ixy * ixy
        del ixy
        response -= np.float32(0.04) * (trace * trace)
        del trace

        nmax = local_max_5x5(response)
        mask = (response > np.float32(threshold)) & (response == nmax)
        del nmax
        mask[:3, :] = False
        mask[-3:, :] = False
        mask[:, :3] = False
        mask[:, -3:] = False

        ys, xs = np.nonzero(mask)
        del mask
        if xs.size > 0:
            scores = response[ys, xs].astype(np.float32, copy=False)
            pts = np.empty((xs.size, 3), dtype=np.float32)
            pts[:, 0] = xs
            pts[:, 1] = ys
            pts[:, 2] = scores
            all_pts.append(pts)
        del response

    if not all_pts:
        return 0, np.empty((0, 3), dtype=np.float32)

    merged = np.concatenate(all_pts, axis=0) if len(all_pts) > 1 else all_pts[0]
    del all_pts

    # Overflow-safe int64 grid deduplication with dynamic stride
    stride = np.int64((w // 4) + 1)
    grid_keys = (merged[:, 1].astype(np.int64) // 4) * stride + (
        merged[:, 0].astype(np.int64) // 4
    )
    order = np.argsort(-merged[:, 2])
    merged = merged[order]
    grid_keys = grid_keys[order]
    _, unique_idx = np.unique(grid_keys, return_index=True)
    unique_pts = merged[np.sort(unique_idx)]
    return int(unique_pts.shape[0]), unique_pts


def compute_interest_points_per_mp(ip_count: int, width: int, height: int) -> float:
    """Normalize Harris interest points per megapixel."""
    mp = max((width * height) / 1e6, 1e-6)
    return round(ip_count / mp, 2)


# ---------------------------------------------------------------------------
# Lightweight ROI & Border HUD Contamination Detector (pure NumPy, ~160x90 proxy)
# ---------------------------------------------------------------------------


def _region_stats(
    rgb_u8: np.ndarray,
    luma_f32: np.ndarray,
    grad_mag: np.ndarray,
    tracker_mask: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    """Compute lightweight photometric/detail statistics inside a boolean region mask."""
    count = int(mask.sum())
    if count == 0:
        return {
            "detail_density": 0.0,
            "luma_std": 0.0,
            "mean_sat": 0.0,
            "warmth": 0.0,
            "mean_grad": 0.0,
        }
    detail_density = float(tracker_mask[mask].mean())
    l_vals = luma_f32[mask]
    luma_std = float(l_vals.std())
    mean_luma_255 = max(float(l_vals.mean()) * 255.0, 12.75)

    r_vals = rgb_u8[:, :, 0][mask]
    g_vals = rgb_u8[:, :, 1][mask]
    b_vals = rgb_u8[:, :, 2][mask]
    cmax = np.maximum(np.maximum(r_vals, g_vals), b_vals)
    cmin = np.minimum(np.minimum(r_vals, g_vals), b_vals)
    sat = np.where(cmax > 12, (cmax - cmin).astype(np.float32) / np.maximum(cmax, 1), 0.0)
    mean_sat = float(sat.mean())
    warmth = float(float(r_vals.mean()) - float(b_vals.mean())) / mean_luma_255
    mean_grad = float(grad_mag[mask].mean())
    return {
        "detail_density": detail_density,
        "luma_std": luma_std,
        "mean_sat": mean_sat,
        "warmth": warmth,
        "mean_grad": mean_grad,
    }


def _detect_border_hud(
    luma_f32: np.ndarray,
    grad_mag: np.ndarray,
    lap: np.ndarray,
    tracker_mask: np.ndarray,
) -> dict[str, Any]:
    """Detect suspected HUD/text/UI overlay contamination in top/bottom 12% border strips."""
    h, w = luma_f32.shape
    if h < 32 or w < 32:
        return {
            "suspected_hud_or_overlay_contamination": False,
            "border_hf_ratio": 0.0,
            "interior_hf_ratio": 0.0,
            "border_clip_pct": 0.0,
            "interior_clip_pct": 0.0,
        }

    strip_h = max(4, int(round(h * 0.12)))
    side_x = max(2, int(round(w * 0.10)))

    border_mask = np.zeros((h, w), dtype=np.bool_)
    border_mask[:strip_h, :] = True
    border_mask[h - strip_h :, :] = True

    interior_mask = np.zeros((h, w), dtype=np.bool_)
    interior_mask[strip_h : h - strip_h, side_x : w - side_x] = True

    abs_lap = np.abs(lap)
    b_grad = float(grad_mag[border_mask].mean())
    i_grad = float(grad_mag[interior_mask].mean())
    b_lap = float(abs_lap[border_mask].mean())
    i_lap = float(abs_lap[interior_mask].mean())
    b_hf = b_lap / (b_grad + 1e-6)
    i_hf = i_lap / (i_grad + 1e-6)

    extremes = (luma_f32 <= 0.01) | (luma_f32 >= 0.99)
    b_clip = float(extremes[border_mask].mean())
    i_clip = float(extremes[interior_mask].mean())

    b_dens = float(tracker_mask[border_mask].mean())
    i_dens = float(tracker_mask[interior_mask].mean())

    elevated_border_hf = (
        b_lap > 2.0 * max(i_lap, 0.005)
        or b_grad > 2.0 * max(i_grad, 0.01)
        or b_hf > 1.75 * max(i_hf, 0.25)
    )
    suspected = bool(
        b_grad > 0.02
        and b_hf > 0.85
        and elevated_border_hf
        and (
            b_clip > 2.0 * max(i_clip, 0.005)
            or b_dens > 2.0 * max(i_dens, 0.02)
        )
    )
    return {
        "suspected_hud_or_overlay_contamination": suspected,
        "border_hf_ratio": round(b_hf, 3),
        "interior_hf_ratio": round(i_hf, 3),
        "border_lap_mean": round(b_lap, 4),
        "interior_lap_mean": round(i_lap, 4),
        "border_clip_pct": round(b_clip * 100.0, 2),
        "interior_clip_pct": round(i_clip * 100.0, 2),
    }


def compute_roi_analysis(
    rgb_u8: np.ndarray,
    luma_f32: np.ndarray,
    grad_mag: np.ndarray,
    lap: np.ndarray,
    tracker_mask: np.ndarray,
    *,
    roi_mode: str = "auto",
    roi_box_pct: tuple[float, float, float, float] | None = None,
) -> dict[str, Any] | None:
    """Compute lightweight ROI saliency proxy (160x90) or thirds/explicit box + HUD contamination check."""
    if roi_mode == "off":
        return None

    h, w = luma_f32.shape
    thirds_densities: list[list[float]] | None = None
    centroid_norm: tuple[float, float] = (0.5, 0.5)

    if roi_mode == "box" and roi_box_pct is not None:
        xp, yp, wp, hp = roi_box_pct
        rx0 = max(0, min(w - 1, int(round(w * xp / 100.0))))
        ry0 = max(0, min(h - 1, int(round(h * yp / 100.0))))
        rx1 = max(rx0 + 1, min(w, int(round(w * (xp + wp) / 100.0))))
        ry1 = max(ry0 + 1, min(h, int(round(h * (yp + hp) / 100.0))))
        centroid_norm = ((rx0 + rx1) / (2.0 * w), (ry0 + ry1) / (2.0 * h))
    elif roi_mode == "thirds":
        thirds_densities = []
        best_val = -1.0
        rx0, ry0, rx1, ry1 = 0, 0, w, h
        for r in range(3):
            y0 = int(round(r * h / 3.0))
            y1 = max(y0 + 1, int(round((r + 1) * h / 3.0)))
            row_vals = []
            for c in range(3):
                x0 = int(round(c * w / 3.0))
                x1 = max(x0 + 1, int(round((c + 1) * w / 3.0)))
                d = float(tracker_mask[y0:y1, x0:x1].mean())
                row_vals.append(round(d, 4))
                if d > best_val:
                    best_val = d
                    rx0, ry0, rx1, ry1 = x0, y0, x1, y1
            thirds_densities.append(row_vals)
        centroid_norm = ((rx0 + rx1) / (2.0 * w), (ry0 + ry1) / (2.0 * h))
    else:
        # 'auto' — 160x90 bottom-up saliency proxy:
        # S = 0.40 * DoG_luma + 0.30 * Achanta_color + 0.30 * Sobel_grad
        scale = min(1.0, 160.0 / max(1, w), 90.0 / max(1, h))
        pw = max(4, int(round(w * scale)))
        ph = max(4, int(round(h * scale)))
        proxy_img = Image.fromarray(rgb_u8).resize((pw, ph), Image.Resampling.BOX)
        p_rgb = np.asarray(proxy_img, dtype=np.float32) / np.float32(255.0)
        p_luma = (
            np.float32(0.2126) * p_rgb[:, :, 0]
            + np.float32(0.7152) * p_rgb[:, :, 1]
            + np.float32(0.0722) * p_rgb[:, :, 2]
        )

        # 1. DoG luminance contrast
        dog = np.abs(gaussian_blur(p_luma, 1.0) - gaussian_blur(p_luma, 4.0))
        dog_max = float(dog.max())
        c_luma = dog / np.float32(dog_max) if dog_max > 1e-6 else np.zeros_like(dog)

        # 2. Achanta color distance from global mean
        mean_rgb = p_rgb.mean(axis=(0, 1), keepdims=True)
        diff_c = p_rgb - mean_rgb
        color_dist = np.sqrt(np.sum(diff_c * diff_c, axis=2))
        col_max = float(color_dist.max())
        c_color = color_dist / np.float32(col_max) if col_max > 1e-6 else np.zeros_like(color_dist)

        # 3. Pooled Sobel gradient energy
        _, _, p_mag = sobel_gradients(p_luma, return_mag=True)
        assert p_mag is not None
        e_raw = gaussian_blur(p_mag, 1.5)
        e_max = float(e_raw.max())
        e_grad = e_raw / np.float32(e_max) if e_max > 1e-6 else np.zeros_like(e_raw)

        saliency = np.float32(0.40) * c_luma + np.float32(0.30) * c_color + np.float32(0.30) * e_grad
        s_sum = float(saliency.sum())
        if s_sum > 1e-6 and float(saliency.max()) > 1e-6:
            thr = float(np.percentile(saliency, 80.0))
            core = saliency >= thr
            ys, xs = np.nonzero(core)
            if xs.size > 0:
                rx0 = max(0, int(np.floor(xs.min() * w / pw)))
                rx1 = min(w, max(rx0 + 1, int(np.ceil((xs.max() + 1) * w / pw))))
                ry0 = max(0, int(np.floor(ys.min() * h / ph)))
                ry1 = min(h, max(ry0 + 1, int(np.ceil((ys.max() + 1) * h / ph))))
            else:
                rx0, ry0, rx1, ry1 = w // 4, h // 4, max(w // 4 + 1, (3 * w) // 4), max(h // 4 + 1, (3 * h) // 4)
            yy, xx = np.mgrid[0:ph, 0:pw]
            cx_n = float((xx * saliency).sum() / s_sum) / max(1, pw - 1)
            cy_n = float((yy * saliency).sum() / s_sum) / max(1, ph - 1)
            centroid_norm = (max(0.0, min(1.0, cx_n)), max(0.0, min(1.0, cy_n)))
        else:
            rx0 = w // 4
            ry0 = h // 4
            rx1 = max(rx0 + 1, (3 * w) // 4)
            ry1 = max(ry0 + 1, (3 * h) // 4)
            centroid_norm = (0.5, 0.5)

    roi_mask = np.zeros((h, w), dtype=np.bool_)
    roi_mask[ry0:ry1, rx0:rx1] = True
    bg_mask = ~roi_mask

    roi_stats = _region_stats(rgb_u8, luma_f32, grad_mag, tracker_mask, roi_mask)
    bg_stats = _region_stats(rgb_u8, luma_f32, grad_mag, tracker_mask, bg_mask)

    if roi_stats["detail_density"] < 1e-6 and bg_stats["detail_density"] < 1e-6:
        density_ratio = 1.0
    else:
        density_ratio = round(
            min(99.99, roi_stats["detail_density"] / max(bg_stats["detail_density"], 0.005)), 3
        )

    hud_info = _detect_border_hud(luma_f32, grad_mag, lap, tracker_mask)

    result: dict[str, Any] = {
        "mode": roi_mode,
        "box_px": [rx0, ry0, rx1, ry1],
        "box_pct": [
            round(100.0 * rx0 / w, 2),
            round(100.0 * ry0 / h, 2),
            round(100.0 * (rx1 - rx0) / w, 2),
            round(100.0 * (ry1 - ry0) / h, 2),
        ],
        "area_pct": round(100.0 * float(roi_mask.mean()), 2),
        "saliency_centroid_norm": [round(centroid_norm[0], 3), round(centroid_norm[1], 3)],
        "roi_vs_bg_deltas": {
            "detail_density_roi": round(roi_stats["detail_density"], 4),
            "detail_density_bg": round(bg_stats["detail_density"], 4),
            "detail_density_ratio": density_ratio,
            "luma_contrast_delta": round(roi_stats["luma_std"] - bg_stats["luma_std"], 4),
            "saturation_delta": round(roi_stats["mean_sat"] - bg_stats["mean_sat"], 4),
            "warmth_delta": round(roi_stats["warmth"] - bg_stats["warmth"], 4),
            "sharpness_delta": round(roi_stats["mean_grad"] - bg_stats["mean_grad"], 4),
        },
        **hud_info,
    }
    if thirds_densities is not None:
        result["thirds_grid_density"] = thirds_densities
    return result
