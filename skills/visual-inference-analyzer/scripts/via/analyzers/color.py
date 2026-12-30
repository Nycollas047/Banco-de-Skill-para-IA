"""Exact unique color counting, perceptual dominant palette, and gradient banding detection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Perceptual RGB channel weights (redmean-inspired) for k-means palette clustering
_PERCEPTUAL_WEIGHTS = np.array([2.0, 4.0, 3.0], dtype=np.float64)

# Stair-step banding parameters:
# - Multi-level steps (2..24/255, e.g. 4-bit 17/255, 5-bit 8/255, 6-bit 4/255, 2/255):
#   require >= 5 identical pixels on each side (4 zero-diffs left & right). Smooth continuous
#   8-bit ramps never produce >=2/255 jumps between flat plateaus.
# - Single-level steps (1/255): require wider flat 2D plateaus (>= 13 identical pixels on each
#   side, i.e. 12 zero-diffs, plus orthogonal flatness inside the plateau interior) so smooth
#   8-bit 1D/2D sky gradients do not false-positive while genuine wide-plateau 1/255 banding does.
_PLATEAU_DIFFS_MULTI = 4
_PLATEAU_DIFFS_ONE = 12
_MAX_BANDING_STEP = 24


def _safe_float(val: float, ndigits: int = 4, *, lo: float | None = None, hi: float | None = None) -> float:
    """Return a JSON-safe rounded Python float (no NaN, Inf, or -0.0)."""
    if not math.isfinite(val):
        return 0.0
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _normalize_rgb_u8(rgb_u8: np.ndarray) -> np.ndarray:
    """Validate and coerce input array to contiguous (H, W, 3) uint8 RGB."""
    arr = np.asarray(rgb_u8)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Expected 2D or 3D (H, W, 3+) image array, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            mx = float(np.nanmax(arr)) if arr.size > 0 else 0.0
            scale = 255.0 if mx <= 1.0 + 1e-6 else 1.0
            arr = np.clip(np.rint(np.nan_to_num(arr, nan=0.0) * scale), 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _count_unique_colors_and_hist5(
    rgb: np.ndarray,
    valid_mask: np.ndarray | None,
    valid_pixels: int,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Chunked low-RAM exact uint32 unique RGB count plus 5-bit/channel (32^3) weighted histogram.

    Uses ``r<<16 | g<<8 | b`` uint32 packing:
    - For small/medium frames (<= 262,144 valid pixels): direct ``np.unique`` (< 1 MB RAM).
    - For HD/4K+ frames: 256-row strips indexing a constant 16 MB ``bool`` presence table (O(N), ~0.1s at 4K).
    When exact unique colors <= 64, also returns exact unique packed RGB values and counts.
    """
    h, w, _ = rgb.shape
    strip = 256
    hist_bins = 1 << 15  # 32 x 32 x 32 = 32,768 bins
    bin_counts = np.zeros(hist_bins, dtype=np.int64)
    bin_r_sum = np.zeros(hist_bins, dtype=np.float64)
    bin_g_sum = np.zeros(hist_bins, dtype=np.float64)
    bin_b_sum = np.zeros(hist_bins, dtype=np.float64)

    use_lut = valid_pixels > 262_144
    seen_lut: np.ndarray | None = np.zeros(1 << 24, dtype=np.bool_) if use_lut else None
    unique_chunks: list[np.ndarray] = []
    exact_counts_map: dict[int, int] | None = {} if not use_lut else None

    for y0 in range(0, h, strip):
        y1 = min(h, y0 + strip)
        sub = rgb[y0:y1]
        if valid_mask is not None:
            m = valid_mask[y0:y1]
            if not np.any(m):
                continue
            px = sub[m]  # (N, 3) uint8
        else:
            px = sub.reshape(-1, 3)

        if px.size == 0:
            continue

        r = px[:, 0].astype(np.uint32)
        g = px[:, 1].astype(np.uint32)
        b = px[:, 2].astype(np.uint32)

        # Exact 24-bit packed RGB in uint32
        packed = (r << np.uint32(16)) | (g << np.uint32(8)) | b
        if seen_lut is not None:
            seen_lut[packed] = True
        elif exact_counts_map is not None:
            u_vals, u_cnts = np.unique(packed, return_counts=True)
            unique_chunks.append(u_vals)
            for v, c in zip(u_vals.tolist(), u_cnts.tolist()):
                exact_counts_map[v] = exact_counts_map.get(v, 0) + c
            if len(exact_counts_map) > 64:
                exact_counts_map = None
        else:
            unique_chunks.append(np.unique(packed))

        # 5-bit per channel quantization key: (r>>3)<<10 | (g>>3)<<5 | (b>>3)
        keys = ((r >> np.uint32(3)) << np.uint32(10)) | ((g >> np.uint32(3)) << np.uint32(5)) | (b >> np.uint32(3))
        bin_counts += np.bincount(keys, minlength=hist_bins)
        bin_r_sum += np.bincount(keys, weights=px[:, 0].astype(np.float64), minlength=hist_bins)
        bin_g_sum += np.bincount(keys, weights=px[:, 1].astype(np.float64), minlength=hist_bins)
        bin_b_sum += np.bincount(keys, weights=px[:, 2].astype(np.float64), minlength=hist_bins)

    if seen_lut is not None:
        unique_count = int(seen_lut.sum())
        if unique_count <= 64 and unique_count > 0:
            # Recover exact counts for large flat/UI images (e.g. 4K solid/few-color frames)
            exact_vals = np.flatnonzero(seen_lut).astype(np.uint32)
            exact_cnts = np.zeros(exact_vals.size, dtype=np.int64)
            for y0 in range(0, h, strip):
                y1 = min(h, y0 + strip)
                sub = rgb[y0:y1]
                px = sub[valid_mask[y0:y1]] if valid_mask is not None else sub.reshape(-1, 3)
                if px.size == 0:
                    continue
                packed = (
                    (px[:, 0].astype(np.uint32) << np.uint32(16))
                    | (px[:, 1].astype(np.uint32) << np.uint32(8))
                    | px[:, 2].astype(np.uint32)
                )
                idx = np.searchsorted(exact_vals, packed)
                exact_cnts += np.bincount(idx, minlength=exact_vals.size)
            return unique_count, bin_counts, bin_r_sum, bin_g_sum, bin_b_sum, exact_vals, exact_cnts
        return unique_count, bin_counts, bin_r_sum, bin_g_sum, bin_b_sum, None, None

    if not unique_chunks:
        return 0, bin_counts, bin_r_sum, bin_g_sum, bin_b_sum, None, None

    if exact_counts_map is not None:
        exact_vals = np.array(list(exact_counts_map.keys()), dtype=np.uint32)
        exact_cnts = np.array(list(exact_counts_map.values()), dtype=np.int64)
        unique_count = int(exact_vals.size)
    else:
        final_unique = unique_chunks[0] if len(unique_chunks) == 1 else np.unique(np.concatenate(unique_chunks))
        unique_count = int(final_unique.size)
        exact_vals = None
        exact_cnts = None

    return unique_count, bin_counts, bin_r_sum, bin_g_sum, bin_b_sum, exact_vals, exact_cnts


def _largest_remainder_pcts(counts: np.ndarray, total: int) -> list[float]:
    """Round percentages to 2 decimal places so they sum cleanly to 100.00%."""
    if counts.size == 0 or total <= 0:
        return []
    raw_bp = (counts.astype(np.float64) / float(total)) * 10000.0  # basis points (0.01%)
    floors = np.floor(raw_bp).astype(np.int64)
    remainder = 10000 - int(floors.sum())
    if remainder > 0:
        fracs = raw_bp - floors
        order = np.argsort(-fracs, kind="mergesort")
        floors[order[:remainder]] += 1
    elif remainder < 0:
        fracs = raw_bp - floors
        order = np.argsort(fracs, kind="mergesort")
        for idx in order[: -remainder]:
            if floors[idx] > 0:
                floors[idx] -= 1
    return [round(float(v) / 100.0, 2) for v in floors.tolist()]


def _format_palette_entries(rgbs: np.ndarray, counts: np.ndarray, total: int) -> list[dict[str, Any]]:
    """Sort palette entries by descending share and format with hex, rgb, and pct."""
    if counts.size == 0 or total <= 0:
        return []
    # Deterministic sort: count desc, then R, G, B asc
    keys = [(-int(counts[i]), int(rgbs[i, 0]), int(rgbs[i, 1]), int(rgbs[i, 2]), i) for i in range(counts.size)]
    keys.sort()
    idx = [k[4] for k in keys]
    sorted_rgbs = rgbs[idx]
    sorted_counts = counts[idx]
    pcts = _largest_remainder_pcts(sorted_counts, total)

    palette: list[dict[str, Any]] = []
    for i in range(sorted_counts.size):
        r, g, b = int(sorted_rgbs[i, 0]), int(sorted_rgbs[i, 1]), int(sorted_rgbs[i, 2])
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "pct": pcts[i],
            }
        )
    return palette


def _compute_dominant_palette(
    bin_counts: np.ndarray,
    bin_r_sum: np.ndarray,
    bin_g_sum: np.ndarray,
    bin_b_sum: np.ndarray,
    total_valid: int,
    top_k: int,
    exact_vals: np.ndarray | None,
    exact_cnts: np.ndarray | None,
) -> list[dict[str, Any]]:
    """Compute top-K perceptual dominant palette in pure NumPy.

    - If the image has <= top_k exact colors, returns exact colors directly.
    - Otherwise runs deterministic weighted perceptual k-means on non-empty 5-bit RGB bins
      (with automatic merging of near-identical clusters so solid/low-noise fills stay clean).
    """
    if top_k <= 0 or total_valid <= 0:
        return []

    # Fast exact path when image has <= top_k unique colors
    if exact_vals is not None and exact_cnts is not None and exact_vals.size <= top_k:
        rgbs = np.empty((exact_vals.size, 3), dtype=np.int32)
        rgbs[:, 0] = (exact_vals >> np.uint32(16)) & np.uint32(0xFF)
        rgbs[:, 1] = (exact_vals >> np.uint32(8)) & np.uint32(0xFF)
        rgbs[:, 2] = exact_vals & np.uint32(0xFF)
        return _format_palette_entries(rgbs, exact_cnts, total_valid)

    nz = np.flatnonzero(bin_counts > 0)
    if nz.size == 0:
        return []

    weights = bin_counts[nz].astype(np.float64)
    centers = np.empty((nz.size, 3), dtype=np.float64)
    centers[:, 0] = bin_r_sum[nz] / weights
    centers[:, 1] = bin_g_sum[nz] / weights
    centers[:, 2] = bin_b_sum[nz] / weights

    k = min(top_k, nz.size)
    if k == 1 or nz.size <= top_k:
        rgbs = np.clip(np.rint(centers), 0, 255).astype(np.int32)
        return _format_palette_entries(rgbs, bin_counts[nz], total_valid)

    # Deterministic weighted furthest-point initialization (no RNG variance)
    # Seed 0: highest-weight bin
    chosen_idx: list[int] = [int(np.argmax(weights))]
    diff0 = centers - centers[chosen_idx[0]]
    min_dist_sq = np.sum((diff0 * diff0) * _PERCEPTUAL_WEIGHTS, axis=1)

    # Minimum perceptual squared distance (~8 RGB units) to spawn a distinct cluster
    min_split_sq = float(np.sum(_PERCEPTUAL_WEIGHTS) * (8.0 ** 2))
    for _ in range(1, k):
        # Stop splitting if all remaining bins are already very close to existing centroids
        if float(min_dist_sq.max()) < min_split_sq:
            break
        scores = weights * min_dist_sq
        nxt = int(np.argmax(scores))
        if scores[nxt] <= 0.0:
            break
        chosen_idx.append(nxt)
        diff_n = centers - centers[nxt]
        dist_n = np.sum((diff_n * diff_n) * _PERCEPTUAL_WEIGHTS, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_n)

    centroids = centers[chosen_idx].copy()
    k_eff = centroids.shape[0]

    # Weighted Lloyd's iterations (12 iterations on <=32k bins takes a few ms)
    labels = np.zeros(nz.size, dtype=np.int32)
    for _ in range(12):
        # Distances: (N, K)
        diffs = centers[:, None, :] - centroids[None, :, :]
        dists = np.sum((diffs * diffs) * _PERCEPTUAL_WEIGHTS, axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for ci in range(k_eff):
            mask_c = labels == ci
            if np.any(mask_c):
                w_c = weights[mask_c]
                w_sum = float(w_c.sum())
                if w_sum > 0.0:
                    centroids[ci] = (w_c[:, None] * centers[mask_c]).sum(axis=0) / w_sum

    # Aggregate cluster counts and exact RGB centroids
    cluster_counts = np.zeros(k_eff, dtype=np.int64)
    cluster_rgb_sums = np.zeros((k_eff, 3), dtype=np.float64)
    for ci in range(k_eff):
        mask_c = labels == ci
        if np.any(mask_c):
            cluster_counts[ci] = int(bin_counts[nz[mask_c]].sum())
            cluster_rgb_sums[ci, 0] = float(bin_r_sum[nz[mask_c]].sum())
            cluster_rgb_sums[ci, 1] = float(bin_g_sum[nz[mask_c]].sum())
            cluster_rgb_sums[ci, 2] = float(bin_b_sum[nz[mask_c]].sum())

    non_empty = cluster_counts > 0
    cluster_counts = cluster_counts[non_empty]
    cluster_rgbs = cluster_rgb_sums[non_empty] / cluster_counts[:, None].astype(np.float64)

    # Merge converged centroids that ended up perceptually identical (< 6 RGB Euclidean units)
    merged_counts: list[int] = []
    merged_sums: list[np.ndarray] = []
    order = np.argsort(-cluster_counts, kind="mergesort")
    for idx in order.tolist():
        c_cnt = int(cluster_counts[idx])
        c_rgb = cluster_rgbs[idx]
        merged = False
        for mi in range(len(merged_counts)):
            m_rgb = merged_sums[mi] / float(merged_counts[mi])
            if float(np.linalg.norm(c_rgb - m_rgb)) < 6.0:
                merged_counts[mi] += c_cnt
                merged_sums[mi] = merged_sums[mi] + c_rgb * float(c_cnt)
                merged = True
                break
        if not merged:
            merged_counts.append(c_cnt)
            merged_sums.append(c_rgb * float(c_cnt))

    final_counts = np.array(merged_counts, dtype=np.int64)
    final_rgbs = np.array(
        [np.clip(np.rint(s / float(c)), 0, 255) for s, c in zip(merged_sums, merged_counts)],
        dtype=np.int32,
    )
    return _format_palette_entries(final_rgbs, final_counts, total_valid)


def _row_window_ge2(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact 1D horizontal sliding-window check (count >= 2 in [x - radius, x + radius]) with low RAM."""
    h, w = mask.shape
    r = min(radius, w)
    cs_dtype = np.uint16 if w < 65535 else np.int32
    cs = np.zeros((h, w + 1), dtype=cs_dtype)
    np.cumsum(mask, axis=1, dtype=cs_dtype, out=cs[:, 1:])
    xs = np.arange(w)
    left = np.maximum(0, xs - r)
    right = np.minimum(w, xs + r + 1)
    return (cs[:, right] - cs[:, left]) >= 2


def _col_window_ge2(mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact 1D vertical sliding-window check (count >= 2 in [y - radius, y + radius]) with low RAM."""
    h, w = mask.shape
    r = min(radius, h)
    cs_dtype = np.uint16 if h < 65535 else np.int32
    cs = np.zeros((h + 1, w), dtype=cs_dtype)
    np.cumsum(mask, axis=0, dtype=cs_dtype, out=cs[1:, :])
    ys = np.arange(h)
    top = np.maximum(0, ys - r)
    bot = np.minimum(h, ys + r + 1)
    return (cs[bot, :] - cs[top, :]) >= 2


def _has_neighbor_same_axis(step_mask: np.ndarray, axis: int) -> np.ndarray:
    """Keep step pixels that continue coherently across adjacent rows (axis=1) or cols (axis=0).

    Checks a 3-pixel perpendicular neighborhood (handling horizontal, vertical, and diagonal contours)
    while filtering out isolated single-pixel noise specks.
    """
    h, w = step_mask.shape
    if axis == 1:
        # Horizontal step contour runs vertically (or diagonally): check y-1 and y+1 with x-1..x+1
        if h < 2:
            return step_mask.copy()
        padded = np.pad(step_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        above = padded[:-2, :-2] | padded[:-2, 1:-1] | padded[:-2, 2:]
        below = padded[2:, :-2] | padded[2:, 1:-1] | padded[2:, 2:]
        return step_mask & (above | below)
    # Vertical step contour runs horizontally (or diagonally): check x-1 and x+1 with y-1..y+1
    if w < 2:
        return step_mask.copy()
    padded = np.pad(step_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    left = padded[:-2, :-2] | padded[1:-1, :-2] | padded[2:, :-2]
    right = padded[:-2, 2:] | padded[1:-1, 2:] | padded[2:, 2:]
    return step_mask & (left | right)


def _detect_channel_banding_into(
    ch: np.ndarray,
    valid_mask: np.ndarray | None,
    combined_region: np.ndarray,
    combined_steps: np.ndarray,
) -> tuple[float, int]:
    """Low-RAM strip-based staircase banding detection on a single uint8 channel.

    Accumulates directly into ``combined_region`` and ``combined_steps`` using 512-row horizontal
    strips and 512-column vertical strips with a 2-pixel halo (mathematically identical to full-frame
    computation, while keeping temporary RAM < 25 MB even at 4K).

    Returns ``(step_amplitude_sum, step_count)``.
    """
    h, w = ch.shape
    p_m = _PLATEAU_DIFFS_MULTI  # 4 zero-diffs => 5 identical px each side for steps 2..24
    p_1 = _PLATEAU_DIFFS_ONE    # 12 zero-diffs => 13 identical px each side for 1/255 steps
    amp_sum = 0.0
    step_count = 0
    strip = 512

    # --- Horizontal staircase scan in 512-row strips (steps along X) ---
    if w >= (2 * p_m + 2):
        rad_x = min(96, max(24, w // 3))
        cs_dtype = np.uint16 if w < 65535 else np.int32

        for y0 in range(0, h, strip):
            y1 = min(h, y0 + strip)
            # 2-row halo ensures ortho_flat_y and _has_neighbor_same_axis match full-frame exactly
            hy0 = max(0, y0 - 2)
            hy1 = min(h, y1 + 2)
            ky0 = y0 - hy0
            ky1 = ky0 + (y1 - y0)

            sub_i16 = ch[hy0:hy1, :].astype(np.int16)
            sh = sub_i16.shape[0]
            sub_valid = valid_mask[hy0:hy1, :] if valid_mask is not None else None

            dh = sub_i16[:, 1:] - sub_i16[:, :-1]  # (sh, w-1)
            zero_h = dh == 0
            valid_h = (sub_valid[:, 1:] & sub_valid[:, :-1]) if sub_valid is not None else None
            good_zero_h = (zero_h & valid_h) if valid_h is not None else zero_h

            cs_zh = np.zeros((sh, w), dtype=cs_dtype)
            np.cumsum(good_zero_h, axis=1, dtype=cs_dtype, out=cs_zh[:, 1:])

            pos_h = np.zeros((sh, w), dtype=np.bool_)
            neg_h = np.zeros((sh, w), dtype=np.bool_)

            # 1) Multi-level banding steps: 2 <= |dh| <= _MAX_BANDING_STEP
            mid_m = dh[:, p_m : w - 1 - p_m]
            abs_m = np.abs(mid_m)
            cand_m = (abs_m >= 2) & (abs_m <= _MAX_BANDING_STEP)
            if valid_h is not None:
                cand_m &= valid_h[:, p_m : w - 1 - p_m]
            left_m = (cs_zh[:, p_m : w - 1 - p_m] - cs_zh[:, 0 : w - 1 - 2 * p_m]) == p_m
            right_m = (cs_zh[:, 2 * p_m + 1 : w] - cs_zh[:, p_m + 1 : w - p_m]) == p_m
            stair_m = cand_m & left_m & right_m
            pos_h[:, p_m : w - 1 - p_m] |= stair_m & (mid_m > 0)
            neg_h[:, p_m : w - 1 - p_m] |= stair_m & (mid_m < 0)

            # 2) Single-level 1/255 banding steps with wide plateaus + 2D orthogonal interior flatness
            if w >= (2 * p_1 + 2):
                if sh >= 3:
                    dv_s = sub_i16[1:, :] - sub_i16[:-1, :]
                    ortho_flat_y = np.zeros((sh, w), dtype=np.bool_)
                    ortho_flat_y[1:-1, :] = (dv_s[:-1, :] == 0) & (dv_s[1:, :] == 0)
                    ortho_flat_y[0, :] = dv_s[0, :] == 0
                    ortho_flat_y[-1, :] = dv_s[-1, :] == 0
                    del dv_s
                else:
                    ortho_flat_y = np.ones((sh, w), dtype=np.bool_)

                mid_1 = dh[:, p_1 : w - 1 - p_1]
                cand_1 = np.abs(mid_1) == 1
                if valid_h is not None:
                    cand_1 &= valid_h[:, p_1 : w - 1 - p_1]
                left_1 = (cs_zh[:, p_1 : w - 1 - p_1] - cs_zh[:, 0 : w - 1 - 2 * p_1]) == p_1
                right_1 = (cs_zh[:, 2 * p_1 + 1 : w] - cs_zh[:, p_1 + 1 : w - p_1]) == p_1
                ortho_ok = (
                    ortho_flat_y[:, p_1 - 4 : w - 1 - p_1 - 4]
                    & ortho_flat_y[:, p_1 + 5 : w - p_1 + 4]
                )
                stair_1 = cand_1 & left_1 & right_1 & ortho_ok
                pos_h[:, p_1 : w - 1 - p_1] |= stair_1 & (mid_1 > 0)
                neg_h[:, p_1 : w - 1 - p_1] |= stair_1 & (mid_1 < 0)
                del ortho_flat_y

            del cs_zh

            pos_h = _has_neighbor_same_axis(pos_h, axis=1)
            neg_h = _has_neighbor_same_axis(neg_h, axis=1)

            # Trim halo to core [ky0:ky1]
            pos_core = pos_h[ky0:ky1, :]
            neg_core = neg_h[ky0:ky1, :]
            h_steps = pos_core | neg_core

            if np.any(h_steps):
                dh_core = dh[ky0:ky1, :]
                step_mask_l = h_steps[:, :-1]
                amp_sum += float(np.abs(dh_core[step_mask_l]).sum(dtype=np.int64))
                step_count += int(h_steps.sum())

                zero_core = zero_h[ky0:ky1, :]
                smooth_px = h_steps.copy()
                smooth_px[:, :-1] |= zero_core
                smooth_px[:, 1:] |= zero_core

                reg_core = smooth_px & (_row_window_ge2(pos_core, rad_x) | _row_window_ge2(neg_core, rad_x))
                if valid_mask is not None:
                    vm_core = valid_mask[y0:y1, :]
                    reg_core &= vm_core
                    h_steps &= vm_core
                combined_region[y0:y1, :] |= reg_core
                combined_steps[y0:y1, :] |= h_steps

    # --- Vertical staircase scan in 512-column strips (steps along Y) ---
    if h >= (2 * p_m + 2):
        rad_y = min(96, max(24, h // 3))
        cs_dtype = np.uint16 if h < 65535 else np.int32

        for x0 in range(0, w, strip):
            x1 = min(w, x0 + strip)
            hx0 = max(0, x0 - 2)
            hx1 = min(w, x1 + 2)
            kx0 = x0 - hx0
            kx1 = kx0 + (x1 - x0)

            sub_i16 = ch[:, hx0:hx1].astype(np.int16)
            sw = sub_i16.shape[1]
            sub_valid = valid_mask[:, hx0:hx1] if valid_mask is not None else None

            dv = sub_i16[1:, :] - sub_i16[:-1, :]  # (h-1, sw)
            zero_v = dv == 0
            valid_v = (sub_valid[1:, :] & sub_valid[:-1, :]) if sub_valid is not None else None
            good_zero_v = (zero_v & valid_v) if valid_v is not None else zero_v

            cs_zv = np.zeros((h, sw), dtype=cs_dtype)
            np.cumsum(good_zero_v, axis=0, dtype=cs_dtype, out=cs_zv[1:, :])

            pos_v = np.zeros((h, sw), dtype=np.bool_)
            neg_v = np.zeros((h, sw), dtype=np.bool_)

            # 1) Multi-level banding steps: 2 <= |dv| <= _MAX_BANDING_STEP
            mid_m = dv[p_m : h - 1 - p_m, :]
            abs_m = np.abs(mid_m)
            cand_m = (abs_m >= 2) & (abs_m <= _MAX_BANDING_STEP)
            if valid_v is not None:
                cand_m &= valid_v[p_m : h - 1 - p_m, :]
            top_m = (cs_zv[p_m : h - 1 - p_m, :] - cs_zv[0 : h - 1 - 2 * p_m, :]) == p_m
            bot_m = (cs_zv[2 * p_m + 1 : h, :] - cs_zv[p_m + 1 : h - p_m, :]) == p_m
            stair_m = cand_m & top_m & bot_m
            pos_v[p_m : h - 1 - p_m, :] |= stair_m & (mid_m > 0)
            neg_v[p_m : h - 1 - p_m, :] |= stair_m & (mid_m < 0)

            # 2) Single-level 1/255 banding steps with wide plateaus + 2D orthogonal interior flatness
            if h >= (2 * p_1 + 2):
                if sw >= 3:
                    dh_s = sub_i16[:, 1:] - sub_i16[:, :-1]
                    ortho_flat_x = np.zeros((h, sw), dtype=np.bool_)
                    ortho_flat_x[:, 1:-1] = (dh_s[:, :-1] == 0) & (dh_s[:, 1:] == 0)
                    ortho_flat_x[:, 0] = dh_s[:, 0] == 0
                    ortho_flat_x[:, -1] = dh_s[:, -1] == 0
                    del dh_s
                else:
                    ortho_flat_x = np.ones((h, sw), dtype=np.bool_)

                mid_1 = dv[p_1 : h - 1 - p_1, :]
                cand_1 = np.abs(mid_1) == 1
                if valid_v is not None:
                    cand_1 &= valid_v[p_1 : h - 1 - p_1, :]
                top_1 = (cs_zv[p_1 : h - 1 - p_1, :] - cs_zv[0 : h - 1 - 2 * p_1, :]) == p_1
                bot_1 = (cs_zv[2 * p_1 + 1 : h, :] - cs_zv[p_1 + 1 : h - p_1, :]) == p_1
                ortho_ok = (
                    ortho_flat_x[p_1 - 4 : h - 1 - p_1 - 4, :]
                    & ortho_flat_x[p_1 + 5 : h - p_1 + 4, :]
                )
                stair_1 = cand_1 & top_1 & bot_1 & ortho_ok
                pos_v[p_1 : h - 1 - p_1, :] |= stair_1 & (mid_1 > 0)
                neg_v[p_1 : h - 1 - p_1, :] |= stair_1 & (mid_1 < 0)
                del ortho_flat_x

            del cs_zv

            pos_v = _has_neighbor_same_axis(pos_v, axis=0)
            neg_v = _has_neighbor_same_axis(neg_v, axis=0)

            pos_core = pos_v[:, kx0:kx1]
            neg_core = neg_v[:, kx0:kx1]
            v_steps = pos_core | neg_core

            if np.any(v_steps):
                dv_core = dv[:, kx0:kx1]
                step_mask_t = v_steps[:-1, :]
                amp_sum += float(np.abs(dv_core[step_mask_t]).sum(dtype=np.int64))
                step_count += int(v_steps.sum())

                zero_core = zero_v[:, kx0:kx1]
                smooth_px = v_steps.copy()
                smooth_px[:-1, :] |= zero_core
                smooth_px[1:, :] |= zero_core

                reg_core = smooth_px & (_col_window_ge2(pos_core, rad_y) | _col_window_ge2(neg_core, rad_y))
                if valid_mask is not None:
                    vm_core = valid_mask[:, x0:x1]
                    reg_core &= vm_core
                    v_steps &= vm_core
                combined_region[:, x0:x1] |= reg_core
                combined_steps[:, x0:x1] |= v_steps

    return amp_sum, step_count


_CHAIN_LINES = 360
_CHAIN_MAX_PLATEAU = 200
STAIRCASE_MIN_PCT = 2.0


def _axis_staircase(plane: np.ndarray, every: int, valid: np.ndarray | None) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Pixels inside chains of three or more even steps along sampled rows, pixels looked at, and the step sizes."""
    if plane.shape[0] < 4 or plane.shape[1] < 16:
        return 0, 1, np.empty(0), np.empty(0)
    rows = np.arange(0, plane.shape[0] - 3, every)
    lines, valid = plane[rows], None if valid is None else valid[rows]
    step = np.diff(lines.astype(np.int16), axis=1)
    if valid is not None:
        step[~(valid[:, 1:] & valid[:, :-1])] = 255  # an excluded area ends a chain
    row, col = np.nonzero(step)
    seen = int(lines.size if valid is None else valid.sum())
    if row.size < 3:
        return 0, seen, np.empty(0), np.empty(0)
    size = step[row, col].astype(np.float32)
    gap = np.diff(col)
    a, b, c = size[:-2], size[1:-1], size[2:]
    small, large = np.minimum(np.abs(a), np.minimum(np.abs(b), np.abs(c))), np.maximum(np.abs(a), np.maximum(np.abs(b), np.abs(c)))
    near, far = np.minimum(gap[:-1], gap[1:]), np.maximum(gap[:-1], gap[1:])
    chain = (row[:-2] == row[2:]) & (np.sign(a) == np.sign(b)) & (np.sign(b) == np.sign(c))
    chain &= (large <= _MAX_BANDING_STEP) & (large <= np.maximum(2.0 * small, 2.0))
    chain &= near >= np.where(large >= 2, _PLATEAU_DIFFS_MULTI + 1, _PLATEAU_DIFFS_ONE)  # one level needs a wide plateau to be seen
    chain &= (far <= _CHAIN_MAX_PLATEAU) & (far <= 4 * near)
    # A band is a line across the picture. Dithering also climbs in ones now and then, but never where the next rows do.
    # Only the chains that passed everything above are looked up: a textured frame has a step at almost every pixel.
    first = np.nonzero(chain)[0]
    steps = first[:, None] + np.arange(3)
    r, c, sign = rows[row[steps]], col[steps], np.sign(size[steps])
    straight = np.zeros(first.size, dtype=np.bool_)
    for slope in (-1.0, -0.5, 0.0, 0.5, 1.0):
        here = np.ones(steps.shape, dtype=np.bool_)
        for beside in (1, 2, 3):
            at = c + round(slope * beside)
            near_it = np.zeros(steps.shape, dtype=np.bool_)
            for nudge in (-1, 0, 1):
                x = np.clip(at + nudge, 0, plane.shape[1] - 2)
                near_it |= np.sign(plane[r + beside, x + 1].astype(np.int16) - plane[r + beside, x]) == sign
            here &= near_it
        straight |= here.all(axis=1)
    chain[first] = straight
    inside = np.zeros(gap.size, dtype=np.bool_)
    inside[:-1] |= chain
    inside[1:] |= chain
    middle = np.nonzero(chain)[0] + 1
    return int(gap[inside].sum()), seen, np.abs(b[chain]), np.stack([rows[row[middle]], col[middle]], axis=1)


def staircase(rgb: np.ndarray, valid: np.ndarray | None = None) -> tuple[float, float, float]:
    """Area covered by a repeating staircase, its typical step, and the typical brightness there, both in 8-bit levels.

    A gradient that ran out of levels climbs in the same direction, by similar steps, over similar plateaus.
    Flat facets, tree sides, roofs and panels also have flat areas and a step, but not that repetition.
    """
    best, sizes, bright = 0.0, np.empty(0), 0.0
    for axis in (0, 1):
        plane = rgb if axis == 0 else rgb.transpose(1, 0, 2)
        mask = None if valid is None else (valid if axis == 0 else valid.T)
        every = max(1, plane.shape[0] // _CHAIN_LINES)
        for channel in range(3):
            covered, seen, found, places = _axis_staircase(plane[..., channel], every, mask)
            share = 100.0 * covered / max(1, seen)
            if share > best:
                best, sizes = share, found
                bright = float(np.median(plane[places[:, 0], places[:, 1]].max(axis=1))) if len(places) else 0.0
    return best, float(np.median(sizes)) if sizes.size else 0.0, bright


def analyze_color(
    rgb_u8: np.ndarray,
    *,
    is_lossy_source: bool = False,
    exclude_mask: np.ndarray | None = None,
    top_k: int = 6,
    mask_out: list | None = None,
) -> dict[str, Any]:
    """Analyze exact unique colors, perceptual dominant palette, and gradient banding.

    Parameters
    ----------
    rgb_u8 : np.ndarray
        Input RGB image array of shape ``(H, W, 3)`` and dtype ``uint8``.
    is_lossy_source : bool, default False
        Set True when input originates from a lossy format (JPEG, compressed video frame, etc.)
        so warnings explicitly note compression effects on unique color count and banding.
    exclude_mask : np.ndarray | None, default None
        Optional boolean mask of shape ``(H, W)`` where ``True`` marks pixels to exclude
        (e.g., HUD overlays or letterbox bars).
    top_k : int, default 6
        Maximum number of dominant palette colors to return.

    Returns
    -------
    dict[str, Any]
        JSON-safe dictionary containing color count, dominant palette, banding diagnostics,
        and source-compression warnings.
    """
    rgb = _normalize_rgb_u8(rgb_u8)
    h, w, _ = rgb.shape
    total_pixels = int(h * w)
    k_clamped = max(0, int(top_k))

    warnings_list: list[str] = []
    if is_lossy_source:
        warnings_list.append(
            "Lossy/compressed source detected (e.g., JPEG or video frame): compression artifacts "
            "(DCT blocking, ringing, chroma subsampling) affect unique_colors_count and can "
            "artificially introduce or mask gradient banding."
        )

    valid_mask: np.ndarray | None = None
    if exclude_mask is not None:
        ex = np.asarray(exclude_mask, dtype=np.bool_)
        if ex.shape != (h, w):
            raise ValueError(f"exclude_mask shape {ex.shape} does not match image shape {(h, w)}")
        valid_mask = ~ex
        valid_pixels = int(valid_mask.sum())
    else:
        valid_pixels = total_pixels

    excluded_pct = _safe_float(
        100.0 * (total_pixels - valid_pixels) / max(1, total_pixels),
        ndigits=2,
        lo=0.0,
        hi=100.0,
    )

    if total_pixels == 0 or valid_pixels == 0:
        warnings_list.append("No analyzable pixels remaining after mask exclusion.")
        return {
            "unique_colors_count": 0,
            "analyzed_pixels": 0,
            "excluded_pixels_pct": excluded_pct,
            "dominant_palette": [],
            "banding_score": 0.0,
            "banding_detected": False,
            "banding_region_pct": 0.0,
            "banding_staircase_pct": 0.0,
            "banding_staircase_step": 0.0,
            "banding_staircase_level": 0.0,
            "flat_facets_detected": False,
            "banding_step_edges_pct": 0.0,
            "banding_mean_step_size": 0.0,
            "lossy_source_warning": bool(is_lossy_source),
            "warnings": warnings_list,
        }

    (
        unique_count,
        bin_counts,
        bin_r_sum,
        bin_g_sum,
        bin_b_sum,
        exact_vals,
        exact_cnts,
    ) = _count_unique_colors_and_hist5(rgb, valid_mask, valid_pixels)

    dominant_palette = _compute_dominant_palette(
        bin_counts,
        bin_r_sum,
        bin_g_sum,
        bin_b_sum,
        valid_pixels,
        k_clamped,
        exact_vals,
        exact_cnts,
    )

    # Multi-channel staircase banding detection (catches both luma and chroma banding)
    combined_region = np.zeros((h, w), dtype=np.bool_)
    combined_steps = np.zeros((h, w), dtype=np.bool_)
    total_amp_sum = 0.0
    total_step_events = 0

    for c_idx in range(3):
        amp_c, cnt_c = _detect_channel_banding_into(
            rgb[:, :, c_idx],
            valid_mask,
            combined_region,
            combined_steps,
        )
        total_amp_sum += amp_c
        total_step_events += cnt_c

    banded_px = int(combined_region.sum())
    step_edge_px = int(combined_steps.sum())

    banding_region_pct = 100.0 * float(banded_px) / float(valid_pixels)
    banding_step_edges_pct = 100.0 * float(step_edge_px) / float(valid_pixels)
    mean_step_size = (total_amp_sum / float(total_step_events)) if total_step_events > 0 else 0.0

    # Score in [0, 1] combining spatial coverage of banded plateaus and step amplitude severity
    if banded_px > 0 and total_step_events > 0:
        region_frac = min(1.0, float(banded_px) / float(valid_pixels))
        step_severity = 0.65 + 0.35 * min(1.0, max(0.0, (mean_step_size - 1.0) / 7.0))
        banding_score = min(1.0, region_frac * step_severity)
    else:
        banding_score = 0.0

    min_steps_required = max(12, int(min(h, w) * 0.25))
    staircase_pct, staircase_step, staircase_level = staircase(rgb, valid_mask)
    enough = bool(banding_region_pct >= 5.0 and step_edge_px >= min_steps_required)
    banding_detected = enough and staircase_pct >= STAIRCASE_MIN_PCT
    if mask_out is not None:
        mask_out.append(combined_region)

    return {
        "unique_colors_count": int(unique_count),
        "analyzed_pixels": int(valid_pixels),
        "excluded_pixels_pct": excluded_pct,
        "dominant_palette": dominant_palette,
        "banding_score": _safe_float(banding_score, ndigits=4, lo=0.0, hi=1.0),
        "banding_detected": banding_detected,
        "banding_region_pct": _safe_float(banding_region_pct, ndigits=2, lo=0.0, hi=100.0),
        "banding_staircase_pct": _safe_float(staircase_pct, ndigits=2, lo=0.0, hi=100.0),
        "banding_staircase_step": _safe_float(staircase_step, ndigits=1, lo=0.0),
        "banding_staircase_level": _safe_float(staircase_level, ndigits=0, lo=0.0, hi=255.0),
        "flat_facets_detected": enough and not banding_detected,
        "banding_step_edges_pct": _safe_float(banding_step_edges_pct, ndigits=3, lo=0.0, hi=100.0),
        "banding_mean_step_size": _safe_float(mean_step_size, ndigits=2, lo=0.0),
        "lossy_source_warning": bool(is_lossy_source),
        "warnings": warnings_list,
    }
