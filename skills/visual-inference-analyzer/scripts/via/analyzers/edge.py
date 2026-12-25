"""Edges: gradients, thin edge lines, density, orientation, width and A/B edge difference.

The pipeline is the classic one (smooth, differentiate, thin by non-maximum suppression, link with two
thresholds), written here on NumPy. An edge is a luminance change: it can be geometry, texture, text,
noise or a compression artifact, and this module does not tell them apart.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import dilate_3x3, gaussian_blur, local_min_max_3x3
from via.core import ValidationError

OPERATORS = {"sobel": (1.0, 2.0, 1.0), "scharr": (3.0, 10.0, 3.0)}
# Thresholds on the luminance change per pixel (luma in 0..1). Fixed, so A and B are judged alike.
DEFAULT_THRESHOLDS = (0.03, 0.08)
PRE_BLUR_SIGMA = 1.0
MATCH_TOLERANCE_PX = 1
_WIDTH_REACH_PX = 12
_MAX_WIDTH_SAMPLES = 20000


def gradients(luma: np.ndarray, operator: str = "scharr") -> tuple[np.ndarray, np.ndarray]:
    """Derivatives in x and y, normalized so a ramp of slope s per pixel returns s."""
    if operator not in OPERATORS:
        raise ValidationError("invalid_operator", f"Unknown operator: {operator!r}. Valid: {', '.join(OPERATORS)}.")
    a, b, c = (w / sum(OPERATORS[operator]) for w in OPERATORS[operator])
    p = np.pad(luma.astype(np.float32, copy=False), 1, mode="edge")
    dx = (p[:, 2:] - p[:, :-2]) * np.float32(0.5)
    gx = np.float32(a) * dx[:-2] + np.float32(b) * dx[1:-1] + np.float32(c) * dx[2:]
    del dx
    dy = (p[2:, :] - p[:-2, :]) * np.float32(0.5)
    gy = np.float32(a) * dy[:, :-2] + np.float32(b) * dy[:, 1:-1] + np.float32(c) * dy[:, 2:]
    return gx, gy


def _direction_bins(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Gradient direction quantized to 0 (x), 1 (down-right), 2 (y), 3 (down-left)."""
    angle = np.mod(np.degrees(np.arctan2(gy, gx)), 180.0)
    return (np.floor((angle + 22.5) / 45.0).astype(np.int8)) % 4


_STEPS = ((0, 1), (1, 1), (1, 0), (1, -1))


def _suppress_non_maxima(mag: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Keep the ridge of each edge: one pixel wide across the gradient direction."""
    padded = np.pad(mag, 1, mode="constant")
    h, w = mag.shape
    keep = np.zeros_like(mag, dtype=bool)
    for index, (sy, sx) in enumerate(_STEPS):
        ahead = padded[1 + sy : 1 + sy + h, 1 + sx : 1 + sx + w]
        behind = padded[1 - sy : 1 - sy + h, 1 - sx : 1 - sx + w]
        # >= on one side and > on the other leaves one pixel where two neighbours tie.
        keep |= (bins == index) & (mag >= behind) & (mag > ahead)
    return np.where(keep, mag, 0.0)


def _hysteresis(ridge: np.ndarray, low: float, high: float) -> np.ndarray:
    """Pixels above ``high``, plus pixels above ``low`` that connect to them."""
    weak = np.pad(ridge >= low, 1, mode="constant")
    edges = np.pad(ridge >= high, 1, mode="constant")
    width = weak.shape[1]
    offsets = np.array([-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1])
    frontier = np.flatnonzero(edges)
    weak_flat, edges_flat = weak.ravel(), edges.ravel()
    while frontier.size:
        neighbours = (frontier[:, None] + offsets).ravel()
        neighbours = np.unique(neighbours[weak_flat[neighbours] & ~edges_flat[neighbours]])
        edges_flat[neighbours] = True
        frontier = neighbours
    return edges[1:-1, 1:-1]


def detect_edges(
    luma: np.ndarray,
    *,
    operator: str = "scharr",
    thresholds: tuple[float, float] = DEFAULT_THRESHOLDS,
    exclude_mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Return ``edges`` (bool, thin), ``magnitude`` (unsmoothed), ``gx`` and ``gy`` (smoothed)."""
    low, high = thresholds
    if not 0.0 < low <= high:
        raise ValidationError("invalid_edge_thresholds", f"Edge thresholds need 0 < low <= high, got {low},{high}.")
    gx, gy = gradients(gaussian_blur(luma.astype(np.float32, copy=False), PRE_BLUR_SIGMA), operator)
    mag = np.hypot(gx, gy)
    edges = _hysteresis(_suppress_non_maxima(mag, _direction_bins(gx, gy)), low, high)
    raw_gx, raw_gy = gradients(luma, operator)
    magnitude = np.hypot(raw_gx, raw_gy)
    if exclude_mask is not None:
        # Grow the mask so the border of an excluded rectangle does not count as an edge.
        edges = edges & ~dilate_3x3(dilate_3x3(exclude_mask))
    return {"edges": edges, "magnitude": magnitude, "gx": gx, "gy": gy}


def _edge_width(magnitude: np.ndarray, gx: np.ndarray, gy: np.ndarray, edges: np.ndarray) -> float | None:
    """Median width, in pixels, of the gradient across an edge at half its peak (wider = softer)."""
    ys, xs = np.nonzero(edges)
    if ys.size == 0:
        return None
    step = max(1, ys.size // _MAX_WIDTH_SAMPLES)
    ys, xs = ys[::step], xs[::step]
    norm = np.hypot(gx[ys, xs], gy[ys, xs])
    ux, uy = gx[ys, xs] / norm, gy[ys, xs] / norm
    h, w = magnitude.shape

    def sample(offset: int) -> np.ndarray:
        sx = np.clip(np.rint(xs + ux * offset).astype(np.int64), 0, w - 1)
        sy = np.clip(np.rint(ys + uy * offset).astype(np.int64), 0, h - 1)
        return magnitude[sy, sx]

    near = np.stack([sample(k) for k in (-1, 0, 1)])
    half = near.max(axis=0) * 0.5
    start = near.argmax(axis=0) - 1
    width = np.ones(ys.size, dtype=np.float32)
    for side in (-1, 1):
        alive = half > 0
        for k in range(1, _WIDTH_REACH_PX + 1):
            sx = np.clip(np.rint(xs + ux * (start + side * k)).astype(np.int64), 0, w - 1)
            sy = np.clip(np.rint(ys + uy * (start + side * k)).astype(np.int64), 0, h - 1)
            alive = alive & (magnitude[sy, sx] >= half)
            width += alive
    return round(float(np.median(width)), 2)


def density_grid(edges: np.ndarray, valid: np.ndarray, cols: int, rows: int) -> list[list[float | None]]:
    """Edge pixels as % of valid pixels in each cell; ``None`` where the whole cell is excluded."""
    h, w = edges.shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    grid: list[list[float | None]] = []
    for r in range(rows):
        row: list[float | None] = []
        for c in range(cols):
            usable = int(valid[ys[r] : ys[r + 1], xs[c] : xs[c + 1]].sum())
            count = int(edges[ys[r] : ys[r + 1], xs[c] : xs[c + 1]].sum())
            row.append(round(100.0 * count / usable, 3) if usable else None)
        grid.append(row)
    return grid


def measure_edges(
    luma: np.ndarray,
    detected: dict[str, np.ndarray],
    *,
    grid: tuple[int, int] = (3, 3),
    operator: str = "scharr",
    thresholds: tuple[float, float] = DEFAULT_THRESHOLDS,
    exclude_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Numbers for one frame, from the output of :func:`detect_edges`."""
    edges, magnitude, gx, gy = (detected[k] for k in ("edges", "magnitude", "gx", "gy"))
    valid = np.ones(edges.shape, dtype=bool) if exclude_mask is None else ~exclude_mask
    usable = int(valid.sum())
    count = int(edges.sum())

    lmin, lmax = local_min_max_3x3(luma)
    morph = (lmax - lmin)[1:-1, 1:-1][valid[1:-1, 1:-1]]

    # Direction of the edge line, in image coordinates: 0 = horizontal, 90 = vertical.
    line = np.mod(np.degrees(np.arctan2(gy[edges], gx[edges])) + 90.0, 180.0)
    bins = (np.floor((line + 11.25) / 22.5).astype(np.int64)) % 8
    histogram = np.bincount(bins, minlength=8)
    share = [round(float(100.0 * n / count), 2) if count else 0.0 for n in histogram]

    return {
        "operator": operator,
        "thresholds": {"low": thresholds[0], "high": thresholds[1], "unit": "luma change per pixel"},
        "edge_pixels": count,
        "edge_density_pct": round(100.0 * count / usable, 3) if usable else None,
        "edge_width_px_median": _edge_width(magnitude, gx, gy, edges),
        "gradient_mean": round(float(magnitude[valid].mean()), 5) if usable else None,
        "gradient_p95": round(float(np.percentile(magnitude[valid], 95)), 5) if usable else None,
        "morphological_gradient_mean": round(float(morph.mean()), 5) if morph.size else None,
        "orientation_share_pct": {f"{22.5 * i:g}": value for i, value in enumerate(share)},
        "axis_aligned_pct": round(share[0] + share[4], 2) if count else None,
        "density_grid_pct": density_grid(edges, valid, *grid),
    }


def compare_edges(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    """Match two aligned, equally sized edge maps, allowing ``MATCH_TOLERANCE_PX`` of position error.

    ``lost`` are reference edges with no candidate edge nearby; ``added`` are the opposite.
    """
    if reference.shape != candidate.shape:
        raise ValidationError("edge_shape_mismatch", "Edge maps must have the same size to be compared.")
    near_candidate, near_reference = candidate, reference
    for _ in range(MATCH_TOLERANCE_PX):
        near_candidate, near_reference = dilate_3x3(near_candidate), dilate_3x3(near_reference)
    kept = reference & near_candidate
    lost = reference & ~near_candidate
    added = candidate & ~near_reference
    n_ref, n_cand = int(reference.sum()), int(candidate.sum())
    return {
        "retained_pct": round(100.0 * int(kept.sum()) / n_ref, 2) if n_ref else None,
        "added_pct": round(100.0 * int(added.sum()) / n_cand, 2) if n_cand else None,
        "lost_mask": lost,
        "added_mask": added,
        "common_mask": candidate & near_reference,
    }
