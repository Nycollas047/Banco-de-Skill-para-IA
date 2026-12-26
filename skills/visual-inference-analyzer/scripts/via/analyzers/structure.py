"""Where noise and complexity sit, and what kind of line each edge looks like.

Edge kinds are decided by shape only, not by meaning: lines packed together are *texture*, a line
with room around it is a *contour*, short ones alone are *isolated* (often grain). "Contour" does
not mean drawn outline or 3D geometry. A *gap* is two contour ends a few pixels apart that point at
each other.
"""

from __future__ import annotations

from typing import Any

import numpy as np

TILE_PX = 32
_CONTOUR_PX = 40  # ends of lines at least this long are checked for gaps
_SHORT_PX = 12
_DENSE_SHARE = 0.16  # one line fills 0.06 of a 16 px tile, two parallel lines 0.125
_GAP_MAX_PX = 7.0
CONTOUR, TEXTURE, ISOLATED = 1, 2, 3


def _tiles(values: np.ndarray, size: int) -> np.ndarray:
    rows, cols = values.shape[0] // size, values.shape[1] // size
    return values[: rows * size, : cols * size].reshape(rows, size, cols, size).swapaxes(1, 2).reshape(rows, cols, -1)


def noise_tiles(luma: np.ndarray, size: int = TILE_PX) -> np.ndarray:
    """Immerkaer noise estimate per tile (median response, so sparse edges do not dominate)."""
    if min(luma.shape) < size + 2:
        return np.zeros((0, 0))
    a = luma
    response = (a[:-2, :-2] - 2 * a[:-2, 1:-1] + a[:-2, 2:] - 2 * a[1:-1, :-2] + 4 * a[1:-1, 1:-1]
                - 2 * a[1:-1, 2:] + a[2:, :-2] - 2 * a[2:, 1:-1] + a[2:, 2:])
    # Median of |N(0, 6 sigma)| is 0.6745 * 6 sigma.
    return np.median(_tiles(np.abs(np.pad(response, 1, mode="edge")), size), axis=2) / (6.0 * 0.6745)


def complexity_tiles(luma: np.ndarray, size: int = TILE_PX) -> np.ndarray:
    """Entropy (0-1) of gradient magnitude per tile: flat or uniform tiles low, varied tiles high."""
    if min(luma.shape) < size:
        return np.zeros((0, 0))
    gy, gx = np.gradient(luma.astype(np.float32))
    bins = np.minimum((np.hypot(gx, gy) * 100.0).astype(np.int64), 15)
    tiles = _tiles(bins, size)
    rows, cols, _ = tiles.shape
    offsets = np.arange(rows * cols).reshape(rows, cols, 1) * 16
    counts = np.bincount((tiles + offsets).ravel(), minlength=rows * cols * 16).reshape(rows, cols, 16)
    share = counts / counts.sum(axis=2, keepdims=True)
    return -(share * np.log2(np.where(share > 0, share, 1.0))).sum(axis=2) / 4.0


def _label(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-connected components of the edge pixels: ``(ys, xs, component id per pixel)``."""
    ys, xs = np.nonzero(edges)
    index = np.full(edges.shape, -1, dtype=np.int64)
    index[ys, xs] = np.arange(ys.size)
    parent = np.arange(ys.size)
    pairs = []
    for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
        ny, nx = ys + dy, xs + dx
        inside = (ny < edges.shape[0]) & (nx >= 0) & (nx < edges.shape[1])
        other = np.full(ys.size, -1)
        other[inside] = index[ny[inside], nx[inside]]
        linked = other >= 0
        pairs.append((np.nonzero(linked)[0], other[linked]))
    a = np.concatenate([p[0] for p in pairs]) if pairs else np.zeros(0, int)
    b = np.concatenate([p[1] for p in pairs]) if pairs else np.zeros(0, int)
    # Label propagation with pointer jumping; converges in a few passes.
    while a.size:
        low = np.minimum(parent[a], parent[b])
        before = parent.copy()
        np.minimum.at(parent, a, low)
        np.minimum.at(parent, b, low)
        parent = parent[parent]
        if np.array_equal(before, parent):
            break
    return ys, xs, parent


def classify_edges(edges: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Kind of each edge pixel (0 = no edge) and the gaps between contour ends."""
    kinds = np.zeros(edges.shape, dtype=np.uint8)
    ys, xs, component = _label(edges)
    if ys.size == 0:
        return kinds, {"edge_pixels": 0, "contour_pct": None, "texture_pct": None, "isolated_pct": None,
                       "gaps": [], "gap_count": 0}
    length = np.bincount(component, minlength=ys.size)[component]
    size = 16
    padded = np.pad(edges, ((0, -edges.shape[0] % size), (0, -edges.shape[1] % size)))
    density = _tiles(padded.astype(np.float32), size).mean(axis=2)
    dense = density[ys // size, xs // size] >= _DENSE_SHARE
    # Crowding decides first: in grass or gravel the lines touch and would otherwise count as one long contour.
    kind = np.where(dense, TEXTURE, np.where(length >= _SHORT_PX, CONTOUR, ISOLATED))
    kinds[ys, xs] = kind
    share = {name: round(100.0 * float((kind == value).mean()), 2)
             for name, value in (("contour_pct", CONTOUR), ("texture_pct", TEXTURE), ("isolated_pct", ISOLATED))}
    gaps = _gaps(edges, ys, xs, component, length >= _CONTOUR_PX)
    return kinds, {"edge_pixels": int(ys.size), **share, "gap_count": len(gaps), "gaps": gaps[:50]}


def _gaps(edges, ys, xs, component, long_line) -> list[dict[str, int]]:
    padded = np.pad(edges.astype(np.int8), 1)
    neighbours = sum(padded[ys + 1 + dy, xs + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) - 1
    ends = np.nonzero((neighbours <= 1) & long_line)[0]
    if ends.size < 2 or ends.size > 4000:
        return []
    # Direction each line is heading at its end: away from the pixels of the same line nearby.
    index = np.full(edges.shape, -1, dtype=np.int64)
    index[ys, xs] = np.arange(ys.size)
    heading = []
    for i in ends:
        y0, x0 = ys[i], xs[i]
        window = index[max(0, y0 - 6) : y0 + 7, max(0, x0 - 6) : x0 + 7]
        near = window[window >= 0]
        near = near[component[near] == component[i]]
        vector = np.array([y0 - ys[near].mean(), x0 - xs[near].mean()])
        norm = float(np.hypot(*vector))
        heading.append(vector / norm if norm > 0 else np.zeros(2))
    points = np.stack([ys[ends], xs[ends]], axis=1).astype(np.float64)
    gaps, used = [], set()
    for i in range(ends.size):
        if i in used:
            continue
        delta = points - points[i]
        distance = np.hypot(delta[:, 0], delta[:, 1])
        for j in np.nonzero((distance >= 2.0) & (distance <= _GAP_MAX_PX))[0]:
            j = int(j)
            if j in used or component[ends[i]] == component[ends[j]]:
                continue
            unit = delta[j] / distance[j]
            if float(heading[i] @ unit) > 0.8 and float(heading[j] @ -unit) > 0.8:
                gaps.append({"x": int((xs[ends[i]] + xs[ends[j]]) // 2), "y": int((ys[ends[i]] + ys[ends[j]]) // 2),
                             "length_px": int(round(float(distance[j])))})
                used.update((i, j))
                break
    return gaps


def measure_structure(luma: np.ndarray, edges: np.ndarray) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    noise, complexity = noise_tiles(luma), complexity_tiles(luma)
    kinds, summary = classify_edges(edges)
    result: dict[str, Any] = {"measurable": bool(noise.size), "tile_px": TILE_PX, "edge_kinds": summary}
    if noise.size:
        result.update(
            noise_median=round(float(np.median(noise)), 5),
            noise_p90=round(float(np.percentile(noise, 90)), 5),
            complexity_mean=round(float(complexity.mean()), 4),
            complex_tiles_pct=round(100.0 * float((complexity > 0.6).mean()), 2),
        )
    result.update(isolated_pct=summary["isolated_pct"], texture_pct=summary["texture_pct"], gap_count=summary["gap_count"])
    result["limitations"] = [
        "Fine texture and grain look alike to the noise estimate.",
        "Edge kinds describe shape, not what the line depicts.",
        "A gap can be a real break in the drawing as well as a rendering fault.",
    ]
    return result, {"noise": noise, "complexity": complexity, "kinds": kinds}
