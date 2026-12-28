"""Corner brightness against centre brightness.

A dark corner can be a lens or game vignette, or simply what is drawn there. The figure is useful
above all as a change between two captures taken with the same camera.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_CORNER = 0.15
_CENTRE = 0.30
_CORNER_NAMES = ("top_left", "top_right", "bottom_left", "bottom_right")


def measure_vignette(luma: np.ndarray, *, exclude_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Median encoded luma of four corner patches over the median of a centre patch."""
    h, w = luma.shape
    ch, cw = max(1, int(h * _CORNER)), max(1, int(w * _CORNER))
    mh, mw = max(1, int(h * _CENTRE)), max(1, int(w * _CENTRE))
    top, left = (h - mh) // 2, (w - mw) // 2
    patches = {
        "top_left": (slice(0, ch), slice(0, cw)),
        "top_right": (slice(0, ch), slice(w - cw, w)),
        "bottom_left": (slice(h - ch, h), slice(0, cw)),
        "bottom_right": (slice(h - ch, h), slice(w - cw, w)),
        "centre": (slice(top, top + mh), slice(left, left + mw)),
    }
    medians: dict[str, float | None] = {}
    for name, area in patches.items():
        values = luma[area] if exclude_mask is None else luma[area][~exclude_mask[area]]
        medians[name] = float(np.median(values)) if values.size else None
    corners = [medians[n] for n in _CORNER_NAMES if medians[n] is not None]
    centre = medians["centre"]
    ratio = None
    if len(corners) >= 2 and centre is not None and centre >= 0.02:
        ratio = round(float(np.mean(corners)) / centre, 4)
    return {
        "measurable": ratio is not None,
        "corner_to_center_ratio": ratio,
        "center_luma": None if centre is None else round(centre, 4),
        "corner_luma": {n: None if medians[n] is None else round(medians[n], 4) for n in _CORNER_NAMES},
    }


def compare_vignette(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    a, b = reference.get("corner_to_center_ratio"), candidate.get("corner_to_center_ratio")
    return {"ratio_delta": None if a is None or b is None else round(b - a, 4)}


def edge_change(reference: np.ndarray, candidate: np.ndarray, *, exclude_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Whether the border got darker or brighter while the centre stayed: the shape of a vignette that moved.

    Two captures of one shader differed this way in a real game, and total black rose from 20% to 29% of the
    frame. Thresholds set in-sample on 23 pairs of one game.
    """
    height, width = reference.shape
    k = max(4, min(height, width) // 18)
    rows, cols = height // k, width // k
    result: dict[str, Any] = {"detected": False, "border_change_pct": None, "centre_change_pct": None}
    if reference.shape != candidate.shape or rows < 9 or cols < 9:
        return result

    def blocks(values: np.ndarray) -> np.ndarray:
        return values[: rows * k, : cols * k].reshape(rows, k, cols, k).mean(axis=(1, 3), dtype=np.float64)

    ratio = np.log2((blocks(candidate) + 0.004) / (blocks(reference) + 0.004))
    usable = np.ones_like(ratio, bool) if exclude_mask is None else blocks(exclude_mask.astype(np.float32)) < 0.25
    y, x = np.meshgrid((np.arange(rows) + 0.5) / rows * 2 - 1, (np.arange(cols) + 0.5) / cols * 2 - 1, indexing="ij")
    radius = (x * x + y * y) / 2
    centre = usable & (radius < 0.15)
    corners = [usable & (radius > 0.6) & (sy * y > 0) & (sx * x > 0) for sy in (-1, 1) for sx in (-1, 1)]
    if not centre.any() or not all(c.any() for c in corners) or ratio[usable].std() < 1e-6:
        return result
    inner = float(np.median(ratio[centre]))
    outer = np.array([float(np.median(ratio[c])) for c in corners])
    follows = float(np.corrcoef(radius[usable], ratio[usable])[0, 1])
    result["centre_change_pct"] = round(100.0 * (2.0**inner - 1.0), 1)
    result["border_change_pct"] = round(100.0 * (2.0 ** float(np.median(outer)) - 1.0), 1)
    limit = np.log2(1.12)
    same_way = bool((outer > limit).all() or (outer < -limit).all())
    result["detected"] = bool(same_way and abs(inner) < np.log2(1.08) and abs(follows) >= 0.5)
    return result
