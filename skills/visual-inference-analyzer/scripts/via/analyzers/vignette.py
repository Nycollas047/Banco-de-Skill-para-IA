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
