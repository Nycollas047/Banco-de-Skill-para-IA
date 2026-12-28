"""Small, strongly colored spots whose hue belongs to none of the frame's color families.

Rain splashes left in raw blue over an olive scene, missing-texture magenta, stray particles. A torch, a
flower, an item or a HUD icon reads the same, so the result is a place to look at, never a defect.

The thresholds were set in-sample, on 34 captures of one game and 6 pictures of another.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import harmony as hm

_MIN_CHROMA = 0.12  # OKLCH; sRGB blue is 0.31
_MIN_GAP = 50.0  # degrees away from every family
_MIN_AREA_PCT, _MAX_AREA_PCT = 0.05, 3.0  # below: a few pixels; above: a color of the scene
_GRID = (9, 16)
_MAX_WIDTH = 1600
_LINEAR = hm.to_linear(np.arange(256) / 255.0)  # the same curve, looked up instead of raised per pixel


def find_stray_color(rgb: np.ndarray, *, exclude_mask: np.ndarray | None = None) -> dict[str, Any]:
    """``rgb`` is uint8. Percentages refer to the pixels left after the exclusion."""
    step = max(1, -(-rgb.shape[1] // _MAX_WIDTH))
    rgb = rgb[::step, ::step]
    height, width = rgb.shape[:2]
    valid = np.ones((height, width), bool) if exclude_mask is None else ~exclude_mask[::step, ::step]
    result: dict[str, Any] = {"detected": False, "area_pct": 0.0, "hue": None, "rgb": None, "places": []}
    if min(height, width) < 64 or valid.sum() < 4096:
        return {**result, "measurable": False}
    result["measurable"] = True
    # The families need few pixels; the spots need them all, but only the colored ones.
    sample = hm.linear_to_lch(_LINEAR[rgb[::4, ::4][valid[::4, ::4]]])
    chroma = sample[:, 1]
    found = hm.families(sample[:, 2], chroma) if chroma.size and float(chroma.mean()) >= hm._GRAY else []
    colored = valid & (rgb.max(axis=2).astype(np.int16) - rgb.min(axis=2) > 40)
    ys, xs = np.nonzero(colored)
    if not ys.size:
        return result
    lch = hm.linear_to_lch(_LINEAR[rgb[ys, xs]])
    keep = lch[:, 1] > _MIN_CHROMA
    for family in found:
        keep &= np.abs((lch[:, 2] - family["hue"] + 180.0) % 360.0 - 180.0) > _MIN_GAP
    ys, xs, lch = ys[keep], xs[keep], lch[keep]
    area = 100.0 * ys.size / float(valid.sum())
    result["area_pct"] = round(area, 3)
    if not _MIN_AREA_PCT <= area <= _MAX_AREA_PCT:
        return result
    main = hm.families(lch[:, 2], lch[:, 1], limit=1)[0]["hue"]
    near = np.abs((lch[:, 2] - main + 180.0) % 360.0 - 180.0) <= 30.0
    rows, cols = _GRID
    cells = np.bincount(ys * rows // height * cols + xs * cols // width, minlength=rows * cols)
    order = np.argsort(-cells, kind="stable")[:4]
    result.update(
        detected=True, hue=round(main, 1), pixels=int(ys.size) * step * step, cells_touched=int((cells > 0).sum()),
        rgb=[int(v) for v in np.median(rgb[ys[near], xs[near]], axis=0)],
        places=[{"x_pct": round(100.0 * (c % cols + 0.5) / cols), "y_pct": round(100.0 * (c // cols + 0.5) / rows),
                 "share_pct": round(100.0 * float(cells[c]) / ys.size)} for c in map(int, order) if cells[c]],
    )
    return result
