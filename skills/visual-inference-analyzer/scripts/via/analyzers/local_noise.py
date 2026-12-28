"""Pixel-scale noise that covers only part of the frame, and lone bright pixels.

The frame-wide estimate takes a median, so grain confined to a quarter of the screen (one ray-traced
shadow, one reflection) reads as "none". Here each tile is judged alone. Uncorrelated grain has almost
all of its variation at the finest scale; text, foliage and brick do not. Grain that a denoiser already
smoothed looks like texture and is missed in a single frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers.detail_scale import TILE_PX, _bands

_MIN_FINE = 3.0 / 255.0
_GRAIN_RATIO = 2.4  # white noise measures about 2.8; text 2.0-2.15, foliage 1.2-1.5
REPORT_TILES_PCT = 5.0
_SPARK_STEP = 0.20
_SPARK_CALM = 0.10
REPORT_SPARKS_PER_MP = 100.0  # dense leaves reached 48, 400 planted pixels 422


def measure_local_noise(luma: np.ndarray, exclude_mask: np.ndarray | None = None) -> dict[str, Any]:
    if min(luma.shape) < TILE_PX * 2:
        return {"measurable": False, "noisy_tiles_pct": None, "lone_bright_px_per_mp": None, "box_pct": None, "detected": False}
    fine, medium = _bands(luma, TILE_PX)
    noisy = (fine >= _MIN_FINE) & (fine >= _GRAIN_RATIO * np.maximum(medium, 1e-6))
    rows, cols = noisy.shape
    usable = np.ones_like(noisy)
    if exclude_mask is not None and exclude_mask.shape == luma.shape:
        cut = exclude_mask[: rows * TILE_PX, : cols * TILE_PX].reshape(rows, TILE_PX, cols, TILE_PX)
        usable = ~cut.any(axis=(1, 3))
        noisy &= usable
    p = np.pad(luma, 1, mode="edge")
    around = np.full(luma.shape, -1.0, dtype=np.float32)
    lowest = np.full(luma.shape, 2.0, dtype=np.float32)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if (dy, dx) != (1, 1):
                near = p[dy : dy + luma.shape[0], dx : dx + luma.shape[1]]
                np.maximum(around, near, out=around)
                np.minimum(lowest, near, out=lowest)
    # The eight neighbours must agree with each other, or every glint on a leaf would count.
    sparks = (luma - around > _SPARK_STEP) & (around - lowest < _SPARK_CALM)
    if exclude_mask is not None and exclude_mask.shape == luma.shape:
        sparks &= ~exclude_mask
    sparks_mp = float(sparks.sum()) / (luma.size / 1e6)
    share = 100.0 * float(noisy.sum()) / max(1, int(usable.sum()))
    box = None
    if noisy.any():
        ys, xs = np.nonzero(noisy)
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        box = [round(100.0 * x0 / cols, 1), round(100.0 * y0 / rows, 1),
               round(100.0 * (x1 - x0) / cols, 1), round(100.0 * (y1 - y0) / rows, 1)]
    return {
        "measurable": True,
        "noisy_tiles_pct": round(share, 2),
        "lone_bright_px_per_mp": round(sparks_mp, 1),
        "box_pct": box,
        "detected": bool(share >= REPORT_TILES_PCT or sparks_mp >= REPORT_SPARKS_PER_MP),
    }
