"""SSIM beyond one number: per channel, per grid cell, per annotated region and as a map."""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers.fidelity import ssim_map


def measure_ssim(
    ref_rgb: np.ndarray, cand_rgb: np.ndarray, ref_luma: np.ndarray, cand_luma: np.ndarray, *,
    grid: tuple[int, int] = (3, 3), exclude_mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """Metrics of two aligned frames of equal size, and the luminance SSIM map.

    Windows that straddle an excluded area still see its pixels; only their centers are left out.
    """
    values = ssim_map(ref_luma, cand_luma)
    valid = np.ones(values.shape, dtype=bool) if exclude_mask is None else ~exclude_mask
    if not valid.any():
        return {"luma_mean": None, "comparison_note": "Not compared: every pixel is excluded."}, values
    channels = {}
    for index, name in enumerate("rgb"):
        a = ref_rgb[..., index].astype(np.float32) / 255.0
        b = cand_rgb[..., index].astype(np.float32) / 255.0
        channels[name] = round(float(ssim_map(a, b)[valid].mean(dtype=np.float64)), 4)
    cols, rows = grid
    height, width = values.shape
    cells = []
    for row in range(rows):
        for col in range(cols):
            area = (slice(row * height // rows, (row + 1) * height // rows),
                    slice(col * width // cols, (col + 1) * width // cols))
            inside = values[area][valid[area]]
            if inside.size:
                cells.append({"col": col, "row": row, "ssim": round(float(inside.mean(dtype=np.float64)), 4)})
    return {
        "luma_mean": round(float(values[valid].mean(dtype=np.float64)), 4),
        "luma_p05": round(float(np.percentile(values[valid], 5)), 4),
        "channels": channels,
        "lowest_cell": min(cells, key=lambda c: c["ssim"]),
        "cells": cells,
    }, values
