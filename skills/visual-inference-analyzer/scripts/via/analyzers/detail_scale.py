"""Did the fine detail go away, or did the light over it change?

Brightness, exposure, shadow and haze scale the fine and the medium variation of a small area by about
the same factor. Blur, a lower render resolution and strong denoising remove the fine part first. So
each tile compares *fine / medium* between the two images: the light cancels out, the loss does not.
A drop of both together is reported apart, as faded contrast.
"""

from __future__ import annotations

from typing import Any

import numpy as np

TILE_PX = 32
_MIN_TILES = 12
_MIN_MEDIUM = 2.0 / 255.0  # RMS; under this, 8-bit rounding is a large part of the signal
_MIN_FINE = 1.0 / 255.0
LOST_RATIO = 0.80  # a tile that kept less than this share of its fine detail
GAINED_RATIO = 1.25
LOCAL_SHARE_PCT = 10.0  # this share of tiles is reported even when the typical tile did not change
_SOFTENED_MEDIUM = 0.5
_SAME_LIGHT = 0.10


def _smooth(a: np.ndarray, times: int) -> np.ndarray:
    for _ in range(times):
        p = np.pad(a, 1, mode="edge")
        a = (p[:-2, 1:-1] + 2.0 * p[1:-1, 1:-1] + p[2:, 1:-1]) * 0.25
        p = np.pad(a, 1, mode="edge")
        a = (p[1:-1, :-2] + 2.0 * p[1:-1, 1:-1] + p[1:-1, 2:]) * 0.25
    return a


def _tile_rms(a: np.ndarray, size: int) -> np.ndarray:
    rows, cols = a.shape[0] // size, a.shape[1] // size
    tiles = a[: rows * size, : cols * size].reshape(rows, size, cols, size)
    return np.sqrt((tiles * tiles).mean(axis=(1, 3)))


def _tile_mean(a: np.ndarray, size: int) -> np.ndarray:
    rows, cols = a.shape[0] // size, a.shape[1] // size
    return a[: rows * size, : cols * size].reshape(rows, size, cols, size).mean(axis=(1, 3))


def _bands(luma: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    luma = luma.astype(np.float32, copy=False)
    near = _smooth(luma, 1)
    far = _smooth(near, 5)
    return _tile_rms(luma - near, size), _tile_rms(near - far, size)


def compare_detail(reference: np.ndarray, candidate: np.ndarray, size: int = TILE_PX) -> tuple[dict[str, Any], np.ndarray | None]:
    """Fine-detail ratio (candidate / reference) with light cancelled out, and the ratio of each tile."""
    empty = {"measurable": False, "fine_structure_ratio": None, "detail_contrast_ratio": None,
             "tiles_lost_pct": None, "tiles_gained_pct": None, "tiles_faded_out_pct": None,
             "tiles_softened_pct": None, "tiles_used": 0}
    if reference.shape != candidate.shape or min(reference.shape) < size * 2:
        return empty, None
    ref_fine, ref_medium = _bands(reference, size)
    cand_fine, cand_medium = _bands(candidate, size)
    textured = (ref_medium >= _MIN_MEDIUM) & (ref_fine >= _MIN_FINE)
    readable = textured & (cand_medium >= _MIN_MEDIUM)
    count = int(readable.sum())
    if int(textured.sum()) < _MIN_TILES:
        return {**empty, "reason": "the reference has too little texture"}, None
    faded_out = round(100.0 * float((textured & ~readable).sum() / textured.sum()), 2)
    # Strong blur empties the medium band too. Light would have changed the tile's average along with it.
    ref_mean, cand_mean = _tile_mean(reference, size), _tile_mean(candidate, size)
    same_light = np.abs(cand_mean - ref_mean) <= _SAME_LIGHT * np.maximum(ref_mean, 0.05)
    softened = textured & same_light & (cand_medium < _SOFTENED_MEDIUM * ref_medium)
    softened_pct = round(100.0 * float(softened.sum() / textured.sum()), 2)
    contrast = round(float(np.median(cand_medium[textured] / ref_medium[textured])), 3)
    if count < _MIN_TILES:
        return {**empty, "detail_contrast_ratio": contrast, "tiles_faded_out_pct": faded_out,
                "tiles_softened_pct": softened_pct, "reason": "the candidate is too dark or faded to tell lost detail from hidden detail"}, None
    ratio = np.full(ref_fine.shape, np.nan)
    ratio[readable] = (cand_fine[readable] / cand_medium[readable]) / (ref_fine[readable] / ref_medium[readable])
    values = ratio[readable]
    return {
        "measurable": True,
        "fine_structure_ratio": round(float(np.median(values)), 3),
        "detail_contrast_ratio": contrast,
        "tiles_lost_pct": round(100.0 * float((values < LOST_RATIO).mean()), 2),
        "tiles_gained_pct": round(100.0 * float((values > GAINED_RATIO).mean()), 2),
        "tiles_faded_out_pct": faded_out,
        "tiles_softened_pct": softened_pct,
        "tiles_used": count,
    }, ratio


def direction(change: dict[str, Any]) -> str:
    """``less``, ``more``, ``mixed``, ``none`` or ``unknown`` for one :func:`compare_detail` result."""
    ratio = change.get("fine_structure_ratio")
    softened = (change.get("tiles_softened_pct") or 0.0) >= LOCAL_SHARE_PCT
    if ratio is None:
        return "less" if softened else "unknown"
    less = softened or ratio < 0.90 or change["tiles_lost_pct"] >= LOCAL_SHARE_PCT
    more = ratio > 1.10 or change["tiles_gained_pct"] >= LOCAL_SHARE_PCT
    return "mixed" if less and more else "less" if less else "more" if more else "none"
