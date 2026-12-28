"""Tonal distribution: percentiles, shadow/mid/highlight shares, local contrast, clipping and A/B change.

All values describe the encoded sRGB image (Rec. 709 luma), not light in the scene or on a display.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SHADOW_BELOW = 0.25
HIGHLIGHT_ABOVE = 0.75
CLIP_LOW, CLIP_HIGH = 2, 253  # same limits as the neutral-sample check of the photometric analyzer
TILE_PX = 16
FLAT_TILE_STD = 0.02
HIST_BINS = 64
_MIN_PIXELS = 64


def tile_std(luma: np.ndarray, valid: np.ndarray | None = None, tile: int = TILE_PX) -> np.ndarray:
    """Standard deviation of luma in each tile; NaN where a tile is mostly excluded."""
    rows, cols = luma.shape[0] // tile, luma.shape[1] // tile
    if rows == 0 or cols == 0:
        return np.full((0, 0), np.nan)
    blocks = luma[: rows * tile, : cols * tile].reshape(rows, tile, cols, tile).astype(np.float64)
    out = blocks.std(axis=(1, 3))
    if valid is not None:
        share = valid[: rows * tile, : cols * tile].reshape(rows, tile, cols, tile).mean(axis=(1, 3))
        out = np.where(share >= 0.75, out, np.nan)
    return out


def measure_tone(
    rgb: np.ndarray, luma: np.ndarray, *, exclude_mask: np.ndarray | None = None,
    bands: tuple[float, float] = (SHADOW_BELOW, HIGHLIGHT_ABOVE),
) -> dict[str, Any]:
    valid = None if exclude_mask is None else ~exclude_mask
    values = luma.ravel() if valid is None else luma[valid]
    if values.size < _MIN_PIXELS:
        return {"measurable": False, "reason": "too few pixels outside the excluded areas"}
    pixels = rgb.reshape(-1, 3) if valid is None else rgb[valid]
    p01, p05, p50, p95, p99 = (float(v) for v in np.percentile(values, (1, 5, 50, 95, 99)))
    shadows = float((values < bands[0]).mean())
    highlights = float((values > bands[1]).mean())
    histograms = {"luma": np.histogram(values, bins=HIST_BINS, range=(0.0, 1.0))[0]}
    for index, name in enumerate("rgb"):
        histograms[name] = np.histogram(pixels[:, index], bins=HIST_BINS, range=(0, 256))[0]
    share = histograms["luma"] / histograms["luma"].sum()
    local = tile_std(luma, valid)
    local = local[np.isfinite(local)]
    clip = {
        f"{name}_{end}_pct": round(100.0 * float(hit), 3)
        for index, name in enumerate("rgb")
        for end, hit in (("high", (pixels[:, index] >= CLIP_HIGH).mean()), ("low", (pixels[:, index] <= CLIP_LOW).mean()))
    }
    return {
        "measurable": True,
        "percentiles": {k: round(v, 4) for k, v in zip(("p01", "p05", "p50", "p95", "p99"), (p01, p05, p50, p95, p99))},
        "contrast_p95_p05": round(p95 - p05, 4),
        "contrast_p99_p01": round(p99 - p01, 4),
        "entropy_bits": round(float(-(share[share > 0] * np.log2(share[share > 0])).sum()), 3),
        "entropy_scale": f"0-{np.log2(HIST_BINS):g} bits ({HIST_BINS} luma bins); not comparable with the 8-bit entropy of 'photometric'",
        "shadow_pct": round(100.0 * shadows, 2),
        "midtone_pct": round(100.0 * (1.0 - shadows - highlights), 2),
        "highlight_pct": round(100.0 * highlights, 2),
        "band_limits": list(bands),
        "local_contrast_median": round(float(np.median(local)), 4) if local.size else None,
        "local_contrast_p90": round(float(np.percentile(local, 90)), 4) if local.size else None,
        "flat_tiles_pct": round(100.0 * float((local < FLAT_TILE_STD).mean()), 2) if local.size else None,
        "clipping": clip,
        "histograms": {k: [int(n) for n in v] for k, v in histograms.items()},
    }


def compare_tone(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Candidate minus reference for the distributions. No pixel correspondence is needed."""
    if not (reference.get("measurable") and candidate.get("measurable")):
        return {"median_delta": None, "comparison_note": "Not compared: one image has too few pixels."}

    def delta(a: float | None, b: float | None, digits: int = 4) -> float | None:
        return None if a is None or b is None else round(b - a, digits)

    a = np.asarray(reference["histograms"]["luma"], dtype=np.float64)
    b = np.asarray(candidate["histograms"]["luma"], dtype=np.float64)
    return {
        "median_delta": delta(reference["percentiles"]["p50"], candidate["percentiles"]["p50"]),
        "contrast_delta": delta(reference["contrast_p95_p05"], candidate["contrast_p95_p05"]),
        "local_contrast_delta": delta(reference["local_contrast_median"], candidate["local_contrast_median"]),
        "shadow_delta_pct": delta(reference["shadow_pct"], candidate["shadow_pct"], 2),
        "highlight_delta_pct": delta(reference["highlight_pct"], candidate["highlight_pct"], 2),
        "histogram_distance": round(float(np.sqrt(max(0.0, 1.0 - np.sqrt(a / a.sum() * b / b.sum()).sum()))), 4),
    }
