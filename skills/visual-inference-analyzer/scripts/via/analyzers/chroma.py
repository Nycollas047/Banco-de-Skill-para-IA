"""Color distribution: HSV and CIE Lab statistics, palette, regional differences and A/B change.

Values come from encoded sRGB pixels assumed to be D65; embedded color profiles are not converted here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers.semantic_roi import rgb_to_lab

HUE_NAMES = (
    "red", "orange", "yellow", "lime", "green", "teal", "cyan", "azure", "blue", "violet", "magenta", "rose",
)
MIN_SATURATION, MIN_VALUE = 0.15, 0.10  # below these a hue is not meaningful
_SAMPLE = 200_000
_PALETTE_SIZE = 6
_LAB_BIN = 16.0
_MIN_PIXELS = 64


def saturation_and_hue(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """HSV saturation (0..1), hue in degrees and value (0..1)."""
    v = rgb.astype(np.float32) / 255.0
    high, low = v.max(axis=-1), v.min(axis=-1)
    span = high - low
    saturation = np.divide(span, high, out=np.zeros_like(high), where=high > 0)
    r, g, b = v[..., 0], v[..., 1], v[..., 2]
    safe = np.where(span > 0, span, 1.0)
    hue = np.where(high == r, (g - b) / safe % 6, np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4))
    return saturation, np.where(span > 0, hue * 60.0, 0.0), high


def _distribution(values: np.ndarray) -> np.ndarray:
    total = values.sum()
    return values / total if total > 0 else values.astype(np.float64)


def _hellinger(a: list[float], b: list[float]) -> float | None:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.sum() == 0 or y.sum() == 0:
        return None
    overlap = np.sqrt(_distribution(x) * _distribution(y)).sum()
    return round(float(np.sqrt(max(0.0, 1.0 - overlap))), 4)


def measure_chroma(
    rgb: np.ndarray, *, grid: tuple[int, int] = (3, 3), exclude_mask: np.ndarray | None = None
) -> dict[str, Any]:
    valid = np.ones(rgb.shape[:2], dtype=bool) if exclude_mask is None else ~exclude_mask
    count = int(valid.sum())
    if count < _MIN_PIXELS:
        return {"measurable": False, "reason": "too few pixels outside the excluded areas"}
    step = max(1, count // _SAMPLE)
    pixels = rgb[valid][::step]
    saturation, hue, value = saturation_and_hue(pixels)
    chromatic = (saturation >= MIN_SATURATION) & (value >= MIN_VALUE)
    hue_hist = np.bincount(((hue[chromatic] + 15.0) % 360 // 30).astype(np.int64), minlength=12)[:12]
    lab = rgb_to_lab(pixels)
    ab_hist = np.histogram2d(lab[:, 1], lab[:, 2], bins=16, range=((-128, 128), (-128, 128)))[0].ravel()
    share = _distribution(ab_hist)

    cells = np.clip(np.floor(lab / _LAB_BIN).astype(np.int64) + (0, 8, 8), 0, 15)
    keys = cells[:, 0] * 256 + cells[:, 1] * 16 + cells[:, 2]
    unique, inverse, sizes = np.unique(keys, return_inverse=True, return_counts=True)
    palette = []
    for index in np.argsort(-sizes, kind="stable")[:_PALETTE_SIZE]:
        members = inverse == index
        palette.append(
            {
                "rgb": [int(round(v)) for v in pixels[members].mean(axis=0)],
                "lab": [round(float(v), 2) for v in lab[members].mean(axis=0)],
                "pct": round(100.0 * float(sizes[index]) / len(pixels), 2),
            }
        )

    mean_lab = lab.mean(axis=0)
    regions = []
    cols, rows = grid
    height, width = valid.shape
    for row in range(rows):
        for col in range(cols):
            area = (slice(row * height // rows, (row + 1) * height // rows), slice(col * width // cols, (col + 1) * width // cols))
            inside = rgb[area][valid[area]]
            if len(inside) < _MIN_PIXELS:
                continue
            local = rgb_to_lab(inside[:: max(1, len(inside) // 20_000)]).mean(axis=0)
            regions.append({"col": col, "row": row, "delta_e76_from_mean": round(float(np.linalg.norm(local - mean_lab)), 2)})

    return {
        "measurable": True,
        "pixels_sampled": int(len(pixels)),
        "saturation_mean": round(float(saturation.mean()), 4),
        "saturation_p95": round(float(np.percentile(saturation, 95)), 4),
        "chromatic_pct": round(100.0 * float(chromatic.mean()), 2),
        "dominant_hue": HUE_NAMES[int(hue_hist.argmax())] if chromatic.mean() >= 0.01 else None,
        "hue_histogram": [int(n) for n in hue_hist],
        "lab_mean": [round(float(v), 2) for v in mean_lab],
        "chroma_mean": round(float(np.hypot(lab[:, 1], lab[:, 2]).mean()), 2),
        "chromatic_entropy_bits": round(float(-(share[share > 0] * np.log2(share[share > 0])).sum()), 3),
        "palette": palette,
        "most_different_region": max(regions, key=lambda r: r["delta_e76_from_mean"]) if regions else None,
        "ab_histogram": [int(n) for n in ab_hist],
    }


def _palette_distance(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> float:
    """Mean CIE76 distance from each color to the nearest one of the other palette, weighted by area."""
    x = np.asarray([p["lab"] for p in a], dtype=np.float64)
    y = np.asarray([p["lab"] for p in b], dtype=np.float64)
    table = np.linalg.norm(x[:, None] - y[None], axis=2)
    one = np.average(table.min(axis=1), weights=[p["pct"] for p in a])
    two = np.average(table.min(axis=0), weights=[p["pct"] for p in b])
    return round(float((one + two) / 2), 2)


def compare_chroma(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Change of the color distributions, candidate minus reference. No pixel correspondence is needed."""
    if not (reference.get("measurable") and candidate.get("measurable")):
        return {"palette_distance_e76": None, "comparison_note": "Not compared: one image has too few pixels."}
    lab_a, lab_b = reference["lab_mean"], candidate["lab_mean"]
    return {
        "palette_distance_e76": _palette_distance(reference["palette"], candidate["palette"]),
        "chromaticity_distance": _hellinger(reference["ab_histogram"], candidate["ab_histogram"]),
        "hue_distance": _hellinger(reference["hue_histogram"], candidate["hue_histogram"]),
        "saturation_delta": round(candidate["saturation_mean"] - reference["saturation_mean"], 4),
        "mean_shift_lab": [round(b - a, 2) for a, b in zip(lab_a, lab_b)],
    }


def color_difference(reference_rgb: np.ndarray, candidate_rgb: np.ndarray) -> np.ndarray:
    """CIE76 distance per pixel of two aligned images, computed in strips to bound memory."""
    out = np.empty(reference_rgb.shape[:2], dtype=np.float32)
    for top in range(0, out.shape[0], 256):
        strip = slice(top, top + 256)
        out[strip] = np.linalg.norm(rgb_to_lab(candidate_rgb[strip]) - rgb_to_lab(reference_rgb[strip]), axis=-1)
    return out
