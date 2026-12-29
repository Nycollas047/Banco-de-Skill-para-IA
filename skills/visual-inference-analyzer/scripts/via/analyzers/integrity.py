"""What may have happened to a frame before it got here: resampling, few tonal levels, overlays, hard edges.

Every result is a candidate, not a finding about the file's history. In particular a 2x smooth upscale
is not detected: with half-pixel centres it leaves no periodic trace and looks like blur.

* Resampling: interpolating by a non-integer factor makes the second difference stronger at periodic
  positions. A peak must appear along columns AND rows. Frequencies 1/8 and 3/8 belong to 8x8 codecs
  and are ignored; 1/4 is ignored when a block grid or a lossy file is present.
* Nearest-neighbour upscale: neighbouring columns or rows are exactly equal at a fixed phase.

The thresholds were set on nine free-licence photographs and their resampled copies, in-sample.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

RESAMPLE_THRESHOLD = 4.5
LEVELS_THRESHOLD_PCT = 35.0
_MAX_SIDE = 1024
_CLIP_D2 = 40.0
_BAND = 0.25  # overlays are searched in the outer quarter of the frame


def _spectrum(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peak prominence of the column-wise mean absolute second difference."""
    second = np.abs(values[:, :-2] - 2.0 * values[:, 1:-1] + values[:, 2:])
    profile = np.minimum(second, _CLIP_D2).mean(axis=0)
    size = profile.size
    power = np.abs(np.fft.rfft((profile - profile.mean()) * np.hanning(size)))
    width = max(9, size // 40) | 1
    padded = np.pad(power, width // 2, mode="reflect")
    base = np.median(np.lib.stride_tricks.sliding_window_view(padded, width), axis=1)
    return np.fft.rfftfreq(size), power / np.maximum(base, 1e-9)


def detect_resampling(luma_255: np.ndarray, *, codec_grid: bool) -> dict[str, Any]:
    """Periodic interpolation traces. ``luma_255`` must be at native resolution."""
    h, w = luma_255.shape
    if min(h, w) < 128:
        return {"measurable": False, "detected": False, "reason": "shorter side under 128 px"}
    top, left = max(0, (h - _MAX_SIDE) // 2), max(0, (w - _MAX_SIDE) // 2)
    area = luma_255[top : top + _MAX_SIDE, left : left + _MAX_SIDE]

    nearest = _nearest_period(area)
    if nearest:
        return {"measurable": True, "detected": True, "method": "repeated_pixels", "strength": None,
                "period_px": float(nearest), "scale_candidates": [round(nearest / (nearest - 1), 3), float(nearest)]}

    freq_x, peak_x = _spectrum(area)
    freq_y, peak_y = _spectrum(area.T)
    step = 0.5 / len(freq_y)
    other = np.maximum.reduce([np.interp(freq_x + shift, freq_y, peak_y) for shift in (-step, 0.0, step)])
    both = np.minimum(peak_x, other)
    both[freq_x <= 0.04] = 0.0
    codec = [0.125, 0.375] + ([0.25, 0.5] if codec_grid else [])
    for frequency in codec:
        both[np.abs(freq_x - frequency) <= 0.004] = 0.0
    index = int(np.argmax(both))
    strength, frequency = float(both[index]), float(freq_x[index])
    result: dict[str, Any] = {"measurable": True, "detected": strength >= RESAMPLE_THRESHOLD,
                              "method": "interpolation_period", "strength": round(strength, 1)}
    if result["detected"]:
        # A trace at f cycles per pixel fits an upscale by 1/f or by 1/(1 - f).
        factors = sorted({round(1.0 / frequency, 2), round(1.0 / (1.0 - frequency), 2)})
        result.update(period_px=round(1.0 / frequency, 3), scale_candidates=factors)
    return result


def _nearest_period(area: np.ndarray) -> int | None:
    """2 or 3 when neighbours repeat exactly at one phase along both axes."""
    for period in (2, 3, 4):
        hits = 0
        for values in (area, area.T):
            equal = np.abs(np.diff(values, axis=1)) < 0.5
            usable = equal.shape[1] // period * period
            share = equal[:, :usable].reshape(equal.shape[0], -1, period).mean(axis=(0, 1))
            ordered = np.sort(share)
            # One phase always changes, the others almost never: that is what duplication does.
            if ordered[-1] > 0.98 and ordered[0] < 0.8:
                hits += 1
        if hits == 2:
            return period
    return None


def tonal_levels(rgb: np.ndarray, valid: np.ndarray | None = None) -> dict[str, Any]:
    """How many of the available levels between the darkest and brightest values are used."""
    pixels = rgb.reshape(-1, 3) if valid is None else rgb[valid]
    if pixels.shape[0] < 4096:
        return {"measurable": False, "reduced": False}
    shares, spans = [], []
    for channel in range(3):
        counts = np.bincount(pixels[:, channel], minlength=256)
        cumulative = np.cumsum(counts)
        low = int(np.searchsorted(cumulative, 0.005 * cumulative[-1]))
        high = int(np.searchsorted(cumulative, 0.995 * cumulative[-1]))
        span = high - low + 1
        used = int((counts[low : high + 1] > max(1, cumulative[-1] // 100000)).sum())
        spans.append(span)
        shares.append(100.0 * used / span)
    best = int(np.argmax(spans))
    if spans[best] < 8:
        # A flat frame (black, fade, fog, loading screen) has no range whose levels could be counted.
        return {"measurable": False, "reduced": False, "reason": "the picture spans fewer than 8 levels"}
    share = max(shares[c] for c in range(3) if spans[c] >= max(8, spans[best] // 2))
    return {"measurable": True, "levels_used_pct": round(share, 1), "range_levels": spans[best],
            "reduced": bool(share < LEVELS_THRESHOLD_PCT and spans[best] >= 64)}


def overlay_candidates(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Text-like marks (very bright, sharp, small strokes) in the outer quarter of the frame."""
    h, w = rgb.shape[:2]
    if min(h, w) < 160:
        return []
    values = rgb.astype(np.int16)
    bright = (values.min(axis=2) > 200) & (values.max(axis=2) - values.min(axis=2) < 40)
    luma = values @ np.array([54, 183, 19], dtype=np.int32) // 256
    jump = np.zeros((h, w), dtype=bool)
    jump[:, :-1] |= np.abs(np.diff(luma, axis=1)) > 80
    jump[:, 1:] |= jump[:, :-1]
    mark = bright & jump

    tile = max(16, min(h, w) // 40)
    rows, cols = h // tile, w // tile
    cut = (slice(0, rows * tile), slice(0, cols * tile))
    blocks = lambda a: a[cut].reshape(rows, tile, cols, tile).mean(axis=(1, 3))
    density, fill = blocks(mark), blocks(bright)
    # Strokes: enough sharp bright pixels, without the tile being a solid bright area (sky, snow).
    active = (density > 0.04) & (fill < 0.5)
    border = np.zeros_like(active)
    margin_y, margin_x = max(1, int(rows * _BAND)), max(1, int(cols * _BAND))
    border[:margin_y] = border[-margin_y:] = True
    border[:, :margin_x] = border[:, -margin_x:] = True
    active &= border

    boxes = []
    seen = np.zeros_like(active)
    for start in zip(*np.nonzero(active)):
        if seen[start]:
            continue
        seen[start] = True
        stack, cells = [start], []
        while stack:
            y, x = stack.pop()
            cells.append((y, x))
            for ny in range(max(0, y - 1), min(rows, y + 2)):
                for nx in range(max(0, x - 2), min(cols, x + 3)):
                    if active[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        if len(cells) < 3:
            continue
        ys, xs = [c[0] for c in cells], [c[1] for c in cells]
        y0, x0, y1, x1 = min(ys) * tile, min(xs) * tile, (max(ys) + 1) * tile, (max(xs) + 1) * tile
        boxes.append({"rect_pct": [round(100.0 * x0 / w, 1), round(100.0 * y0 / h, 1),
                                   round(100.0 * (x1 - x0) / w, 1), round(100.0 * (y1 - y0) / h, 1)],
                      "tiles": len(cells)})
    return sorted(boxes, key=lambda b: -b["tiles"])[:8]


def hard_edges(luma_255: np.ndarray) -> dict[str, Any]:
    """Share of slanted strong edges that jump in a single pixel (no anti-aliasing)."""
    a = luma_255
    if min(a.shape) < 16:
        return {"measurable": False}
    gx = a[1:-1, 2:] - a[1:-1, :-2]
    gy = a[2:, 1:-1] - a[:-2, 1:-1]
    slanted = (np.abs(gx) > 0.4 * np.abs(gy)) & (np.abs(gy) > 0.4 * np.abs(gx))
    centre = a[1:-1, 1:-2]
    step = np.abs(a[1:-1, 2:-1] - centre)
    span = np.abs(a[1:-1, 3:] - a[1:-1, :-3])
    edge = slanted[:, :-1] & (span > 40.0) & (step > 0.34 * span)
    count = int(edge.sum())
    if count < 200:
        return {"measurable": False, "slanted_edge_pixels": count}
    hard = edge & (step > 0.85 * span)
    return {"measurable": True, "slanted_edge_pixels": count, "hard_step_pct": round(100.0 * hard.sum() / count, 1)}


def _declared_chroma_subsampling(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            if image.format != "JPEG":
                return None
            from PIL.JpegImagePlugin import get_sampling

            return {0: "4:4:4", 1: "4:2:2", 2: "4:2:0"}.get(get_sampling(image), "other")
    except (OSError, ValueError, SyntaxError):
        return None


def black_bars(rgb: np.ndarray) -> dict[str, int] | None:
    """Uniform near-black bars on the four sides, in pixels. Reported, never trimmed here."""
    dark = rgb.max(axis=2) <= 12
    rows, cols = dark.mean(axis=1) > 0.995, dark.mean(axis=0) > 0.995
    if rows.all() or cols.all():
        return None
    bars = {"top": int(np.argmin(rows)), "bottom": int(np.argmin(rows[::-1])),
            "left": int(np.argmin(cols)), "right": int(np.argmin(cols[::-1]))}
    return bars if max(bars.values()) >= 4 else None


def inspect(path: Path, rgb: np.ndarray, quality: dict[str, Any]) -> dict[str, Any]:
    """Run every check on the native-resolution RGB frame and say what each result can mean."""
    luma = rgb.astype(np.float32) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    grid = bool(quality.get("suspected_prior_compression"))
    lossy = bool(quality.get("lossy_compression"))
    result: dict[str, Any] = {
        "measurable": True,
        "resampling": detect_resampling(luma, codec_grid=grid or lossy),
        "tonal_levels": tonal_levels(rgb),
        "hard_edges": hard_edges(luma[: _MAX_SIDE * 2, : _MAX_SIDE * 2]),
        "overlay_candidates": overlay_candidates(rgb),
        "black_bars_px": black_bars(rgb),
        "chroma_subsampling": _declared_chroma_subsampling(path),
    }
    notes = []
    resampling = result["resampling"]
    if resampling.get("detected"):
        factors = " or ".join(f"{f:g}x" for f in resampling["scale_candidates"])
        notes.append(f"Periodic interpolation trace: the frame was probably resampled (fits {factors}). "
                     "A screenshot of a scaled video or window does this.")
    if result["tonal_levels"].get("reduced"):
        notes.append("Few tonal levels are used: posterization, heavy quantization, or intentional flat art.")
    if grid:
        notes.append("8 px block grid: earlier lossy compression is likely; edge halos may be ringing from it.")
    if quality.get("low_high_frequency_content"):
        notes.append("Very little fine detail: blur, upscaling or compression; one frame cannot separate them.")
    if result["overlay_candidates"]:
        notes.append("Text-like marks near the border: if they are HUD or captions, pass them to --exclude-rect.")
    if result["hard_edges"].get("measurable") and result["hard_edges"]["hard_step_pct"] >= 50.0:
        notes.append("Most slanted edges jump in one pixel: compatible with aliasing, pixel art or text.")
    result["notes"] = notes
    result["resampled"] = bool(resampling.get("detected")) if resampling.get("measurable") else None
    result["levels_used_pct"] = result["tonal_levels"].get("levels_used_pct")
    result["hard_step_pct"] = result["hard_edges"].get("hard_step_pct")
    result["overlay_count"] = len(result["overlay_candidates"])
    result["limitations"] = ["A 2x smooth upscale is not detected.", "Heuristic thresholds, set in-sample."]
    return result
