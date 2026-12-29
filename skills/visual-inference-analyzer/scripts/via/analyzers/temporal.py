"""EXPERIMENTAL temporal analysis of consecutive frames, streaming three at a time.

A still image or a frametime CSV cannot show flicker; only consecutive frames can. Camera or
object motion also changes pixels, so flicker is reported only for transitions without a
global shift, and ghosting is not detected.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from via.analyzers.fidelity import _overlap_ncc, _phase_corr_candidates
from via.core import ValidationError

_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_WIDTH = 640
_STEP = 8.0 / 255.0


def _load(path: Path, size: tuple[int, int] | None) -> tuple[np.ndarray, tuple[int, int]]:
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if size is None:
                width = min(_WIDTH, rgb.width)
                size = (width, max(1, round(rgb.height * width / rgb.width)))
            elif abs(rgb.width / rgb.height - size[0] / size[1]) > 0.02 * size[0] / size[1]:
                raise ValidationError("frame_size_mismatch", f"Frame aspect ratio differs from the first frame: {path.name}")
            data = np.asarray(rgb.resize(size, Image.BOX), dtype=np.float32) / np.float32(255.0)
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValidationError("frame_decode_error", f"Cannot read frame {path.name}: {exc}") from exc
    return data @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32), size


def _timestamps(path: Path | None, count: int) -> list[float] | None:
    if path is None:
        return None
    with open(path, newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    column = next((c for c in (rows[0] if rows else {}) if c.strip().lower() in ("timestamp_ms", "time_ms")), None)
    if column is None:
        raise ValidationError("bad_timestamps", "Timestamp CSV needs a timestamp_ms or time_ms column.")
    try:
        values = [float(r[column]) for r in rows]
    except (TypeError, ValueError) as exc:
        raise ValidationError("bad_timestamps", f"Non-numeric timestamp: {exc}") from exc
    if not all(math.isfinite(v) for v in values):
        raise ValidationError("bad_timestamps", "Timestamps must be finite numbers: the CSV has nan or inf.")
    if len(values) != count or any(b <= a for a, b in zip(values, values[1:])):
        raise ValidationError("bad_timestamps", f"Need {count} strictly increasing timestamps, got {len(values)} rows.")
    return values


def _global_shift(a: np.ndarray, b: np.ndarray) -> list[int]:
    """Integer shift that clearly beats zero shift, else [0, 0]."""
    zero, _ = _overlap_ncc(a, b, 0, 0)
    best, shift = zero, (0, 0)
    for dx, dy in _phase_corr_candidates(a, b, top_k=3, max_shift_frac=0.3):
        corr, overlap = _overlap_ncc(a, b, dx, dy)
        if overlap >= 50.0 and corr > best + 0.02:
            best, shift = corr, (dx, dy)
    return [int(shift[0]), int(shift[1])]


def analyze_sequence(frames_dir: Path, timestamps_csv: Path | None = None) -> dict[str, Any]:
    """Frame-to-frame change and alternation (flicker) statistics for a folder of frames."""
    if not frames_dir.is_dir():
        raise ValidationError("frames_not_found", f"--frames must be a directory: {frames_dir}")
    paths = sorted(p for p in frames_dir.iterdir() if p.suffix.lower() in _SUFFIXES)
    result: dict[str, Any] = {
        "status": "insufficient_data",
        "experimental": True,
        "frame_count": len(paths),
        "method": "luma at <= 640 px wide; change = |diff| > 8/255; flicker = change that reverses on the next transition",
        "limitations": [
            "Experimental: not validated against human judgement of flicker or shimmer.",
            "Real animation (particles, water, blinking lights) also alternates.",
            "Ghosting and edge shimmer are not identified separately.",
        ],
        "transitions": [],
    }
    if len(paths) < 3:
        result["limitations"].append("Need at least 3 consecutive frames.")
        return result
    stamps = _timestamps(timestamps_csv, len(paths))
    if stamps is None:
        result["limitations"].append("No timestamps: rates are per frame, not per second.")

    previous, size = _load(paths[0], None)
    previous_diff: np.ndarray | None = None
    previous_still = False
    flicker: list[float] = []
    means = [float(previous.mean(dtype=np.float64))]
    for index, path in enumerate(paths[1:], start=1):
        current, _ = _load(path, size)
        diff = current - previous
        shift = _global_shift(previous, current)
        still = shift == [0, 0]
        row: dict[str, Any] = {
            "from": paths[index - 1].name,
            "to": path.name,
            "changed_pct": round(float(np.mean(np.abs(diff) > _STEP, dtype=np.float64)) * 100.0, 3),
            "mean_abs_luma_0_255": round(float(np.mean(np.abs(diff), dtype=np.float64)) * 255.0, 3),
            "global_shift_px": shift,
            "flicker_pct": None,
        }
        if stamps is not None:
            row["interval_ms"] = round(stamps[index] - stamps[index - 1], 3)
        if previous_diff is not None and still and previous_still:
            reversed_change = (np.abs(previous_diff) > _STEP) & (np.abs(diff) > _STEP) & (previous_diff * diff < 0)
            value = float(np.mean(reversed_change, dtype=np.float64)) * 100.0
            row["flicker_pct"] = round(value, 3)
            flicker.append(value)
        result["transitions"].append(row)
        means.append(float(current.mean(dtype=np.float64)))
        previous, previous_diff, previous_still = current, diff, still

    result["status"] = "ok"
    result["analysis_resolution"] = list(size)
    result["mean_flicker_pct"] = round(float(np.mean(flicker)), 3) if flicker else None
    result["max_flicker_pct"] = round(max(flicker), 3) if flicker else None
    result["frames_usable_for_flicker"] = len(flicker)
    result["global_luma_range_0_255"] = round((max(means) - min(means)) * 255.0, 3)
    if not flicker:
        result["limitations"].append("The camera moved in every usable transition: flicker was not measured.")
    return result
