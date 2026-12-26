"""PNG views of a frame sequence: timeline, where outliers happen, motion arrows and the worst frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.render import load_font
from via.visualization import colormaps
from via.visualization.maps import ADDED_RGB, LOST_RGB, _BACKGROUND, _footer, _save

_TEXT = (203, 213, 225)


def render_timeline(result: dict[str, Any], means: list[float], out_path: Path) -> Path:
    """Three fixed-axis panels over the frame index; repeated frames are marked on top."""
    width, panel, left = 900, 110, 56
    font = load_font(11)
    series = [
        ("changed pixels %", [row["changed_pct"] for row in result["transitions"]], 0, ADDED_RGB),
        ("temporal outliers %", [row["outlier_pct"] or 0.0 for row in result["frames"]], 1, LOST_RGB),
        ("mean luma 0-255", means, 0, (240, 228, 66)),
    ]
    img = Image.new("RGB", (width, panel * 3 + 8), _BACKGROUND)
    draw = ImageDraw.Draw(img)
    count = max(2, result["frame_count"])
    plot = width - left - 10
    for index, (label, values, offset, color) in enumerate(series):
        top = index * panel + 16
        height = panel - 26
        if index == 2:
            low, high = 0.0, 255.0
        else:
            low, high = 0.0, max(1.0, float(np.ceil(max(values, default=0.0))))
        draw.rectangle((left, top, left + plot, top + height), outline=(71, 85, 105))
        draw.text((left + 4, top - 14), label, fill=color, font=font)
        draw.text((6, top - 4), f"{high:g}", fill=_TEXT, font=font)
        draw.text((6, top + height - 8), f"{low:g}", fill=_TEXT, font=font)
        points = [
            (left + (offset + i) / (count - 1) * plot, top + height - (v - low) / (high - low) * height)
            for i, v in enumerate(values)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
    for i, row in enumerate(result["transitions"]):
        if row["probable_cut"]:
            x = left + (i + 0.5) / (count - 1) * plot
            draw.line((x, 16, x, 3 * panel), fill=(204, 121, 167), width=1)
        if row["duplicate"]:
            x = left + i / (count - 1) * plot
            draw.line((x, 16, x, 22), fill=(248, 250, 252), width=2)
    notes = [
        f"x = frame index, 0 to {count - 1}. Upper white ticks = repeated frame, pink line = probable cut. Panel scales: the first two adapt "
        "to the maximum shown at their left, luma is fixed.",
    ]
    return _save(_footer(img, notes), "Sequence timeline", out_path)


def render_outlier_frequency(frequency: np.ndarray, base_rgb: np.ndarray, out_path: Path, *, colormap: str) -> Path:
    """Screen positions colored by how often they were temporal outliers, over a dimmed frame."""
    base = (base_rgb.mean(axis=2, keepdims=True) * 0.35).repeat(3, axis=2)
    colored = colormaps.apply(frequency, colormap, 0.0, 0.5).astype(np.float32)
    weight = np.clip(np.nan_to_num(frequency) / 0.05, 0.0, 1.0)[..., None]
    img = Image.fromarray((base * (1 - weight) + colored * weight).astype(np.uint8))
    notes = [
        "Color = fraction of analyzed frames in which that screen position was a temporal outlier. Gray = "
        "dimmed peak frame, shown where the fraction is near zero.",
        f"Colormap {colormap}, fixed range 0..0.5, values above are clipped. Positions are on screen: with a "
        "moving camera one object leaves a trail here.",
    ]
    scale = (colormaps.lut(colormap), "0", "0.5+")
    return _save(_footer(img, notes, scale=scale), "Where temporal outliers happen", out_path)


def render_flow(fastest: dict[str, Any], out_path: Path) -> Path:
    """Arrows of the tracked points for the transition with the fastest motion."""
    img = Image.fromarray((fastest["rgb"] * 0.6).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    speed = max(float(fastest["speed"]), 1e-3)
    gain = max(1.0, min(8.0, 14.0 / speed))
    for (x, y), (dx, dy), ok in zip(fastest["points"], fastest["flow"], fastest["ok"]):
        if not ok:
            draw.point((float(x), float(y)), fill=(148, 163, 184))
            continue
        end = (float(x + dx * gain), float(y + dy * gain))
        draw.line((float(x), float(y), *end), fill=ADDED_RGB, width=1)
        draw.ellipse((end[0] - 1.5, end[1] - 1.5, end[0] + 1.5, end[1] + 1.5), fill=LOST_RGB)
    notes = [
        f"{fastest['from']} to {fastest['to']}. Line from each grid point, dot at its end, length x{gain:.1f}. "
        "Gray dot without line = not tracked (flat area or failed round trip).",
    ]
    return _save(_footer(img, notes), "Optical flow (sparse)", out_path)


def render_evidence_frames(peak: dict[str, Any], out_path: Path) -> Path:
    """The frame with most outliers between its neighbours, and a copy with the outliers painted."""
    marked = peak["frames"][1].copy()
    marked[peak["mask"]] = (255, 0, 255)
    tiles = [*peak["frames"], marked]
    labels = [*peak["names"], f"{peak['names'][1]} outliers"]
    h, w = marked.shape[:2]
    canvas = Image.new("RGB", (w * 2 + 6, h * 2 + 6), (255, 255, 255))
    font = load_font(12)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        image = Image.fromarray(tile)
        draw = ImageDraw.Draw(image)
        box = draw.textbbox((6, 4), label, font=font)
        draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill=_BACKGROUND)
        draw.text((6, 4), label, fill=(248, 250, 252), font=font)
        canvas.paste(image, ((index % 2) * (w + 6), (index // 2) * (h + 6)))
    notes = [
        "Previous, current and next frame, then the current one with temporal outliers in magenta. Look at the "
        "frames before naming a cause.",
    ]
    return _save(_footer(canvas, notes), "Peak outlier frame and neighbours", out_path)


def render_ghost(peak: dict[str, Any], out_path: Path) -> Path:
    """The frame with most trail-like pixels, and a copy with them painted."""
    marked = peak["rgb"].copy()
    marked[peak["mask"]] = (255, 0, 255)
    h, w = marked.shape[:2]
    canvas = Image.new("RGB", (w * 2 + 6, h), (255, 255, 255))
    canvas.paste(Image.fromarray(peak["rgb"]), (0, 0))
    canvas.paste(Image.fromarray(marked), (w + 6, 0))
    notes = [
        f"{peak['frame']}: in magenta, pixels that mix the old position of moving content with the uncovered "
        "background. A candidate only: motion blur, transparency and particles look the same.",
    ]
    return _save(_footer(canvas, notes), "Trail candidate", out_path)
