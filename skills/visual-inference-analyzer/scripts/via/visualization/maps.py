"""PNG maps with title, color scale, range, unit, normalization note and source resolution."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.core import atomic_save_png
from via.render import _attach_top_banner, load_font
from via.visualization import colormaps

LOST_RGB = (230, 159, 0)
ADDED_RGB = (86, 180, 233)
COMMON_RGB = (255, 255, 255)
_MIN_WIDTH = 480
_BACKGROUND = (15, 23, 42)


def _footer(
    img: Image.Image,
    notes: list[str],
    scale: tuple[np.ndarray, str, str] | None = None,
    keys: list[tuple[tuple[int, int, int], str]] | None = None,
) -> Image.Image:
    """Bottom panel: an optional color bar or color keys, then the notes wrapped to the width."""
    width = max(img.width, _MIN_WIDTH)
    font = load_font(11)
    lines = [line for note in notes for line in textwrap.wrap(note, max(20, (width - 16) // 7))]
    head = 24 if (scale or keys) else 4
    canvas = Image.new("RGB", (width, img.height + head + 15 * len(lines) + 6), _BACKGROUND)
    canvas.paste(img, (0, 0))
    draw = ImageDraw.Draw(canvas)
    top = img.height + 6
    if scale:
        table, low, high = scale
        bar_w = min(256, width - 200)
        ramp = table[np.linspace(0, 255, bar_w).astype(np.uint8)]
        canvas.paste(Image.fromarray(np.repeat(ramp[None], 12, axis=0)), (100, top))
        draw.text((8, top - 1), low, fill=(248, 250, 252), font=font)
        draw.text((106 + bar_w, top - 1), high, fill=(248, 250, 252), font=font)
    if keys:
        x = 8
        for color, label in keys:
            draw.rectangle((x, top, x + 11, top + 11), fill=color, outline=(148, 163, 184))
            draw.text((x + 17, top - 1), label, fill=(248, 250, 252), font=font)
            x += 34 + 7 * len(label)
    for row, line in enumerate(lines):
        draw.text((8, img.height + head + 15 * row), line, fill=(203, 213, 225), font=font)
    return canvas


def _save(img: Image.Image, title: str, out_path: Path) -> Path:
    return atomic_save_png(_attach_top_banner(img, title), out_path)


def _source(width: int, height: int) -> str:
    return f"Source analysis resolution {width}x{height}."


def render_scalar(
    values: np.ndarray,
    out_path: Path,
    *,
    title: str,
    colormap: str,
    vmin: float,
    vmax: float,
    low_label: str,
    high_label: str,
    notes: list[str],
    invalid: np.ndarray | None = None,
) -> Path:
    """One number per pixel on a fixed range, so two images can be compared by eye."""
    h, w = values.shape
    img = Image.fromarray(colormaps.apply(values, colormap, vmin, vmax, invalid))
    notes = [*notes, f"Colormap {colormap}, fixed range {vmin:g}..{vmax:g}, values outside are clipped.", _source(w, h)]
    if invalid is not None:
        notes.append("Gray = excluded area.")
    return _save(_footer(img, notes, scale=(colormaps.lut(colormap), low_label, high_label)), title, out_path)


def render_luminance(luma: np.ndarray, out_path: Path, *, colormap: str, invalid: np.ndarray | None) -> Path:
    return render_scalar(
        luma,
        out_path,
        title="Encoded luminance (false color)",
        colormap=colormap,
        vmin=0.0,
        vmax=1.0,
        low_label="luma 0",
        high_label="luma 1",
        notes=["Rec. 709 luma of the encoded sRGB values. It is not physical light and not temperature."],
        invalid=invalid,
    )


def render_edge_magnitude(
    magnitude: np.ndarray, out_path: Path, *, operator: str, colormap: str, invalid: np.ndarray | None
) -> Path:
    return render_scalar(
        magnitude,
        out_path,
        title=f"Edge strength ({operator} gradient, unsmoothed)",
        colormap=colormap,
        vmin=0.0,
        vmax=0.25,
        low_label="0",
        high_label="0.25+",
        notes=["Unit: luma change per pixel (luma 0..1)."],
        invalid=invalid,
    )


def render_edge_mask(edges: np.ndarray, out_path: Path, *, thresholds: tuple[float, float]) -> Path:
    h, w = edges.shape
    img = Image.fromarray((edges * np.uint8(255)).astype(np.uint8)).convert("RGB")
    notes = [
        f"Thin edges: smoothed gradient, non-maximum suppression, hysteresis {thresholds[0]:g}/{thresholds[1]:g} "
        "luma per pixel.",
        "A line is a luminance change, not necessarily an object outline. " + _source(w, h),
    ]
    return _save(_footer(img, notes, keys=[(COMMON_RGB, "edge"), ((0, 0, 0), "no edge")]), "Detected edges", out_path)


def render_edge_orientation(detected: dict[str, np.ndarray], out_path: Path) -> Path:
    edges, gx, gy = detected["edges"], detected["gx"], detected["gy"]
    h, w = edges.shape
    line = np.mod(np.degrees(np.arctan2(gy, gx)) + 90.0, 180.0).astype(np.float32)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[edges] = colormaps.lut("orientation")[(line[edges] / 180.0 * 255.0).astype(np.uint8)]
    notes = [
        "Color = direction of the edge line in the image: 0 horizontal, 90 vertical. Cyclic: 180 equals 0.",
        "Black = no edge. " + _source(w, h),
    ]
    scale = (colormaps.lut("orientation"), "0 deg", "180 deg")
    return _save(_footer(Image.fromarray(rgb), notes, scale=scale), "Edge orientation", out_path)


def render_edge_density(
    grid: list[list[float | None]], size: tuple[int, int], out_path: Path, *, colormap: str
) -> Path:
    w, h = size
    cells = np.array([[np.nan if v is None else v for v in row] for row in grid], dtype=np.float32)
    ys = np.linspace(0, h, cells.shape[0] + 1).astype(int)
    xs = np.linspace(0, w, cells.shape[1] + 1).astype(int)
    values = np.repeat(np.repeat(cells, np.diff(ys), axis=0), np.diff(xs), axis=1)
    img = Image.fromarray(colormaps.apply(values, colormap, 0.0, 30.0))
    notes = [
        "Edge pixels as % of the usable pixels in each grid cell. Gray = fully excluded cell.",
        f"Colormap {colormap}, fixed range 0..30%, values above are clipped. " + _source(w, h),
    ]
    scale = (colormaps.lut(colormap), "0%", "30%+")
    return _save(_footer(img, notes, scale=scale), "Edge density by cell", out_path)


def render_edge_diff(base_luma: np.ndarray, difference: dict[str, Any], out_path: Path) -> Path:
    """Candidate dimmed, with common, lost and added edges drawn on it."""
    h, w = base_luma.shape
    rgb = np.repeat((base_luma * 70.0).astype(np.uint8)[..., None], 3, axis=2)
    rgb[difference["common_mask"]] = COMMON_RGB
    rgb[difference["lost_mask"]] = LOST_RGB
    rgb[difference["added_mask"]] = ADDED_RGB
    title = f"Edges A/B | kept {difference['retained_pct']}% of reference | new {difference['added_pct']}% of candidate"
    notes = [
        f"Edges within {difference['tolerance_px']} px count as the same. Area shown is the overlap after alignment.",
        "Base image = dimmed candidate. "
        "Only in A can also mean the edge got too soft for the threshold. Lighting, motion or compression also move edges. "
        + _source(w, h),
    ]
    keys = [(COMMON_RGB, "in both"), (LOST_RGB, "only in A"), (ADDED_RGB, "only in B")]
    return _save(_footer(Image.fromarray(rgb), notes, keys=keys), title, out_path)
