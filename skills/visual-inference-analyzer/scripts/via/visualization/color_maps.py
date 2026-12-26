"""Tone and color maps and charts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.chroma import HUE_NAMES, saturation_and_hue
from via.analyzers.tone import TILE_PX, tile_std
from via.render import load_font
from via.visualization.maps import _BACKGROUND, _footer, _save, render_scalar

_TEXT = (248, 250, 252)


def render_local_contrast(luma: np.ndarray, out_path: Path, *, colormap: str, exclude: np.ndarray | None) -> Path:
    tiles = tile_std(luma, None if exclude is None else ~exclude)
    if tiles.size == 0:
        tiles = np.full((1, 1), np.nan)
    grown = np.repeat(np.repeat(np.nan_to_num(tiles), TILE_PX, axis=0), TILE_PX, axis=1)
    invalid = np.repeat(np.repeat(~np.isfinite(tiles), TILE_PX, axis=0), TILE_PX, axis=1)
    # The last partial row and column of tiles repeat their neighbor so the map keeps the image size.
    pad = ((0, luma.shape[0] - grown.shape[0]), (0, luma.shape[1] - grown.shape[1]))
    pad = tuple((0, max(0, n)) for _, n in pad)
    grown = np.pad(grown, pad, mode="edge")[: luma.shape[0], : luma.shape[1]]
    invalid = np.pad(invalid, pad, mode="edge")[: luma.shape[0], : luma.shape[1]]
    return render_scalar(
        grown, out_path, title="Local contrast (16 px tiles)", colormap=colormap, vmin=0.0, vmax=0.25,
        low_label="0", high_label="0.25+", notes=["Standard deviation of encoded luma in each tile."],
        invalid=invalid if invalid.any() else None,
    )


def render_saturation(rgb: np.ndarray, out_path: Path, *, colormap: str, invalid: np.ndarray | None) -> Path:
    return render_scalar(
        saturation_and_hue(rgb)[0], out_path, title="HSV saturation", colormap=colormap, vmin=0.0, vmax=1.0,
        low_label="gray", high_label="pure", notes=["Saturation is high in dark, noisy areas too."], invalid=invalid,
    )


def render_tone_histogram(result: dict[str, Any], out_path: Path) -> Path:
    width, row = 512, 90
    img = Image.new("RGB", (width, 4 * row), _BACKGROUND)
    draw, font = ImageDraw.Draw(img), load_font(11)
    colors = {"luma": _TEXT, "r": (248, 113, 113), "g": (74, 222, 128), "b": (96, 165, 250)}
    for index, (name, color) in enumerate(colors.items()):
        counts = np.asarray(result["histograms"][name], dtype=np.float64)
        heights = counts / max(counts.max(), 1) * (row - 20)
        base = (index + 1) * row - 4
        for position, height in enumerate(heights):
            draw.rectangle((position * 8, base - height, position * 8 + 6, base), fill=color)
        draw.text((6, index * row + 2), f"{name}: tallest bin = {int(counts.max())} pixels", fill=color, font=font)
    notes = ["64 bins, dark left, bright right. Each row is scaled to its own tallest bin."]
    return _save(_footer(img, notes), "Luma and RGB histograms", out_path)


def render_hue(result: dict[str, Any], out_path: Path) -> Path:
    swatches = [Image.new("HSV", (1, 1), (int(i * 255 / 12), 220, 230)).convert("RGB").getpixel((0, 0)) for i in range(12)]
    counts = np.asarray(result["hue_histogram"], dtype=np.float64)
    share = counts / max(counts.sum(), 1)
    img = Image.new("RGB", (480, 12 * 20 + 8), _BACKGROUND)
    draw, font = ImageDraw.Draw(img), load_font(11)
    for index, name in enumerate(HUE_NAMES):
        top = 4 + 20 * index
        draw.text((6, top + 2), name, fill=_TEXT, font=font)
        draw.rectangle((70, top, 70 + 340 * share[index], top + 15), fill=swatches[index])
        draw.text((418, top + 2), f"{100 * share[index]:.1f}%", fill=_TEXT, font=font)
    notes = [f"Share of saturated pixels per hue range. {result['chromatic_pct']}% of the pixels have a hue."]
    return _save(_footer(img, notes), "Hue distribution", out_path)


def render_palette(result: dict[str, Any], out_path: Path) -> Path:
    img = Image.new("RGB", (480, 34 * len(result["palette"]) + 8), _BACKGROUND)
    draw, font = ImageDraw.Draw(img), load_font(11)
    for index, color in enumerate(result["palette"]):
        top = 4 + 34 * index
        draw.rectangle((6, top, 120, top + 28), fill=tuple(color["rgb"]), outline=(148, 163, 184))
        draw.text((130, top + 8), f"RGB {color['rgb']}  {color['pct']}% of pixels", fill=_TEXT, font=font)
    notes = ["Most populated CIE Lab cells (16 units); each swatch is the mean color of its cell."]
    return _save(_footer(img, notes), "Main colors", out_path)


def render_color_difference(difference: dict[str, Any], out_path: Path, *, colormap: str) -> Path:
    return render_scalar(
        difference["values"], out_path, title="Color difference A to B (CIE76)", colormap=colormap, vmin=0.0,
        vmax=20.0, low_label="0", high_label="20+",
        notes=["Per-pixel Lab distance of the aligned pair. It does not say which image is right."],
        invalid=difference["invalid"],
    )


def render_ssim(data: dict[str, Any], out_path: Path, *, colormap: str) -> Path:
    return render_scalar(
        data["values"], out_path, title="Luminance SSIM A to B", colormap=colormap, vmin=0.0, vmax=1.0,
        low_label="0 or less", high_label="1 = same",
        notes=["Each pixel is the SSIM of its Gaussian window. It measures difference, not which image is right."],
        invalid=data["invalid"],
    )
