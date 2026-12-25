"""PNG maps with title, color scale, range, unit, normalization note and source resolution."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.frequency import HIGH_LIMIT, LOW_LIMIT, RADIAL_MAX
from via.analyzers import dilate_3x3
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


def render_spectrum(luma: np.ndarray, out_path: Path, *, colormap: str, invalid: np.ndarray | None) -> Path:
    """Centered 2D power spectrum on a fixed log scale: center = 0, borders = 0.5 cycles per pixel."""
    h, w = luma.shape
    if invalid is not None and invalid.any():
        luma = np.where(invalid, luma[~invalid].mean(), luma).astype(np.float32)
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    centered = luma - np.float32(np.sum(luma * window) / window.sum())
    spectrum = np.fft.fftshift(np.fft.fft2(centered * window))
    power = (spectrum.real**2 + spectrum.imag**2) / (h * w * float(np.sum(window.astype(np.float64) ** 2)))
    log_power = np.log10(power + 1e-20).astype(np.float32)
    img = Image.fromarray(colormaps.apply(log_power, colormap, -12.0, -2.0))
    notes = [
        "Power of luma by spatial frequency. Center = coarse structure; left/right borders = 0.5 cycles/px in x, "
        "top/bottom = 0.5 in y. Isolated bright dots suggest repeating patterns.",
        f"Colormap {colormap}, fixed range log10 power -12..-2, values outside are clipped. " + _source(w, h),
    ]
    scale = (colormaps.lut(colormap), "1e-12", "1e-2")
    return _save(_footer(img, notes, scale=scale), "2D spectrum (log power)", out_path)


def render_radial_profile(result: dict[str, Any], reference: dict[str, Any] | None, out_path: Path) -> Path:
    """Mean power against radial frequency, on fixed axes. The reference is drawn too when given."""
    width, height, left, bottom = 640, 320, 48, 28
    img = Image.new("RGB", (width, height), _BACKGROUND)
    draw = ImageDraw.Draw(img)
    font = load_font(11)
    plot_w, plot_h = width - left - 12, height - bottom - 8

    def point(frequency: float, power: float) -> tuple[float, float]:
        level = min(max(np.log10(power + 1e-20), -12.0), -2.0)
        return left + frequency / RADIAL_MAX * plot_w, 8 + (-2.0 - level) / 10.0 * plot_h

    for exponent in range(-12, -1, 2):
        y = point(0, 10.0**exponent)[1]
        draw.line((left, y, width - 12, y), fill=(51, 65, 85))
        draw.text((6, y - 6), f"1e{exponent}", fill=(203, 213, 225), font=font)
    for frequency, label in ((0.0, "0"), (LOW_LIMIT, "0.1"), (HIGH_LIMIT, "0.25"), (0.5, "0.5"), (0.7, "0.7")):
        x = point(frequency, 1.0)[0]
        draw.line((x, 8, x, 8 + plot_h), fill=(71, 85, 105))
        draw.text((x - 8, 14 + plot_h), label, fill=(203, 213, 225), font=font)

    curves = [(result, ADDED_RGB)] if reference is None else [(reference, LOST_RGB), (result, ADDED_RGB)]
    for data, color in curves:
        profile = data.get("radial_profile")
        if not profile:
            continue
        points = [point(f, p) for f, p in zip(profile["frequency"], profile["mean_power"]) if p > 0]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
    keys = [(ADDED_RGB, "this image")] if reference is None else [(LOST_RGB, "A (reference)"), (ADDED_RGB, "B")]
    notes = [
        "x = radial frequency (cycles per pixel), y = mean power (log). Vertical lines mark the band limits "
        "0.1 and 0.25, and 0.5 (axis limit).",
        "Curves use each full frame at analysis resolution (after --register, the B/A ratios use the common area).",
    ]
    return _save(_footer(img, notes, keys=keys), "Radial power spectrum", out_path)


def render_frequency_grid(
    grid: list[list[float | None]], size: tuple[int, int], out_path: Path, *, colormap: str
) -> Path:
    w, h = size
    cells = np.array([[np.nan if v is None else v for v in row] for row in grid], dtype=np.float32)
    ys = np.linspace(0, h, cells.shape[0] + 1).astype(int)
    xs = np.linspace(0, w, cells.shape[1] + 1).astype(int)
    values = np.repeat(np.repeat(cells, np.diff(ys), axis=0), np.diff(xs), axis=1)
    img = Image.fromarray(colormaps.apply(values, colormap, 0.0, 50.0))
    notes = [
        "Share of each cell's luma variation at 0.25 cycles/px or finer. It is a proportion, not an amount: "
        "a faint noisy cell can score high. Gray = flat or tiny cell.",
        f"Colormap {colormap}, fixed range 0..50%, values above are clipped. " + _source(w, h),
    ]
    scale = (colormaps.lut(colormap), "0%", "50%+")
    return _save(_footer(img, notes, scale=scale), "High-frequency share by cell", out_path)


_REGION_COLORS = ((230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66), (213, 94, 0), (204, 121, 167))


def render_regions(rgb: np.ndarray, masks: dict[str, np.ndarray], out_path: Path) -> Path:
    """Outline and label of every annotated region over the image."""
    canvas = (rgb * 0.75).astype(np.uint8)
    for index, mask in enumerate(masks.values()):
        # Pad with "outside" so a region touching the image border still gets an outline there.
        outside = np.pad(~mask, 1, constant_values=True)
        for _ in range(2):
            outside = dilate_3x3(outside)
        eroded = ~outside[1:-1, 1:-1]
        canvas[mask & ~eroded] = _REGION_COLORS[index % len(_REGION_COLORS)]
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    font = load_font(12)
    for index, (name, mask) in enumerate(masks.items()):
        ys, xs = np.nonzero(mask)
        if ys.size:
            position = (int(xs.min()) + 4, int(ys.min()) + 4)
            box = draw.textbbox(position, name, font=font)
            draw.rectangle((box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2), fill=_BACKGROUND)
            draw.text(position, name, fill=_REGION_COLORS[index % len(_REGION_COLORS)], font=font)
    notes = ["Regions as annotated by the user; VIA does not check what they contain. " + _source(img.width, img.height)]
    return _save(_footer(img, notes), "Annotated regions", out_path)


def render_registration(ref_rgb: np.ndarray, cand_rgb: np.ndarray, transform: dict[str, Any], out_path: Path) -> Path:
    """Checkerboard of the reference and the registered candidate: broken lines show misalignment."""
    h, w = ref_rgb.shape[:2]
    side = max(16, min(h, w) // 8)
    ys, xs = np.mgrid[0:h, 0:w]
    tiles = ((ys // side + xs // side) % 2 == 1)[..., None]
    img = Image.fromarray(np.where(tiles, cand_rgb, ref_rgb).astype(np.uint8))
    title = (
        f"A/B registered | scale {transform['scale']} | rotation {transform['rotation_deg']} deg | "
        f"shift {transform['shift_xy']} px"
    )
    notes = [
        "Alternating squares of A and the transformed B. Lines that continue across squares are aligned; "
        "steps or double lines are not. Only the area both frames cover is shown. " + _source(w, h),
    ]
    return _save(_footer(img, notes), title, out_path)
