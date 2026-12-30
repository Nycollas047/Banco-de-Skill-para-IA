"""Lazy-imported visual map renderers with 256-entry LUTs, native 3x zoom, and atomic PNG saves."""

from __future__ import annotations

import os
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from via import __version__
from via.analyzers.spatial import GRID_ALPHA, GRID_BASE_LEVEL, GRID_DARK_TEXT, TIERS
from via.core import atomic_save_png, resize_image_safe


_FONT_NAMES = (
    "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "NotoSans-Bold.ttf", "NotoSans[wght].ttf", "NotoSans-Regular.ttf",
    "LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf", "OpenSans-Bold.ttf", "Roboto-Bold.ttf", "Ubuntu-B.ttf",
    "FreeSansBold.ttf", "Arial Bold.ttf", "arialbd.ttf", "segoeui.ttf", "Arial.ttf", "arial.ttf",
)
_FONT_FOLDERS = (
    "/usr/share/fonts", "/usr/local/share/fonts", "/run/host/fonts", "~/.local/share/fonts", "~/.fonts",
    "/System/Library/Fonts", "/Library/Fonts", "C:/Windows/Fonts",
)
_ACCENTS = "áâãàçéêíóôõú"


class _PlainFont(ImageFont.FreeTypeFont):
    """Pillow's own font has no accented letters and draws an empty box: write 'media', not a box, for 'média'."""

    def getmask2(self, text, *args, **kwargs):
        return super().getmask2(_unaccented(text), *args, **kwargs)

    def getbbox(self, text, *args, **kwargs):
        return super().getbbox(_unaccented(text), *args, **kwargs)

    def getlength(self, text, *args, **kwargs):
        return super().getlength(_unaccented(text), *args, **kwargs)


def _unaccented(text: str) -> str:
    text = text.translate({0x2192: "->", 0x2014: "-", 0x2013: "-", 0xD7: "x", 0x2265: ">=", 0x2264: "<=", 0xB7: "-"})
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _writes_accents(font: ImageFont.FreeTypeFont) -> bool:
    missing = bytes(font.getmask("\uffff"))
    return all(bytes(font.getmask(letter)) != missing for letter in _ACCENTS)


@lru_cache(maxsize=1)
def _font_file() -> str | None:
    """First installed font, in the order above, that really has the Portuguese letters."""
    found: dict[str, str] = {}
    for folder in _FONT_FOLDERS:
        for root, _, files in os.walk(os.path.expanduser(folder)):
            for name in files:
                if name in _FONT_NAMES:
                    found.setdefault(name, os.path.join(root, name))
    for name in _FONT_NAMES:
        if name in found:
            try:
                if _writes_accents(ImageFont.truetype(found[name], 16)):
                    return found[name]
            except OSError:
                continue
    return None


@lru_cache(maxsize=32)
def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Cached font that never draws an empty box for an accented letter."""
    clamped = max(8, int(size))
    path = _font_file()
    if path is not None:
        return ImageFont.truetype(path, clamped)
    font = ImageFont.load_default(clamped)
    if isinstance(font, ImageFont.FreeTypeFont) and not _writes_accents(font):
        font.__class__ = _PlainFont
    return font


def _build_light_flow_lut() -> np.ndarray:
    """Precompute 256-entry uint8 Jet-like colormap LUT for light-flow rendering."""
    v = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.clip(np.minimum(4.0 * v - 1.5, -4.0 * v + 4.5), 0.0, 1.0)
    g = np.clip(np.minimum(4.0 * v - 0.5, -4.0 * v + 3.5), 0.0, 1.0)
    b = np.clip(np.minimum(4.0 * v + 0.5, -4.0 * v + 2.5), 0.0, 1.0)
    return np.stack([r, g, b], axis=1).__mul__(255.0).round().astype(np.uint8)


def _build_diff_lut() -> np.ndarray:
    """Precompute 256-entry uint8 colormap LUT for amplified A/B pixel diff rendering."""
    v = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.clip(v * 2.0, 0.0, 1.0)
    g = np.clip((v - 0.45) * 2.2, 0.0, 1.0)
    b = np.clip(np.where(v < 0.5, v * 1.6, (1.0 - v) * 1.2), 0.0, 1.0)
    return np.stack([r, g, b], axis=1).__mul__(255.0).round().astype(np.uint8)


_LIGHT_FLOW_LUT = _build_light_flow_lut()
_DIFF_LUT = _build_diff_lut()


def _draw_exclude_rects(
    overlay: Image.Image,
    exclude_rects_pct: list[list[float]] | None,
) -> None:
    """Draw subtle semi-transparent outlines and diagonal hatching for excluded rectangles."""
    if not exclude_rects_pct:
        return
    w, h = overlay.size
    draw = ImageDraw.Draw(overlay)
    for rect in exclude_rects_pct:
        if len(rect) != 4:
            continue
        x, y, rw, rh = [float(v) for v in rect]
        x0 = max(0, min(w - 1, int(round(w * x / 100.0))))
        y0 = max(0, min(h - 1, int(round(h * y / 100.0))))
        x1 = max(x0 + 1, min(w - 1, int(round(w * (x + rw) / 100.0))))
        y1 = max(y0 + 1, min(h - 1, int(round(h * (y + rh) / 100.0))))
        draw.rectangle(
            [x0, y0, x1, y1],
            fill=(15, 23, 42, 95),
            outline=(248, 113, 113, 210),
            width=2,
        )
        # Subtle 45-degree diagonal hatching clipped cleanly inside [x0..x1, y0..y1]
        step = max(8, min(18, max(x1 - x0, y1 - y0) // 10))
        box_w = x1 - x0
        box_h = y1 - y0
        for offset in range(-box_h, box_w, step):
            lx0 = x0 + max(0, offset)
            ly0 = y0 + max(0, -offset)
            d_max = min(x1 - lx0, y1 - ly0)
            if d_max > 0:
                draw.line(
                    [(lx0, ly0), (lx0 + d_max, ly0 + d_max)],
                    fill=(248, 113, 113, 125),
                    width=1,
                )


def _attach_top_banner(img: Image.Image, text: str) -> Image.Image:
    """Attach a top header bar sized safely for both tiny and large images (never clips off-canvas)."""
    w, h = img.size
    font_size = 13 if w >= 360 else 11 if w >= 200 else 9
    font = load_font(font_size)

    # Measure text width safely across Pillow versions
    tmp_draw = ImageDraw.Draw(img)
    try:
        bbox = tmp_draw.textbbox((0, 0), text, font=font)
        text_w = int(bbox[2] - bbox[0])
        text_h = int(bbox[3] - bbox[1])
    except Exception:
        text_w = len(text) * (font_size // 2 + 2)
        text_h = font_size + 2

    bar_h = max(24, text_h + 12)
    out_w = max(w, min(max(w, text_w + 20), 900))
    canvas = Image.new("RGB", (out_w, h + bar_h), (15, 23, 42))
    canvas.paste(img, (0, bar_h))
    draw = ImageDraw.Draw(canvas)

    # Truncate cleanly only if text still exceeds out_w - 16
    display_text = text
    max_chars = max(8, (out_w - 16) // max(5, font_size // 2 + 1))
    if len(display_text) > max_chars and text_w > (out_w - 16):
        display_text = display_text[: max_chars - 3] + "..."

    draw.text((10, max(4, (bar_h - text_h) // 2)), display_text, fill=(248, 250, 252), font=font)
    return canvas


def render_heatmap(
    work_img: Image.Image,
    cells_matrix: list[list[dict[str, Any]]],
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render 8-tier spatial detail density heatmap with side summary panel."""
    color_map = dict(TIERS)
    base = work_img.convert("L").point(lambda v: int(v * GRID_BASE_LEVEL)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_cell = load_font(max(10, min(14, base.width // 90)))

    for row in cells_matrix:
        for cell in row:
            x0, y0, x1, y1 = cell["box"]
            rgb = color_map[cell["tier"]]
            draw.rectangle([x0, y0, x1, y1], fill=(*rgb, GRID_ALPHA), outline=(255, 255, 255, 110), width=1)
            if (x1 - x0) >= 34 and (y1 - y0) >= 20:
                ink = (0, 0, 0, 255) if cell["tier"] in GRID_DARK_TEXT else (255, 255, 255, 235)
                draw.text((x0 + 4, y0 + 3), str(cell["count"]), fill=ink, font=font_cell)

    _draw_exclude_rects(overlay, metrics.get("exclude_rects_pct"))
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    panel_w = 290
    canvas = Image.new("RGB", (composed.width + panel_w, max(composed.height, 560)), (15, 23, 42))
    canvas.paste(composed, (panel_w, 0))

    pdraw = ImageDraw.Draw(canvas)
    f_title = load_font(15)
    f_body = load_font(12)
    f_small = load_font(11)

    y = 14
    pdraw.text((14, y), f"VISUAL INFERENCE v{__version__}", fill=(248, 250, 252), font=f_title)
    y += 24
    nr = metrics["native_resolution"]
    pdraw.text((14, y), f"Native: {nr['width']}x{nr['height']} ({nr['megapixels']} MP)", fill=(148, 163, 184), font=f_small)
    y += 16
    if "effective_viewport" in metrics:
        ev = metrics["effective_viewport"]
        pdraw.text((14, y), f"Viewport: {ev['width']}x{ev['height']} ({ev['megapixels']} MP)", fill=(148, 163, 184), font=f_small)
        y += 16
    if "interest_points" in metrics:
        rel = metrics.get("relative_inference_pct")
        ip_line = f"Points: {metrics['interest_points']:,}" + (f" ({rel:.2f}%)" if rel is not None else "")
        pdraw.text((14, y), ip_line, fill=(226, 232, 240), font=f_small)
        y += 16
    if "detail_gini" in metrics:
        pdraw.text(
            (14, y),
            f"Gini: {metrics['detail_gini']:.2f} | C/P: {metrics.get('center_periphery_ratio', 1.0):.2f}x",
            fill=(148, 163, 184),
            font=f_small,
        )
        y += 20

    pdraw.text((14, y), "DETAIL TIERS", fill=(203, 213, 225), font=f_body)
    y += 19
    bar_max_w = 115
    for name, rgb in TIERS:
        pct = metrics["tier_cell_distribution_pct"][name]
        bar_w = int(round((pct / 100.0) * bar_max_w))
        pdraw.rectangle([14, y + 2, 14 + max(2, bar_w), y + 14], fill=rgb)
        pdraw.text((14 + bar_max_w + 8, y), f"{name}: {pct:.1f}%", fill=(226, 232, 240), font=f_small)
        y += 21

    y += 8
    pdraw.text((14, y), "WEIGHTED DETAIL", fill=(203, 213, 225), font=f_body)
    y += 17
    for k, v in metrics["weighted_detail_macro_pct"].items():
        pdraw.text((14, y), f"- {k}: {v:.2f}%", fill=(248, 250, 252), font=f_small)
        y += 16

    y += 8
    pdraw.text((14, y), f"Sparse cells: {metrics['sparse_cells_pct']:.2f}%", fill=(250, 204, 21), font=f_small)
    y += 16
    if "oversharpening" in metrics:
        os_info = metrics["oversharpening"]
        os_en = os_info.get("risk_level_en", "Low")
        os_color = (248, 113, 113) if os_en == "High" else (251, 191, 36) if os_en == "Moderate" else (74, 222, 128)
        pdraw.text((14, y), f"Oversharp: {os_info['risk_level']} ({os_info['score']})", fill=os_color, font=f_small)
        y += 16
        pdraw.text(
            (14, y),
            f"Noise: {os_info['estimated_noise_sigma']:.4f} | Coh: {os_info['edge_coherence']:.2f}",
            fill=(148, 163, 184),
            font=f_small,
        )
        y += 16
    if "tonal_and_light" in metrics:
        td = metrics["tonal_and_light"]
        pdraw.text((14, y), f"Entropy: {td['entropy_bits']:.2f}b | Temp: {td['color_temperature']}", fill=(56, 189, 248), font=f_small)
        y += 16
        pdraw.text(
            (14, y),
            f"Contrast: {td['effective_contrast_p95_p05']:.2f} | Blk:{td['crushed_blacks_pct']:.1f}% Wht:{td['blown_highlights_pct']:.1f}%",
            fill=(148, 163, 184),
            font=f_small,
        )
    return atomic_save_png(canvas, out_path)


def render_keypoints(
    work_img: Image.Image,
    ip_pts: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render Harris interest point markers with small-image-safe header banner."""
    canvas = work_img.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    palette = (
        (34, 197, 94, 165),
        (56, 189, 248, 165),
        (244, 114, 182, 165),
        (250, 204, 21, 165),
    )
    for idx, (x, y, _) in enumerate(ip_pts[:4000]):
        r = 3 + (idx % 4)
        draw.ellipse([x - r, y - r, x + r, y + r], outline=palette[idx % 4], width=1)
    _draw_exclude_rects(overlay, metrics.get("exclude_rects_pct"))
    composed = Image.alpha_composite(canvas, overlay).convert("RGB")

    rel = metrics.get("relative_inference_pct")
    ip_mp = metrics.get("interest_points_per_mp")
    label = f"Interest Points: {metrics['interest_points']:,}"
    if ip_mp is not None:
        label += f" ({ip_mp:,.0f}/MP)"
    if rel is not None:
        label += f" | Rel: {rel:.2f}%"
    bannered = _attach_top_banner(composed, label)
    return atomic_save_png(bannered, out_path)


def render_zoom_crop(
    viewport_img: Image.Image,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Render 3x nearest-neighbor zoom crop from the NATIVE cropped viewport using hotspot_native_xy."""
    os_info = metrics.get("oversharpening")
    w, h = viewport_img.size
    if os_info is not None:
        cx, cy = os_info.get("hotspot_native_xy", os_info.get("hotspot_xy", (w // 2, h // 2)))
        risk_str = f"{os_info['risk_level']} ({os_info['score']})"
    else:
        cx, cy = w // 2, h // 2
        risk_str = "N/A"

    crop_w = min(160, w)
    crop_h = min(160, h)
    x0 = max(0, min(w - crop_w, int(cx) - crop_w // 2))
    y0 = max(0, min(h - crop_h, int(cy) - crop_h // 2))
    x1 = min(w, x0 + crop_w)
    y1 = min(h, y0 + crop_h)

    crop = viewport_img.crop((x0, y0, x1, y1))
    zoomed = crop.resize((crop.width * 3, crop.height * 3), Image.Resampling.NEAREST)
    label = f"Zoom 3x NATIVE (nearest) @({x0},{y0}) | Oversharp: {risk_str}"
    bannered = _attach_top_banner(zoomed, label)
    return atomic_save_png(bannered, out_path)


def render_banding(viewport: Image.Image, mask: np.ndarray, color: dict[str, Any], out_path: Path) -> Path:
    """Where the stair steps were counted, painted over a dimmed gray copy."""
    gray = np.asarray(viewport.convert("L"), dtype=np.float32) * 0.6
    out = np.repeat(gray[..., None], 3, axis=2).astype(np.uint8)
    out[mask] = (255, 0, 200)
    label = (f"Banding candidates (magenta): {color.get('banding_region_pct', 0):g}% of frame | "
             f"alert: {'yes' if color.get('banding_detected') else 'no'}")
    return atomic_save_png(_attach_top_banner(Image.fromarray(out), label), out_path)


def render_zoom_points(viewport_img: Image.Image, points: list[tuple[float, float]], out_path: Path) -> Path:
    """3x nearest-neighbor crops of the places the caller asked for, side by side (three per row)."""
    w, h = viewport_img.size
    crop_w, crop_h = min(160, w), min(160, h)
    tiles = []
    for x_pct, y_pct in points:
        x0 = max(0, min(w - crop_w, int(x_pct / 100.0 * w) - crop_w // 2))
        y0 = max(0, min(h - crop_h, int(y_pct / 100.0 * h) - crop_h // 2))
        crop = viewport_img.crop((x0, y0, x0 + crop_w, y0 + crop_h)).convert("RGB")
        tile = crop.resize((crop_w * 3, crop_h * 3), Image.Resampling.NEAREST)
        tiles.append(_attach_top_banner(tile, f"{x_pct:g}%, {y_pct:g}% @({x0},{y0}) 3x"))
    cols = min(3, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tiles[0].width + 4 * (cols - 1), rows * tiles[0].height + 4 * (rows - 1)), (15, 23, 42))
    for i, tile in enumerate(tiles):
        sheet.paste(tile, ((i % cols) * (tiles[0].width + 4), (i // cols) * (tiles[0].height + 4)))
    return atomic_save_png(sheet, out_path)


def _attach_legend(img: Image.Image, lut: np.ndarray, low: str, high: str, note: str) -> Image.Image:
    """Bottom bar with the colour scale, its end values and the method/source resolution."""
    w, h = img.size
    out_w = max(w, 480)
    canvas = Image.new("RGB", (out_w, h + 46), (15, 23, 42))
    canvas.paste(img, (0, 0))
    bar_w = min(256, out_w - 200)
    ramp = lut[np.linspace(0, 255, bar_w).astype(np.uint8)]
    canvas.paste(Image.fromarray(np.repeat(ramp[None, :, :], 12, axis=0)), (100, h + 6))
    draw = ImageDraw.Draw(canvas)
    font = load_font(11)
    draw.text((8, h + 5), low, fill=(248, 250, 252), font=font)
    draw.text((106 + bar_w, h + 5), high, fill=(248, 250, 252), font=font)
    draw.text((8, h + 27), note, fill=(203, 213, 225), font=font)
    return canvas


CRUSHED_BELOW, BLOWN_FROM = 8, 248
EDGE_STRENGTH_FULL = 0.25  # p95 neighbour luma step that paints a block fully


def clipping_colors(luma_u8: np.ndarray) -> np.ndarray:
    """Grayscale RGB with crushed blacks in blue and blown highlights in red."""
    rgb = np.repeat(luma_u8[:, :, None], 3, axis=2)
    rgb[luma_u8 < CRUSHED_BELOW] = (37, 99, 235)
    rgb[luma_u8 >= BLOWN_FROM] = (220, 38, 38)
    return rgb


def render_clipping(luma_u8: np.ndarray, metrics: dict[str, Any], out_path: Path) -> Path:
    """Grayscale frame with crushed blacks in blue and blown highlights in red."""
    img = Image.fromarray(clipping_colors(luma_u8))
    td = metrics["tonal_and_light"]
    label = (
        f"Clipping | blue: luma<8 ({td['crushed_blacks_pct']:.2f}%) | red: luma>=248 "
        f"({td['blown_highlights_pct']:.2f}%) | source {img.width}x{img.height}"
    )
    return atomic_save_png(_attach_top_banner(img, label), out_path)


def local_edge_strength(luma: np.ndarray) -> tuple[np.ndarray, int]:
    """95th percentile of the neighbour luma step per block, 0..1 of a fixed scale, and the block size."""
    h, w = luma.shape
    gy, gx = np.zeros_like(luma), np.zeros_like(luma)
    gx[:, :-1] = np.abs(np.diff(luma, axis=1))
    gy[:-1, :] = np.abs(np.diff(luma, axis=0))
    grad = np.maximum(gx, gy)
    block = 16
    hh, ww = max(1, h // block), max(1, w // block)
    bh, bw = max(1, h // hh), max(1, w // ww)
    tiles = grad[: hh * bh, : ww * bw].reshape(hh, bh, ww, bw).transpose(0, 2, 1, 3).reshape(hh, ww, -1)
    return np.clip(np.percentile(tiles, 95, axis=2) / EDGE_STRENGTH_FULL, 0.0, 1.0), block


def edge_strength_overlay(luma: np.ndarray) -> tuple[Image.Image, np.ndarray, int]:
    h, w = luma.shape
    score, block = local_edge_strength(luma)
    heat = Image.fromarray(_LIGHT_FLOW_LUT[(score * 255).astype(np.uint8)]).resize((w, h), Image.NEAREST)
    base = Image.fromarray((np.clip(luma, 0.0, 1.0) * 255).astype(np.uint8)).convert("RGB")
    return Image.blend(base, heat, 0.45), score, block


def render_sharpness(luma: np.ndarray, out_path: Path) -> Path:
    """Local edge strength (95th percentile gradient per 16 px block) over the grayscale frame."""
    h, w = luma.shape
    mixed, _score, block = edge_strength_overlay(luma)
    legend = _attach_legend(
        mixed, _LIGHT_FLOW_LUT, "weak 0.00", "strong 0.25+",
        f"p95 neighbour luma step per ~{block}px block | {w}x{h}. Flat areas are weak, not necessarily blurred.",
    )
    return atomic_save_png(_attach_top_banner(legend, "Local edge strength"), out_path)


def render_light_flow(
    luma_u8: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fast 256-entry uint8 LUT false-color luminous flux intensity map."""
    rgb = _LIGHT_FLOW_LUT[luma_u8]
    img = Image.fromarray(rgb)
    if metrics.get("exclude_rects_pct"):
        base = img.convert("RGBA")
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        _draw_exclude_rects(ov, metrics.get("exclude_rects_pct"))
        img = Image.alpha_composite(base, ov).convert("RGB")
    lz = metrics["tonal_and_light"]["light_flow_zones_pct"]
    key_t = metrics["tonal_and_light"].get("key_type", "mid_key")
    label = (
        f"Light Flow ({key_t}) | S:{lz['shadows']:.1f}% "
        f"M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%"
    )
    img = _attach_legend(img, _LIGHT_FLOW_LUT, "luma 0", "luma 255", f"Method: sRGB luma false colour | {img.width}x{img.height}")
    bannered = _attach_top_banner(img, label)
    return atomic_save_png(bannered, out_path)


def render_binary_entropy(
    luma_u8: np.ndarray,
    otsu_t: int,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Zero-int64-temp uint8 Otsu binary map matching strict luma_u8 > otsu_t split."""
    td = metrics["tonal_and_light"]
    if td.get("otsu_uniform"):
        bw = np.zeros(luma_u8.shape, dtype=np.uint8)
    else:
        bw = (luma_u8 > np.uint8(otsu_t)).view(np.uint8) * np.uint8(255)
    img = Image.fromarray(bw).convert("RGB")
    if metrics.get("exclude_rects_pct"):
        base = img.convert("RGBA")
        ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
        _draw_exclude_rects(ov, metrics.get("exclude_rects_pct"))
        img = Image.alpha_composite(base, ov).convert("RGB")
    label = (
        f"Binary + Entropy: {td['entropy_bits']:.2f}b | "
        f"Otsu>{otsu_t} (eta={td.get('otsu_bimodality_eta', 0.0):.2f}) | Bright: {td['binary_bright_pct']:.1f}%"
    )
    bannered = _attach_top_banner(img, label)
    return atomic_save_png(bannered, out_path)


def render_diff_map(
    per_px_diff: np.ndarray,
    diff_metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fast 256-entry uint8 LUT amplified A/B pixel difference map."""
    idx = np.clip(np.rint(per_px_diff * np.float32(255.0 / 45.0)), 0.0, 255.0).astype(np.uint8)
    rgb = _DIFF_LUT[idx]
    img = Image.fromarray(rgb)
    psnr_str = "inf" if diff_metrics.get("psnr_infinite") else f"{diff_metrics.get('psnr_db')} dB"
    ssim_val = diff_metrics.get("ssim_lite")
    ssim_str = f" | SSIM: {ssim_val}" if ssim_val is not None else ""
    label = (
        f"A/B Pixel Diff | PSNR: {psnr_str} | MAE: {diff_metrics.get('mae_0_255')}"
        f"{ssim_str} | >5%: {diff_metrics.get('changed_pixels_over_5pct')}%"
    )
    comparability = diff_metrics.get("comparability") or {}
    if comparability and not comparability.get("per_pixel_metrics_reliable"):
        label = f"NOT RELIABLE ({comparability['verdict']}) | " + label
    img = _attach_legend(img, _DIFF_LUT, "diff 0", "diff 45+", f"Mean RGB difference per pixel (0-255) | {img.width}x{img.height}")
    bannered = _attach_top_banner(img, label)
    return atomic_save_png(bannered, out_path)


def render_roi_overlay(
    work_img: Image.Image,
    roi_metrics: dict[str, Any],
    out_path: Path,
    *,
    exclude_rects_pct: list[list[float]] | None = None,
) -> Path:
    """Render ROI bounding box, saliency centroid, and thirds grid (when applicable)."""
    base = work_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = base.size

    if roi_metrics.get("mode") == "thirds":
        for i in (1, 2):
            gx = int(round(w * i / 3.0))
            gy = int(round(h * i / 3.0))
            draw.line([(gx, 0), (gx, h)], fill=(255, 255, 255, 110), width=1)
            draw.line([(0, gy), (w, gy)], fill=(255, 255, 255, 110), width=1)

    rx0, ry0, rx1, ry1 = roi_metrics["box_px"]
    draw.rectangle([rx0, ry0, rx1, ry1], fill=(56, 189, 248, 42), outline=(56, 189, 248, 240), width=3)

    cx_n, cy_n = roi_metrics["saliency_centroid_norm"]
    cx, cy = int(round(cx_n * (w - 1))), int(round(cy_n * (h - 1)))
    draw.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=(250, 204, 21, 220), outline=(15, 23, 42, 255), width=2)

    if roi_metrics.get("suspected_hud_or_overlay_contamination"):
        strip_h = max(4, int(round(h * 0.12)))
        draw.rectangle([0, 0, w - 1, strip_h], outline=(248, 113, 113, 210), width=2)
        draw.rectangle([0, h - strip_h, w - 1, h - 1], outline=(248, 113, 113, 210), width=2)

    _draw_exclude_rects(overlay, exclude_rects_pct)
    composed = Image.alpha_composite(base, overlay).convert("RGB")
    d = roi_metrics["roi_vs_bg_deltas"]
    hud_tag = " | HUD WARN" if roi_metrics.get("suspected_hud_or_overlay_contamination") else ""
    if roi_metrics.get("roi_status") == "inconclusive" or d.get("detail_density_ratio") is None:
        label = f"ROI ({roi_metrics['mode']}, {roi_metrics['area_pct']:.1f}%) | INCONCLUSIVE (<10% bg){hud_tag}"
    else:
        label = (
            f"ROI ({roi_metrics['mode']}, {roi_metrics['area_pct']:.1f}%) | "
            f"Detail ratio: {d['detail_density_ratio']:.2f}x | dContrast: {d['luma_contrast_delta']:+.3f}{hud_tag}"
        )
    bannered = _attach_top_banner(composed, label)
    return atomic_save_png(bannered, out_path)


def render_before_after(
    ref_img: Image.Image,
    cand_img: Image.Image,
    ref_metrics: dict[str, Any],
    cand_metrics: dict[str, Any],
    out_path: Path,
    *,
    lang: str = "pt",
    exclude_rects_pct: list[list[float]] | None = None,
) -> Path:
    """Render a single side-by-side Before/After comparison PNG with labels and compact A/B delta bar."""
    is_en = lang == "en"
    left_tag = "BEFORE" if is_en else "ANTES"
    right_tag = "AFTER" if is_en else "DEPOIS"

    left_img = ref_img.convert("RGB")
    right_img = cand_img.convert("RGB")

    # Height-match cleanly preserving aspect ratio
    target_h = left_img.height
    if right_img.height != target_h:
        scale = target_h / max(1.0, float(right_img.height))
        new_w = max(1, int(round(right_img.width * scale)))
        right_img = resize_image_safe(right_img, (new_w, target_h))

    if exclude_rects_pct:
        for side_idx, panel in enumerate((left_img, right_img)):
            base = panel.convert("RGBA")
            ov = Image.new("RGBA", base.size, (0, 0, 0, 0))
            _draw_exclude_rects(ov, exclude_rects_pct)
            comp = Image.alpha_composite(base, ov).convert("RGB")
            if side_idx == 0:
                left_img = comp
            else:
                right_img = comp

    divider_w = 4
    header_h = 30
    footer_h = 30
    total_w = left_img.width + divider_w + right_img.width
    total_h = header_h + target_h + footer_h

    canvas = Image.new("RGB", (total_w, total_h), (15, 23, 42))
    canvas.paste(left_img, (0, header_h))
    canvas.paste(right_img, (left_img.width + divider_w, header_h))

    draw = ImageDraw.Draw(canvas)
    # Thin vertical divider between panels
    draw.rectangle(
        [left_img.width, 0, left_img.width + divider_w - 1, total_h - footer_h - 1],
        fill=(56, 189, 248),
    )
    # Subtle separator lines for header/footer
    draw.line([(0, header_h - 1), (total_w - 1, header_h - 1)], fill=(51, 65, 85), width=1)
    draw.line([(0, total_h - footer_h), (total_w - 1, total_h - footer_h)], fill=(51, 65, 85), width=1)

    font_size = 13 if total_w >= 480 else 11 if total_w >= 260 else 9
    font = load_font(font_size)

    def _fit_text(text: str, max_px: int) -> str:
        max_chars = max(8, (max_px - 12) // max(5, font_size // 2 + 1))
        if len(text) <= max_chars:
            return text
        return text[: max(5, max_chars - 3)] + "..."

    ref_nr = ref_metrics.get("native_resolution", {})
    cand_nr = cand_metrics.get("native_resolution", {})
    ref_res = f"{ref_nr.get('width', left_img.width)}x{ref_nr.get('height', left_img.height)}"
    cand_res = f"{cand_nr.get('width', right_img.width)}x{cand_nr.get('height', right_img.height)}"
    ref_name = str(ref_metrics.get("name", "ref"))
    cand_name = str(cand_metrics.get("name", "cand"))

    left_header = _fit_text(f"{left_tag}: {ref_name} ({ref_res})", left_img.width)
    right_header = _fit_text(f"{right_tag}: {cand_name} ({cand_res})", right_img.width)
    draw.text((8, max(5, (header_h - font_size) // 2)), left_header, fill=(125, 211, 252), font=font)
    draw.text(
        (left_img.width + divider_w + 8, max(5, (header_h - font_size) // 2)),
        right_header,
        fill=(134, 239, 172),
        font=font,
    )

    # Compact A/B delta bar in footer
    dm = cand_metrics.get("pixel_diff_vs_ref")
    if isinstance(dm, dict):
        comparability = dm.get("comparability") or {}
        verdict = comparability.get("verdict")
        if not dm.get("pixel_diff_valid", True):
            footer_txt = (
                "A/B Diff: INVALID (aspect-ratio mismatch >2%)"
                if is_en
                else "Diff A/B: INVÁLIDO (desvio de proporção >2%)"
            )
        elif verdict in ("not_matched", "insufficient_data"):
            footer_txt = (
                f"NOT COMPARABLE ({verdict}): A/B metrics omitted"
                if is_en
                else f"IMAGENS NÃO COMPARÁVEIS ({verdict}): métricas A/B omitidas"
            )
        else:
            psnr_s = "inf" if dm.get("psnr_infinite") else f"{dm.get('psnr_db')} dB"
            if dm.get("ssim_lite") is None and dm.get("ssim_refused_reason"):
                ssim_s = "REFUSED" if is_en else "RECUSADO"
            else:
                ssim_s = str(dm.get("ssim_lite"))
            chg_lbl = "Changed(>5%)" if is_en else "Alterados(>5%)"
            parts = [
                f"PSNR: {psnr_s}",
                f"SSIM: {ssim_s}",
                f"MAE Y:{dm.get('mae_luma_0_255')} C:{dm.get('mae_chroma_0_255')}",
                f"{chg_lbl}: {dm.get('changed_pixels_over_5pct')}%",
            ]
            al = dm.get("alignment")
            if isinstance(al, dict) and al.get("enabled"):
                if al.get("succeeded"):
                    sx, sy = al.get("shift_xy", [0, 0])
                    parts.append(f"Align: ({sx},{sy})px")
                else:
                    parts.append("Align: FAIL" if is_en else "Alinh.: FALHA")
            if comparability and not comparability.get("per_pixel_metrics_reliable"):
                parts.insert(0, f"NOT RELIABLE ({verdict})" if is_en else f"NÃO CONFIÁVEL ({verdict})")
            footer_txt = " | ".join(parts)
    else:
        footer_txt = (
            f"{left_tag} vs {right_tag} (fidelity analyzer skipped)"
            if is_en
            else f"{left_tag} vs {right_tag} (analisador fidelity desativado)"
        )

    footer_txt = _fit_text(footer_txt, total_w)
    draw.text((8, total_h - footer_h + max(5, (footer_h - font_size) // 2)), footer_txt, fill=(248, 250, 252), font=font)
    return atomic_save_png(canvas, out_path)
