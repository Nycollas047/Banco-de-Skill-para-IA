"""Lazy-imported visual map renderers with 256-entry LUTs, native 3x zoom, and atomic PNG saves."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from via.analyzers.spatial import TIERS
from via.core import atomic_save_png


@lru_cache(maxsize=32)
def load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """Cached font loader avoiding repeated filesystem lookups."""
    clamped = max(8, int(size))
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf",
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, clamped)
            except OSError:
                pass
    return ImageFont.load_default()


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
    base = work_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_cell = load_font(max(10, min(14, base.width // 90)))

    for row in cells_matrix:
        for cell in row:
            x0, y0, x1, y1 = cell["box"]
            rgb = color_map[cell["tier"]]
            draw.rectangle([x0, y0, x1, y1], fill=(*rgb, 92), outline=(255, 255, 255, 110), width=1)
            if (x1 - x0) >= 34 and (y1 - y0) >= 20:
                draw.text((x0 + 4, y0 + 3), str(cell["count"]), fill=(255, 255, 255, 235), font=font_cell)

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    panel_w = 290
    canvas = Image.new("RGB", (composed.width + panel_w, max(composed.height, 560)), (15, 23, 42))
    canvas.paste(composed, (panel_w, 0))

    pdraw = ImageDraw.Draw(canvas)
    f_title = load_font(15)
    f_body = load_font(12)
    f_small = load_font(11)

    y = 14
    pdraw.text((14, y), "VISUAL INFERENCE v2.0", fill=(248, 250, 252), font=f_title)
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


def render_light_flow(
    luma_u8: np.ndarray,
    metrics: dict[str, Any],
    out_path: Path,
) -> Path:
    """Fast 256-entry uint8 LUT false-color luminous flux intensity map."""
    rgb = _LIGHT_FLOW_LUT[luma_u8]
    img = Image.fromarray(rgb)
    lz = metrics["tonal_and_light"]["light_flow_zones_pct"]
    key_t = metrics["tonal_and_light"].get("key_type", "mid_key")
    label = (
        f"Light Flow ({key_t}) | S:{lz['shadows']:.1f}% "
        f"M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%"
    )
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
    bannered = _attach_top_banner(img, label)
    return atomic_save_png(bannered, out_path)


def render_roi_overlay(
    work_img: Image.Image,
    roi_metrics: dict[str, Any],
    out_path: Path,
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

    composed = Image.alpha_composite(base, overlay).convert("RGB")
    d = roi_metrics["roi_vs_bg_deltas"]
    hud_tag = " | HUD WARN" if roi_metrics.get("suspected_hud_or_overlay_contamination") else ""
    label = (
        f"ROI ({roi_metrics['mode']}, {roi_metrics['area_pct']:.1f}%) | "
        f"Detail ratio: {d['detail_density_ratio']:.2f}x | dContrast: {d['luma_contrast_delta']:+.3f}{hud_tag}"
    )
    bannered = _attach_top_banner(composed, label)
    return atomic_save_png(bannered, out_path)
