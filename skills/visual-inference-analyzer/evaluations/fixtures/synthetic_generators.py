"""Deterministic synthetic image generators for unit, integration, regression, performance, and stress tests.

All images are generated procedurally in memory (NumPy + Pillow) with fixed seeds so the
test suite is 100% reproducible without checking any external binary image assets into the repo.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


# ---------------------------------------------------------------------------
# Basic mathematical & signal-processing test patterns
# ---------------------------------------------------------------------------


def make_uniform_rgb(width: int, height: int, rgb: Tuple[int, int, int] = (128, 128, 128)) -> np.ndarray:
    """Create a constant RGB uint8 array of shape (H, W, 3)."""
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[:, :, 0] = rgb[0]
    arr[:, :, 1] = rgb[1]
    arr[:, :, 2] = rgb[2]
    return arr


def make_uniform_image(width: int, height: int, rgb: Tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    return Image.fromarray(make_uniform_rgb(width, height, rgb), mode="RGB")


def make_bimodal_rgb(
    width: int,
    height: int,
    low: int = 50,
    high: int = 200,
    bright_fraction: float = 0.5,
) -> np.ndarray:
    """Create a clean 2-level bimodal grayscale RGB image with an exact bright fraction."""
    arr = np.full((height, width, 3), low, dtype=np.uint8)
    split_x = int(round(width * (1.0 - bright_fraction)))
    arr[:, split_x:, :] = high
    return arr


def make_bimodal_image(
    width: int,
    height: int,
    low: int = 50,
    high: int = 200,
    bright_fraction: float = 0.5,
) -> Image.Image:
    return Image.fromarray(make_bimodal_rgb(width, height, low, high, bright_fraction), mode="RGB")


def make_uniform_256_levels_rgb(width: int = 256, height: int = 256) -> np.ndarray:
    """Create an RGB grayscale image where every uint8 level 0..255 appears equally (entropy == 8.0 bits)."""
    if width % 256 != 0 and height % 256 != 0:
        raise ValueError("Width or height must be a multiple of 256 for exact 8.0-bit entropy.")
    row = np.tile(np.arange(256, dtype=np.uint8), max(1, width // 256))[:width]
    gray = np.tile(row[None, :], (height, 1))
    return np.stack([gray, gray, gray], axis=2)


def make_linear_ramp_luma(
    width: int,
    height: int,
    low: float = 0.0,
    high: float = 1.0,
    axis: int = 1,
) -> np.ndarray:
    """Create a float32 linear ramp in [low, high]."""
    if axis == 1:
        line = np.linspace(low, high, width, dtype=np.float32)
        return np.tile(line[None, :], (height, 1))
    line = np.linspace(low, high, height, dtype=np.float32)
    return np.tile(line[:, None], (1, width))


def make_linear_ramp_image(
    width: int,
    height: int,
    low: int = 0,
    high: int = 255,
    axis: int = 1,
) -> Image.Image:
    ramp = make_linear_ramp_luma(width, height, float(low), float(high), axis=axis)
    u8 = np.clip(np.round(ramp), 0, 255).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=2)
    return Image.fromarray(rgb, mode="RGB")


def make_step_edge_rgb(
    width: int,
    height: int,
    low: int = 35,
    high: int = 220,
    vertical: bool = True,
) -> np.ndarray:
    """Create a single clean step edge with zero halo/overshoot."""
    arr = np.full((height, width, 3), low, dtype=np.uint8)
    if vertical:
        arr[:, width // 2 :, :] = high
    else:
        arr[height // 2 :, :, :] = high
    return arr


def make_step_edge_image(
    width: int,
    height: int,
    low: int = 35,
    high: int = 220,
    vertical: bool = True,
) -> Image.Image:
    return Image.fromarray(make_step_edge_rgb(width, height, low, high, vertical=vertical), mode="RGB")


def make_checkerboard_rgb(
    width: int,
    height: int,
    cell: int = 16,
    low: int = 30,
    high: int = 225,
) -> np.ndarray:
    """Create a crisp high-contrast checkerboard with clean step edges and strong corners."""
    yy, xx = np.indices((height, width))
    board = ((yy // cell) + (xx // cell)) % 2
    gray = np.where(board == 0, low, high).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=2)


def make_checkerboard_image(
    width: int,
    height: int,
    cell: int = 16,
    low: int = 30,
    high: int = 225,
) -> Image.Image:
    return Image.fromarray(make_checkerboard_rgb(width, height, cell, low, high), mode="RGB")


def make_impulse_luma(width: int = 64, height: int = 64, bg: float = 0.5, val: float = 1.0) -> np.ndarray:
    arr = np.full((height, width), bg, dtype=np.float32)
    arr[height // 2, width // 2] = val
    return arr


def make_straight_line_rgb(
    width: int = 128,
    height: int = 128,
    bg: int = 60,
    fg: int = 220,
    thickness: int = 3,
) -> np.ndarray:
    """Straight full-span vertical line with zero corners inside the frame."""
    arr = np.full((height, width, 3), bg, dtype=np.uint8)
    x0 = width // 2 - thickness // 2
    arr[:, x0 : x0 + thickness, :] = fg
    return arr


def make_gaussian_noise_rgb(
    width: int,
    height: int,
    mean: float = 128.0,
    sigma: float = 32.0,
    seed: int = 42,
    monochrome: bool = False,
) -> np.ndarray:
    """Generate deterministic pure isotropic Gaussian noise."""
    rng = np.random.default_rng(seed)
    if monochrome:
        noise = rng.normal(mean, sigma, size=(height, width))
        u8 = np.clip(np.round(noise), 0, 255).astype(np.uint8)
        return np.stack([u8, u8, u8], axis=2)
    noise = rng.normal(mean, sigma, size=(height, width, 3))
    return np.clip(np.round(noise), 0, 255).astype(np.uint8)


def make_gaussian_noise_image(
    width: int,
    height: int,
    mean: float = 128.0,
    sigma: float = 32.0,
    seed: int = 42,
    monochrome: bool = False,
) -> Image.Image:
    return Image.fromarray(
        make_gaussian_noise_rgb(width, height, mean=mean, sigma=sigma, seed=seed, monochrome=monochrome),
        mode="RGB",
    )


def make_coherent_stripes_rgb(
    width: int,
    height: int,
    period: int = 12,
    low: int = 55,
    high: int = 205,
    angle_deg: float = 25.0,
) -> np.ndarray:
    """Generate clean directional stripes with high structure-tensor coherence and near-zero noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rad = math.radians(angle_deg)
    proj = xx * math.cos(rad) + yy * math.sin(rad)
    wave = 0.5 + 0.5 * np.sin((2.0 * math.pi / float(period)) * proj)
    gray = np.clip(np.round(low + (high - low) * wave), 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=2)


def make_coherent_stripes_image(
    width: int,
    height: int,
    period: int = 12,
    low: int = 55,
    high: int = 205,
    angle_deg: float = 25.0,
) -> Image.Image:
    return Image.fromarray(
        make_coherent_stripes_rgb(width, height, period=period, low=low, high=high, angle_deg=angle_deg),
        mode="RGB",
    )


def make_clustered_vs_uniform_detail(width: int = 320, height: int = 180) -> Tuple[Image.Image, Image.Image]:
    """Return (clustered_img, uniform_img) for testing spatial Gini & center/periphery metrics."""
    clustered = make_uniform_rgb(width, height, (128, 128, 128))
    patch = make_checkerboard_rgb(width // 4, height // 4, cell=4, low=20, high=235)
    clustered[16 : 16 + patch.shape[0], 16 : 16 + patch.shape[1]] = patch

    uniform = make_checkerboard_rgb(width, height, cell=8, low=20, high=235)
    return Image.fromarray(clustered, mode="RGB"), Image.fromarray(uniform, mode="RGB")


def make_clipping_scene(
    width: int = 320,
    height: int = 180,
    crushed_black_frac: float = 0.25,
    blown_white_frac: float = 0.15,
) -> Image.Image:
    """Create a scene with controlled exact fractions of crushed blacks and blown highlights."""
    arr = make_uniform_rgb(width, height, (128, 128, 128))
    b_cols = int(round(width * crushed_black_frac))
    w_cols = int(round(width * blown_white_frac))
    if b_cols > 0:
        arr[:, :b_cols, :] = 0
    if w_cols > 0:
        arr[:, width - w_cols :, :] = 255
    return Image.fromarray(arr, mode="RGB")


def make_per_channel_clip_image(width: int = 256, height: int = 128) -> Image.Image:
    """Create an image where Red is clipped at 255 everywhere, while luma stays mid-range (~0.45)."""
    return make_uniform_image(width, height, (255, 110, 110))


# ---------------------------------------------------------------------------
# Rich realistic scene & controlled perturbations (for A/B, perf, stress)
# ---------------------------------------------------------------------------


def make_rich_scene(width: int = 640, height: int = 360, seed: int = 42) -> Image.Image:
    """Deterministic multi-frequency architectural + landscape synthetic scene.

    Contains:
    - Smooth sky gradient (warm horizon -> cool zenith)
    - Layered hills with natural shading
    - Architectural buildings with crisp window grids (strong Harris corners & edges)
    - Subtle organic ground texture & shadows
    - Balanced tonal entropy (> 6.5 bits) and natural contrast without clipping or halos
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)

    # Sky gradient (cool blue top -> warm golden horizon)
    r = 45.0 + 175.0 * np.power(np.clip(yn * 1.4, 0.0, 1.0), 1.2)
    g = 85.0 + 115.0 * np.power(np.clip(yn * 1.3, 0.0, 1.0), 1.1)
    b = 175.0 - 75.0 * np.clip(yn * 1.3, 0.0, 1.0)

    # Soft sun glow in upper-right
    dx = (xn - 0.78) * (width / max(1.0, float(height)))
    dy = yn - 0.24
    sun = np.exp(-(dx * dx + dy * dy) / 0.035)
    r = np.clip(r + 80.0 * sun, 15, 242)
    g = np.clip(g + 65.0 * sun, 15, 240)
    b = np.clip(b + 35.0 * sun, 15, 238)

    # Distant rolling mountain ridge
    ridge_y = 0.48 + 0.06 * np.sin(xn * 9.0 + 0.6) + 0.03 * np.cos(xn * 21.0)
    mountain = yn >= ridge_y
    m_shade = 0.65 + 0.35 * np.clip((yn - ridge_y) * 5.0, 0.0, 1.0)
    r = np.where(mountain, 55.0 * m_shade + 20.0 * (1.0 - xn), r)
    g = np.where(mountain, 78.0 * m_shade + 18.0 * xn, g)
    b = np.where(mountain, 92.0 * m_shade + 25.0, b)

    # Foreground terrain with subtle smooth organic variation
    ground_y = 0.66 + 0.025 * np.sin(xn * 6.0)
    ground = yn >= ground_y
    g_tex = (
        8.0 * np.sin(xn * 90.0 + yn * 40.0)
        + 6.0 * np.cos(xn * 150.0 - yn * 75.0)
        + 4.0 * np.sin(yn * 180.0)
    )
    g_grad = np.clip((yn - ground_y) / 0.34, 0.0, 1.0)
    r = np.where(ground, 72.0 + 50.0 * g_grad + g_tex, r)
    g = np.where(ground, 96.0 + 42.0 * g_grad + g_tex, g)
    b = np.where(ground, 58.0 + 25.0 * g_grad + 0.5 * g_tex, b)

    # Very gentle natural micro-texture (sigma ~ 2.0, NOT noise-dominated)
    micro = rng.normal(0.0, 2.0, size=(height, width)).astype(np.float32)
    arr = np.stack(
        [
            np.clip(r + micro, 12, 244),
            np.clip(g + micro, 12, 244),
            np.clip(b + micro, 12, 244),
        ],
        axis=2,
    ).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Architectural buildings with window grids (produces rich authentic corners & detail)
    buildings = [
        (0.08, 0.34, 0.24, 0.72, (98, 92, 86), (195, 208, 218)),
        (0.26, 0.26, 0.44, 0.74, (118, 104, 92), (222, 198, 152)),
        (0.46, 0.38, 0.62, 0.71, (82, 88, 102), (178, 195, 212)),
        (0.66, 0.32, 0.84, 0.73, (126, 98, 82), (225, 210, 178)),
    ]
    for bx0, by0, bx1, by1, wall_col, win_col in buildings:
        x0, y0 = int(bx0 * width), int(by0 * height)
        x1, y1 = int(bx1 * width), int(by1 * height)
        draw.rectangle([x0, y0, x1, y1], fill=wall_col, outline=(48, 46, 44), width=max(1, width // 640))
        # Roof cornice
        draw.rectangle([x0 - 2, y0 - max(2, height // 90), x1 + 2, y0 + max(2, height // 90)], fill=(64, 62, 60))
        # Window grid
        cols = 5
        rows = 6
        pad_x = max(2, (x1 - x0) // 14)
        pad_y = max(2, (y1 - y0) // 16)
        step_x = max(4, (x1 - x0 - 2 * pad_x) // cols)
        step_y = max(4, (y1 - y0 - 2 * pad_y) // rows)
        ww = max(2, int(step_x * 0.58))
        wh = max(2, int(step_y * 0.58))
        for ry in range(rows):
            for cx in range(cols):
                wx = x0 + pad_x + cx * step_x
                wy = y0 + pad_y + ry * step_y
                if wx + ww < x1 - 2 and wy + wh < y1 - 2:
                    lit = ((ry * 7 + cx * 3) % 5) != 0
                    c = win_col if lit else (42, 48, 58)
                    draw.rectangle([wx, wy, wx + ww, wy + wh], fill=c, outline=(36, 38, 42), width=1)

    return img


def apply_unsharp_halo(img: Image.Image, radius: float = 2.5, percent: int = 380, threshold: int = 0) -> Image.Image:
    """Inject real oversharpening halos via aggressive UnsharpMask."""
    return img.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))


def apply_camera_shift(img: Image.Image, dx: int = 2, dy: int = 0) -> Image.Image:
    """Shift an image by (dx, dy) pixels with edge replication."""
    arr = np.asarray(img, dtype=np.uint8)
    h, w = arr.shape[:2]
    pad_x = abs(dx)
    pad_y = abs(dy)
    padded = np.pad(arr, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="edge")
    y0 = pad_y - dy
    x0 = pad_x - dx
    shifted = padded[y0 : y0 + h, x0 : x0 + w]
    return Image.fromarray(shifted, mode="RGB")


def apply_lighting_change(img: Image.Image, gain: float = 1.25, bias: float = 18.0) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    out = np.clip(arr * gain + bias, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def add_letterbox_bars(
    img: Image.Image,
    top: int = 60,
    bottom: int = 60,
    left: int = 0,
    right: int = 0,
    color: Tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    w, h = img.size
    canvas = Image.new("RGB", (w + left + right, h + top + bottom), color)
    canvas.paste(img, (left, top))
    return canvas


def make_hud_contaminated_scene(width: int = 640, height: int = 360, seed: int = 7) -> Image.Image:
    """Calm interior scene with high-contrast HUD bars/text-like glyphs in top & bottom 10% strips."""
    # Soft calm interior gradient
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)
    r = np.clip(95.0 + 35.0 * yn + 15.0 * np.sin(xn * 4.0), 0, 255)
    g = np.clip(105.0 + 30.0 * yn, 0, 255)
    b = np.clip(115.0 + 25.0 * (1.0 - yn), 0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Dense high-contrast HUD stripes/ticks/icons in top & bottom 10% borders
    strip_h = max(14, int(height * 0.09))
    draw.rectangle([0, 0, width, strip_h], fill=(8, 10, 14))
    draw.rectangle([0, height - strip_h, width, height], fill=(8, 10, 14))
    for x in range(8, width - 8, 6):
        c = (255, 255, 255) if (x // 6) % 2 == 0 else (255, 40, 40)
        draw.rectangle([x, 4, x + 3, strip_h - 4], fill=c)
        draw.rectangle([x, height - strip_h + 4, x + 3, height - 4], fill=(255, 255, 0))
    return img


# ---------------------------------------------------------------------------
# Special image format & corruption generators (written to tmp_path on demand)
# ---------------------------------------------------------------------------


def save_rgba_hidden_rgb_png(path: Path, width: int = 256, height: int = 128) -> Path:
    """Save an RGBA PNG whose left half is opaque gray (128,128,128,255) and right half is
    fully transparent (alpha=0) containing loud hidden red/white checkerboard RGB values.

    If a loader ignores alpha and calls .convert('RGB'), hidden checkerboard edges leak directly!
    """
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    # Left half: opaque mid-gray
    rgba[:, : width // 2, :3] = 128
    rgba[:, : width // 2, 3] = 255

    # Right half: alpha = 0, hidden high-contrast checkerboard in RGB
    yy, xx = np.indices((height, width - width // 2))
    cb = ((yy // 4) + (xx // 4)) % 2
    rgba[:, width // 2 :, 0] = np.where(cb == 0, 255, 0)
    rgba[:, width // 2 :, 1] = np.where(cb == 0, 0, 255)
    rgba[:, width // 2 :, 2] = 0
    rgba[:, width // 2 :, 3] = 0

    Image.fromarray(rgba, mode="RGBA").save(path, format="PNG")
    return path


def save_palette_transparency_png(path: Path, width: int = 256, height: int = 128) -> Path:
    """Save a palette ('P') PNG with transparency index 0 having hidden RGB=(255,0,255)
    and opaque index 1 having RGB=(128,128,128)."""
    idx = np.ones((height, width), dtype=np.uint8)
    # Right half uses transparent index 0 in a checkerboard pattern with index 2 (also hidden? No, index 0 is transparent)
    idx[:, width // 2 :] = 0
    img = Image.fromarray(idx, mode="P")
    palette = [0] * 768
    # Index 0 (transparent): hidden bright magenta
    palette[0:3] = [255, 0, 255]
    # Index 1 (opaque): neutral gray
    palette[3:6] = [128, 128, 128]
    img.putpalette(palette)
    img.save(path, format="PNG", transparency=0)
    return path


def save_16bit_gradient_png(path: Path, width: int = 256, height: int = 128) -> Path:
    """Save a 16-bit ('I;16') smooth grayscale ramp spanning 0..65535."""
    row = np.linspace(0, 65535, width, dtype=np.uint16)
    arr16 = np.tile(row[None, :], (height, 1))
    img = Image.fromarray(arr16)
    img.save(path, format="PNG")
    return path


def save_float32_gradient_tiff(path: Path, width: int = 256, height: int = 128) -> Path:
    """Save a 32-bit float ('F') grayscale gradient in [0.0, 1.0] as TIFF."""
    ramp = make_linear_ramp_luma(width, height, 0.0, 1.0, axis=1)
    img = Image.fromarray(ramp, mode="F")
    img.save(path, format="TIFF")
    return path


def save_exif_orientation6_jpeg(path: Path, stored_w: int = 240, stored_h: int = 120) -> Path:
    """Save a landscape JPEG (240x120) with EXIF Orientation=6 (Rotate 90 CW -> 120x240 portrait).

    In stored (unrotated) layout, the left strip x < 40 is bright white (240) and rest is dark (40).
    After 90-degree CW rotation (Orientation=6), that bright strip moves to the TOP (y < 40)!
    """
    arr = np.full((stored_h, stored_w, 3), 40, dtype=np.uint8)
    arr[:, :40, :] = 240
    img = Image.fromarray(arr, mode="RGB")
    exif = img.getexif()
    exif[274] = 6  # Orientation tag = Rotate 90 CW
    img.save(path, format="JPEG", quality=95, exif=exif)
    return path


def save_corrupt_png(path: Path) -> Path:
    path.write_bytes(b"\x89PNG\r\n\x1a\nCORRUPT_GARBAGE_BYTES_NOT_A_VALID_IMAGE")
    return path


def save_truncated_jpeg(path: Path, width: int = 160, height: int = 120) -> Path:
    tmp_img = make_rich_scene(width, height, seed=11)
    tmp_img.save(path, format="JPEG", quality=85)
    raw = path.read_bytes()
    # Keep header & first portion, truncate the rest mid-scan
    path.write_bytes(raw[: max(128, len(raw) // 3)])
    return path


# ---------------------------------------------------------------------------
# 7 Artistic Styles (Clean intentional style + defect-injected variants)
# ---------------------------------------------------------------------------


def make_style_pixel_art(width: int = 640, height: int = 360, scale: int = 4) -> Image.Image:
    """Clean integer-scaled pixel art with limited palette and crisp pixel blocks (zero halos)."""
    lw, lh = width // scale, height // scale
    small = Image.new("RGB", (lw, lh), (34, 48, 84))
    draw = ImageDraw.Draw(small)
    # Sky bands (retro limited palette)
    draw.rectangle([0, 0, lw, lh // 3], fill=(28, 42, 78))
    draw.rectangle([0, lh // 3, lw, int(lh * 0.65)], fill=(52, 78, 122))
    # Ground tiles
    draw.rectangle([0, int(lh * 0.65), lw, lh], fill=(58, 118, 66))
    for tx in range(0, lw, 8):
        draw.rectangle([tx, int(lh * 0.65), tx + 3, int(lh * 0.65) + 3], fill=(82, 148, 78))
    # Crisp pixel castle/sprite with 1-pixel dark outline
    cx, cy = lw // 2 - 18, int(lh * 0.65) - 26
    draw.rectangle([cx - 1, cy - 1, cx + 37, cy + 26], fill=(22, 22, 30))
    draw.rectangle([cx, cy, cx + 36, cy + 25], fill=(176, 168, 156))
    for bx in range(cx, cx + 36, 8):
        draw.rectangle([bx, cy - 5, bx + 4, cy], fill=(176, 168, 156))
    # Windows & door
    draw.rectangle([cx + 14, cy + 12, cx + 22, cy + 25], fill=(92, 58, 38))
    draw.rectangle([cx + 5, cy + 6, cx + 10, cy + 11], fill=(238, 206, 98))
    draw.rectangle([cx + 26, cy + 6, cx + 31, cy + 11], fill=(238, 206, 98))
    # Pixel sun
    draw.rectangle([lw - 26, 10, lw - 14, 22], fill=(244, 212, 92))
    return small.resize((width, height), Image.Resampling.NEAREST)


def make_style_cel_shading(width: int = 640, height: int = 360) -> Image.Image:
    """Cel-shaded / NPR scene: flat quantized color regions + crisp dark ink outlines."""
    img = Image.new("RGB", (width, height), (112, 178, 228))
    draw = ImageDraw.Draw(img)
    # 2-step cel sky & ground
    draw.rectangle([0, int(height * 0.58), width, height], fill=(104, 168, 92))
    draw.rectangle([0, int(height * 0.78), width, height], fill=(78, 136, 74))

    # Cel-shaded character/mech silhouette with flat lit & shadow bands + thick dark ink outlines
    ink = (24, 24, 32)
    # Torso
    cx, cy = width // 2, int(height * 0.56)
    draw.ellipse([cx - 90, cy - 90, cx + 90, cy + 90], fill=(216, 88, 72), outline=ink, width=4)
    # Hard cel shadow band inside sphere
    draw.pieslice([cx - 86, cy - 86, cx + 86, cy + 86], start=35, end=215, fill=(158, 54, 48))
    # Re-stroke clean ink outline
    draw.ellipse([cx - 90, cy - 90, cx + 90, cy + 90], outline=ink, width=4)
    # Cel highlight patch
    draw.ellipse([cx - 52, cy - 64, cx - 16, cy - 32], fill=(242, 168, 148))

    # Secondary cel-shaded props with ink outlines
    draw.polygon(
        [(90, int(height * 0.75)), (170, int(height * 0.35)), (250, int(height * 0.75))],
        fill=(226, 188, 86),
        outline=ink,
    )
    draw.line([(90, int(height * 0.75)), (170, int(height * 0.35)), (250, int(height * 0.75))], fill=ink, width=4)
    draw.rectangle([width - 200, int(height * 0.42), width - 70, int(height * 0.76)], fill=(92, 128, 198), outline=ink, width=4)
    draw.rectangle([width - 135, int(height * 0.42) + 4, width - 74, int(height * 0.76) - 4], fill=(64, 92, 152))
    return img


def make_style_low_poly(width: int = 640, height: int = 360, seed: int = 19) -> Image.Image:
    """Low-poly faceted 3D scene: flat-shaded geometric triangles across terrain and sky."""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (width, height), (72, 124, 186))
    draw = ImageDraw.Draw(img)

    cols, rows = 10, 6
    pts = []
    for r in range(rows + 1):
        row_pts = []
        for c in range(cols + 1):
            x = int(round(c * width / cols))
            y = int(round(r * height / rows))
            if 0 < c < cols:
                x += int(rng.integers(-width // (cols * 4), width // (cols * 4) + 1))
            if 0 < r < rows:
                y += int(rng.integers(-height // (rows * 4), height // (rows * 4) + 1))
            row_pts.append((x, y))
        pts.append(row_pts)

    for r in range(rows):
        for c in range(cols):
            p00 = pts[r][c]
            p10 = pts[r][c + 1]
            p01 = pts[r + 1][c]
            p11 = pts[r + 1][c + 1]
            is_ground = r >= rows // 2
            for tri_idx, tri in enumerate([(p00, p10, p11), (p00, p11, p01)]):
                shade = 0.78 + 0.36 * ((c + r + tri_idx) % 4) / 3.0
                if is_ground:
                    col = (
                        int(np.clip(78 * shade, 30, 220)),
                        int(np.clip(134 * shade, 40, 225)),
                        int(np.clip(82 * shade, 30, 210)),
                    )
                else:
                    col = (
                        int(np.clip(74 * shade, 30, 220)),
                        int(np.clip(128 * shade, 50, 228)),
                        int(np.clip(186 * shade, 70, 238)),
                    )
                draw.polygon(tri, fill=col)
    return img


def make_style_realistic_3d(width: int = 640, height: int = 360, seed: int = 42) -> Image.Image:
    """Realistic 3D scene with PBR-like gradients, architecture, shadows, and natural texture."""
    return make_rich_scene(width=width, height=height, seed=seed)


def make_style_painterly(width: int = 640, height: int = 360, seed: int = 31) -> Image.Image:
    """Painterly art scene: overlapping soft brush strokes with warm/cool harmony."""
    rng = np.random.default_rng(seed)
    base = make_linear_ramp_image(width, height, low=70, high=185, axis=0)
    draw = ImageDraw.Draw(base)
    palette = [
        (198, 128, 76),
        (224, 174, 108),
        (84, 124, 152),
        (62, 98, 128),
        (146, 158, 92),
        (114, 134, 78),
        (178, 96, 86),
    ]
    for _ in range(280):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, height))
        rx = int(rng.integers(14, 48))
        ry = int(rng.integers(8, 28))
        col = palette[int(rng.integers(0, len(palette)))]
        draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
    # Soft brush blending
    return base.filter(ImageFilter.GaussianBlur(radius=1.2))


def make_style_photography(width: int = 640, height: int = 360, seed: int = 55) -> Image.Image:
    """Natural photograph simulation: blurred bokeh background + crisp textured focal subject."""
    bg = make_rich_scene(width=width, height=height, seed=seed).filter(ImageFilter.GaussianBlur(radius=4.5))
    fg = make_rich_scene(width=width, height=height, seed=seed + 100)

    # Smooth circular depth-of-field mask centered on subject
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.sqrt(((xx - width * 0.5) / (width * 0.24)) ** 2 + ((yy - height * 0.52) / (height * 0.34)) ** 2)
    mask = np.clip(1.0 - (dist - 0.7) / 0.6, 0.0, 1.0)[:, :, None]

    bg_arr = np.asarray(bg, dtype=np.float32)
    fg_arr = np.asarray(fg, dtype=np.float32)
    blended = np.clip(fg_arr * mask + bg_arr * (1.0 - mask), 0, 255).astype(np.uint8)
    return Image.fromarray(blended, mode="RGB")


def make_style_gui_hud(width: int = 640, height: int = 360) -> Image.Image:
    """Clean GUI / HUD interface: crisp flat panels, progress bars, clean geometric buttons/icons."""
    img = Image.new("RGB", (width, height), (242, 245, 249))
    draw = ImageDraw.Draw(img)
    # Sidebar
    draw.rectangle([0, 0, int(width * 0.22), height], fill=(24, 32, 48))
    for i in range(6):
        y = 26 + i * 44
        fill = (59, 130, 246) if i == 1 else (38, 49, 70)
        draw.rectangle([14, y, int(width * 0.22) - 14, y + 28], fill=fill)
    # Header bar
    draw.rectangle([int(width * 0.22), 0, width, 48], fill=(255, 255, 255), outline=(218, 224, 232), width=1)
    # Dashboard cards
    card_w = int((width * 0.78 - 60) / 2)
    for ci in range(2):
        for ri in range(2):
            x0 = int(width * 0.22) + 20 + ci * (card_w + 20)
            y0 = 68 + ri * 132
            draw.rectangle([x0, y0, x0 + card_w, y0 + 112], fill=(255, 255, 255), outline=(203, 213, 225), width=2)
            # Crisp progress bar inside card
            draw.rectangle([x0 + 16, y0 + 72, x0 + card_w - 16, y0 + 88], fill=(226, 232, 240))
            fill_w = int((card_w - 32) * (0.35 + 0.2 * ci + 0.15 * ri))
            draw.rectangle([x0 + 16, y0 + 72, x0 + 16 + fill_w, y0 + 88], fill=(37, 99, 235))
            # Crisp geometric indicator blocks
            for bi in range(4):
                bx = x0 + 16 + bi * 28
                draw.rectangle([bx, y0 + 22, bx + 18, y0 + 48], fill=(30, 41, 59))
    return img


STYLE_GENERATORS = {
    "pixel_art": make_style_pixel_art,
    "cel_npr": make_style_cel_shading,
    "low_poly": make_style_low_poly,
    "photorealistic": make_style_realistic_3d,
    "painterly": make_style_painterly,
    "photo": make_style_photography,
    "ui": make_style_gui_hud,
}
