"""Deterministic synthetic calibration fixtures ("gabarito") for Wave 1 verification.

All assets (images, 16-bit PQ PNGs with real cICP chunks, EXIF JPEGs, FPS CSVs) are generated
procedurally in memory / tmp_path with fixed seeds and zero external dependencies beyond NumPy + Pillow.
"""

from __future__ import annotations

import binascii
import math
import struct
import zlib
from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from fixtures.synthetic_generators import make_rich_scene


# ---------------------------------------------------------------------------
# 1.1 Dense full-frame scene vs Normal focal subject scene
# ---------------------------------------------------------------------------


def make_dense_fullframe_scene(width: int = 640, height: int = 360, seed: int = 101) -> Image.Image:
    """Uniformly dense, high-detail full-frame scene with crisp features in every single tile.

    Simulates dense games (Dark Souls / Stardew / Minecraft / cluttered dungeon) where saliency
    is distributed across ~100% of the viewport, leaving <10% true low-detail background.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

    # Multi-scale textured stone/foliage grid filling 100% of frame evenly
    tile_x = (xx.astype(np.int32) // 16)
    tile_y = (yy.astype(np.int32) // 16)
    checker = ((tile_x + tile_y) % 2).astype(np.float32)

    # Rich high-frequency geometric detail everywhere (brick mortar + leaf-like waves)
    mortar = ((xx.astype(np.int32) % 16) < 2) | ((yy.astype(np.int32) % 16) < 2)
    wave1 = np.sin(xx * 0.55 + yy * 0.35) * 35.0
    wave2 = np.cos(xx * 0.30 - yy * 0.75) * 28.0

    r = np.where(mortar, 28.0, 90.0 + 75.0 * checker + wave1)
    g = np.where(mortar, 32.0, 105.0 + 65.0 * (1.0 - checker) + wave2)
    b = np.where(mortar, 38.0, 82.0 + 60.0 * checker - 0.5 * wave1)

    # Add deterministic small per-tile variation (not isotropic noise)
    tile_vals = rng.uniform(-18.0, 18.0, size=(height // 16 + 2, width // 16 + 2))
    tv = tile_vals[tile_y, tile_x]
    arr = np.stack(
        [
            np.clip(r + tv, 10, 245),
            np.clip(g + tv * 0.8, 10, 245),
            np.clip(b - tv * 0.5, 10, 245),
        ],
        axis=2,
    ).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Draw small crisp architectural rivets/corners in every 32x32 block across entire frame
    for y in range(8, height - 8, 32):
        for x in range(8, width - 8, 32):
            draw.rectangle([x, y, x + 10, y + 10], fill=(220, 210, 185), outline=(25, 25, 30), width=1)
    return img


def make_focal_subject_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Clear focal subject in center (~20% of area) against a calm, smooth background (>70% area)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    # Calm smooth background sky/backdrop
    r = np.clip(75.0 + 25.0 * yn, 0, 255)
    g = np.clip(95.0 + 20.0 * yn, 0, 255)
    b = np.clip(130.0 - 15.0 * yn, 0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Detailed focal subject centered in [35%..65%] x [25%..75%]
    x0, y0 = int(width * 0.36), int(height * 0.25)
    x1, y1 = int(width * 0.64), int(height * 0.75)
    draw.rectangle([x0, y0, x1, y1], fill=(215, 165, 95), outline=(25, 20, 18), width=3)
    # Crisp detailed lattice inside focal subject
    step = 14
    for y in range(y0 + 10, y1 - 12, step):
        for x in range(x0 + 10, x1 - 12, step):
            col = (242, 232, 200) if ((x + y) // step) % 2 == 0 else (38, 46, 62)
            draw.rectangle([x, y, x + 8, y + 8], fill=col, outline=(20, 20, 24), width=1)
    return img


# ---------------------------------------------------------------------------
# 1.3 & 1.4 Clean noise-free base scene + blur / noise ladders + fine texture
# ---------------------------------------------------------------------------


def make_clean_textured_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Noise-free architectural + landscape scene with crisp edges, windows, and smooth gradients.

    Unlike make_rich_scene (which adds sigma=2 micro-texture), this image has EXACTLY zero
    synthetic random noise so Gaussian noise ladders (sigma = 0, 2, 4, 7, 10, 14) and blur
    ladders (0.0, 0.3, 0.6, 1.0, 1.5 px) start from a pure baseline.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)

    # Smooth sky gradient
    r = 52.0 + 150.0 * np.power(np.clip(yn * 1.3, 0.0, 1.0), 1.15)
    g = 90.0 + 105.0 * np.power(np.clip(yn * 1.25, 0.0, 1.0), 1.1)
    b = 178.0 - 68.0 * np.clip(yn * 1.25, 0.0, 1.0)

    # Rolling hills
    ridge_y = 0.50 + 0.05 * np.sin(xn * 8.0 + 0.4) + 0.025 * np.cos(xn * 19.0)
    mountain = yn >= ridge_y
    m_shade = 0.65 + 0.35 * np.clip((yn - ridge_y) * 5.0, 0.0, 1.0)
    r = np.where(mountain, 58.0 * m_shade + 18.0 * (1.0 - xn), r)
    g = np.where(mountain, 84.0 * m_shade + 16.0 * xn, g)
    b = np.where(mountain, 94.0 * m_shade + 22.0, b)

    # Smooth ground plane
    ground_y = 0.68 + 0.02 * np.sin(xn * 5.0)
    ground = yn >= ground_y
    g_grad = np.clip((yn - ground_y) / 0.32, 0.0, 1.0)
    r = np.where(ground, 76.0 + 44.0 * g_grad, r)
    g = np.where(ground, 102.0 + 36.0 * g_grad, g)
    b = np.where(ground, 64.0 + 22.0 * g_grad, b)

    arr = np.stack(
        [np.clip(r, 15, 240), np.clip(g, 15, 240), np.clip(b, 15, 240)],
        axis=2,
    ).astype(np.uint8)

    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    buildings = [
        (0.08, 0.32, 0.24, 0.72, (104, 96, 88), (210, 218, 226)),
        (0.27, 0.24, 0.45, 0.74, (124, 108, 94), (228, 204, 156)),
        (0.48, 0.36, 0.64, 0.71, (84, 92, 108), (186, 202, 220)),
        (0.68, 0.30, 0.86, 0.73, (130, 100, 84), (232, 214, 180)),
    ]
    for bx0, by0, bx1, by1, wall_col, win_col in buildings:
        x0, y0 = int(bx0 * width), int(by0 * height)
        x1, y1 = int(bx1 * width), int(by1 * height)
        draw.rectangle([x0, y0, x1, y1], fill=wall_col, outline=(42, 40, 38), width=1)
        cols, rows = 5, 6
        pad_x = max(2, (x1 - x0) // 14)
        pad_y = max(2, (y1 - y0) // 16)
        step_x = max(4, (x1 - x0 - 2 * pad_x) // cols)
        step_y = max(4, (y1 - y0 - 2 * pad_y) // rows)
        ww = max(2, int(step_x * 0.56))
        wh = max(2, int(step_y * 0.56))
        for ry in range(rows):
            for cx in range(cols):
                wx = x0 + pad_x + cx * step_x
                wy = y0 + pad_y + ry * step_y
                if wx + ww < x1 - 2 and wy + wh < y1 - 2:
                    lit = ((ry * 5 + cx * 3) % 4) != 0
                    c = win_col if lit else (38, 44, 54)
                    draw.rectangle([wx, wy, wx + ww, wy + wh], fill=c, outline=(30, 32, 36), width=1)

    return img


def apply_gaussian_blur(img: Image.Image, radius: float) -> Image.Image:
    if radius <= 0.0:
        return img.copy()
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def apply_gaussian_noise(img: Image.Image, sigma_255: float, seed: int = 77) -> Image.Image:
    """Add exact zero-mean Gaussian noise (sigma on 0..255 scale) to an RGB image."""
    if sigma_255 <= 0.0:
        return img.copy()
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.normal(0.0, sigma_255, size=arr.shape).astype(np.float32)
    out = np.clip(np.round(arr + noise), 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def make_fine_texture_control_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Structured fine organic/directional texture (grass blades + fine striped weave) without random noise."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    # Coherent fine diagonal grass/reed ridges with gentle macro curvature
    phase = xx * 0.72 + yy * 0.18 + 3.0 * np.sin(yy * 0.03)
    stripes = 0.5 + 0.5 * np.sin(phase)
    # Secondary gentle macro shading
    macro = 0.85 + 0.15 * np.sin(xx * 0.02) * np.cos(yy * 0.02)

    r = np.clip((58.0 + 72.0 * stripes) * macro, 20, 230)
    g = np.clip((92.0 + 96.0 * stripes) * macro, 25, 235)
    b = np.clip((48.0 + 52.0 * stripes) * macro, 20, 220)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def make_minimalist_flat_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Clean minimalist sky gradient with zero blur and almost no edges (flat-region blur guard)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    r = np.clip(90.0 + 40.0 * yn, 0, 255)
    g = np.clip(115.0 + 35.0 * yn, 0, 255)
    b = np.clip(165.0 - 20.0 * yn, 0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


# ---------------------------------------------------------------------------
# 1.5 Intentional dark silhouette vs crushed broken gamma
# ---------------------------------------------------------------------------


def make_dark_silhouette_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Hollow Knight / Limbo style dark silhouette scene:
    ~95%+ dark moody scene (luma 0..22) + small crisp bright focal elements (~2-3% of pixels at 235..255).

    Produces LOW P95-P05 (<0.12) yet HIGH P99-P01 (>0.80) with clean bright accents.
    """
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    yn = yy / max(1, height - 1)
    xn = xx / max(1, width - 1)

    # Moody dark slate/indigo cave backdrop (values 4..20)
    r = np.clip(3.0 + 8.0 * (1.0 - yn), 0, 255)
    g = np.clip(5.0 + 12.0 * (1.0 - yn), 0, 255)
    b = np.clip(10.0 + 18.0 * (1.0 - yn), 0, 255)
    # Dark foreground platform silhouette at bottom (near-black)
    platform = yn > 0.72
    r = np.where(platform, 1.0, r)
    g = np.where(platform, 2.0, g)
    b = np.where(platform, 4.0, b)

    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Small crisp bright protagonist mask/cloak (~1.5% of image) at center
    cx, cy = width // 2, int(height * 0.64)
    draw.ellipse([cx - 18, cy - 22, cx + 18, cy + 14], fill=(248, 250, 255))
    # Dark hollow eyes on the bright mask
    draw.ellipse([cx - 10, cy - 8, cx - 3, cy + 1], fill=(5, 6, 10))
    draw.ellipse([cx + 3, cy - 8, cx + 10, cy + 1], fill=(5, 6, 10))

    # Three small glowing streetlamps / fireflies (~1.2% of image total)
    lamps = [(int(width * 0.22), int(height * 0.52), 14), (int(width * 0.78), int(height * 0.48), 15), (int(width * 0.62), int(height * 0.32), 10)]
    for lx, ly, rad in lamps:
        draw.ellipse([lx - rad, ly - rad, lx + rad, ly + rad], fill=(252, 238, 190))

    return img


def make_crushed_broken_gamma_scene(width: int = 640, height: int = 360) -> Image.Image:
    """Genuinely darkened / crushed broken-gamma scene with NO bright accents (low P95-P05 AND low P99-P01)."""
    base = np.asarray(make_rich_scene(width, height, seed=42), dtype=np.float32)
    # Crush shadows and collapse peak brightness below ~42/255
    crushed = np.clip((base - 65.0) * 0.22, 0.0, 48.0).astype(np.uint8)
    return Image.fromarray(crushed, mode="RGB")


# ---------------------------------------------------------------------------
# 1.6 HUD / Webcam overlay injection for --exclude-rect verification
# ---------------------------------------------------------------------------


def add_hud_rect_overlay(
    img: Image.Image,
    x_pct: float,
    y_pct: float,
    w_pct: float,
    h_pct: float,
) -> Image.Image:
    """Stamp a loud, high-contrast HUD/webcam box onto a copy of `img` at percentage coordinates."""
    out = img.copy()
    w, h = out.size
    x0 = int(round(w * x_pct / 100.0))
    y0 = int(round(h * y_pct / 100.0))
    x1 = int(round(w * (x_pct + w_pct) / 100.0))
    y1 = int(round(h * (y_pct + h_pct) / 100.0))
    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x1, y1], fill=(0, 0, 0))
    # Fill with loud neon/white checkerboard and bright bars that heavily distort contrast/clipping/detail
    step = 8
    for y in range(y0 + 2, y1 - 2, step):
        for x in range(x0 + 2, x1 - 2, step):
            col = (255, 255, 255) if ((x // step) + (y // step)) % 2 == 0 else (255, 0, 128)
            draw.rectangle([x, y, min(x + step - 2, x1 - 1), min(y + step - 2, y1 - 1)], fill=col)
    return out


# ---------------------------------------------------------------------------
# 2.1 Color count, dominant palette, smooth vs 4-bit banded gradient
# ---------------------------------------------------------------------------


def make_exact_palette_image(
    width: int = 400,
    height: int = 200,
    palette_fracs: Sequence[Tuple[Tuple[int, int, int], float]] = (
        ((20, 40, 120), 0.40),
        ((210, 60, 45), 0.25),
        ((40, 175, 80), 0.15),
        ((235, 200, 50), 0.12),
        ((240, 240, 245), 0.08),
    ),
) -> Image.Image:
    """Create an exact vertical-stripe image with exact unique RGB count and exact area percentages."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    x = 0
    for idx, (rgb, frac) in enumerate(palette_fracs):
        x_end = width if idx == len(palette_fracs) - 1 else min(width, x + int(round(width * frac)))
        arr[:, x:x_end, 0] = rgb[0]
        arr[:, x:x_end, 1] = rgb[1]
        arr[:, x:x_end, 2] = rgb[2]
        x = x_end
    return Image.fromarray(arr, mode="RGB")


def make_smooth_gradient_image(width: int = 512, height: int = 256) -> Image.Image:
    """Smooth 8-bit sky-like continuous ramp (every 1-2 px increments smoothly, zero stair-step banding)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    t = (0.75 * (xx / max(1, width - 1)) + 0.25 * (yy / max(1, height - 1)))
    r = np.clip(np.round(20.0 + 210.0 * t), 0, 255).astype(np.uint8)
    g = np.clip(np.round(45.0 + 185.0 * t), 0, 255).astype(np.uint8)
    b = np.clip(np.round(90.0 + 150.0 * t), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")


def make_banded_4bit_gradient_image(width: int = 512, height: int = 256, bits: int = 4) -> Image.Image:
    """Quantize a smooth gradient to `bits`-bit precision (4-bit = 16 steps) creating clear posterization/banding."""
    smooth = np.asarray(make_smooth_gradient_image(width, height), dtype=np.float32)
    levels = (1 << bits) - 1
    quant = np.round((smooth / 255.0) * levels) / levels * 255.0
    return Image.fromarray(np.clip(np.round(quant), 0, 255).astype(np.uint8), mode="RGB")


def make_subtle_step_banded_gradient(width: int = 512, height: int = 256, step_size: int = 2) -> Image.Image:
    """Gradient with wide flat plateaus separated by subtle 2/255 step transitions (classic 8-bit video banding)."""
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)
    # 16 wide plateaus over a narrow 32-level dark-sky range (steps of 2/255 every 32 pixels)
    band_idx = np.floor(x * 16.0)
    band_idx = np.clip(band_idx, 0, 15)
    vals = (40.0 + band_idx * float(step_size)).astype(np.uint8)
    r = np.tile(vals[None, :], (height, 1))
    g = np.tile((vals + 10)[None, :], (height, 1))
    b = np.tile((vals + 30)[None, :], (height, 1))
    return Image.fromarray(np.stack([r, g, b], axis=2), mode="RGB")


# ---------------------------------------------------------------------------
# 2.2 Synthetic FPS / Frametime CSV generators (PresentMon, CapFrameX, MangoHud)
# ---------------------------------------------------------------------------


def build_known_frametimes_ms() -> list[float]:
    """Return 1000 deterministic frametimes (ms):
    - 988 normal frames at 16.6667 ms (~60 FPS)
    - 10 moderate stutter frames at 40.0 ms (25 FPS)
    - 2 severe stutter frames at 100.0 ms (10 FPS)
    Total = 1000 frames.
    """
    fts = [16.6667] * 988 + [40.0] * 10 + [100.0] * 2
    # Interleave spikes evenly so temporal ordering is realistic
    out = [16.6667] * 1000
    for idx in range(10):
        out[idx * 95 + 50] = 40.0
    out[400] = 100.0
    out[800] = 100.0
    assert len(out) == len(fts)
    return out


def write_presentmon_csv(path: Path, frametimes_ms: Sequence[float]) -> Path:
    lines = [
        "Application,ProcessID,SwapChainAddress,Runtime,SyncInterval,PresentFlags,AllowsTearing,PresentMode,Dropped,TimeInSeconds,MsBetweenPresents,MsBetweenDisplayChange,MsInPresentAPI,MsUntilRenderComplete,MsUntilDisplayed"
    ]
    t = 0.0
    for ft in frametimes_ms:
        t += ft / 1000.0
        lines.append(
            f"Game.exe,1234,0x0001,DXGI,0,0,1,Hardware: Independent Flip,0,{t:.6f},{ft:.4f},{ft:.4f},0.20,8.50,12.00"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_capframex_csv(path: Path, frametimes_ms: Sequence[float]) -> Path:
    lines = [
        "Application,TimeInSeconds,MsBetweenPresents,Frametime,GPU_Busy"
    ]
    t = 0.0
    for ft in frametimes_ms:
        t += ft / 1000.0
        lines.append(f"CyberGame.exe,{t:.6f},{ft:.4f},{ft:.4f},11.2")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_mangohud_csv(path: Path, frametimes_ms: Sequence[float]) -> Path:
    lines = [
        "os,cpu,gpu,ram,kernel,driver,cpuscheduler",
        "Linux,Ryzen 7,RTX 4070,32000,6.8.0,550.54,none",
        "fps,frametime,cpu_load,gpu_load,cpu_temp,gpu_temp",
    ]
    for ft in frametimes_ms:
        fps = 1000.0 / ft if ft > 0 else 0.0
        lines.append(f"{fps:.2f},{ft:.4f},42.0,95.0,62,68")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# 2.3 Synthetic 16-bit PNG with real cICP PQ (ST 2084 / BT.2020) chunk
# ---------------------------------------------------------------------------


def nits_to_pq_u16(nits: np.ndarray | float) -> np.ndarray:
    """Convert absolute luminance in nits [0..10000] to 16-bit ST 2084 PQ code values [0..65535]."""
    y = np.clip(np.asarray(nits, dtype=np.float64) / 10000.0, 0.0, 1.0)
    m1 = 2610.0 / 16384.0
    m2 = (2523.0 / 4096.0) * 128.0
    c1 = 3424.0 / 4096.0
    c2 = (2413.0 / 4096.0) * 32.0
    c3 = (2392.0 / 4096.0) * 32.0
    ym1 = np.power(y, m1)
    ep = np.power((c1 + c2 * ym1) / (1.0 + c3 * ym1), m2)
    return np.clip(np.round(ep * 65535.0), 0, 65535).astype(np.uint16)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = binascii.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def save_16bit_pq_bt2020_png(
    path: Path,
    width: int = 200,
    height: int = 100,
) -> Path:
    """Write a spec-compliant 16-bit RGB PNG with real cICP (BT.2020 + PQ transfer=16) and cLLi chunks.

    Pixel layout by column fraction:
    - 50% (x in [0, 100)): neutral 100 nits (inside SDR <= 203 nits, inside sRGB gamut)
    - 30% (x in [100, 160)): neutral 400 nits (HDR > 203 nits, inside sRGB gamut)
    - 20% (x in [160, 200)): pure BT.2020 green (R=0, G=1000 nits, B=0) -> >203 nits AND wide gamut outside sRGB!
    """
    rgb16 = np.zeros((height, width, 3), dtype=np.uint16)

    v100 = int(nits_to_pq_u16(100.0))
    v400 = int(nits_to_pq_u16(400.0))
    v1000 = int(nits_to_pq_u16(1000.0))

    x1 = width // 2
    x2 = int(round(width * 0.80))

    rgb16[:, :x1, :] = v100
    rgb16[:, x1:x2, :] = v400
    # Wide-gamut BT.2020 pure green at 1000 nits (Y = 0.678 * 1000 = 678 nits > 203 nits, peak channel = 1000 nits)
    rgb16[:, x2:, 0] = 0
    rgb16[:, x2:, 1] = v1000
    rgb16[:, x2:, 2] = 0

    # PNG stores 16-bit big-endian samples with 1 filter byte (0 = None) per scanline
    be = rgb16.astype(">u2")
    raw_rows = []
    for y in range(height):
        raw_rows.append(b"\x00" + be[y].tobytes())
    compressed = zlib.compress(b"".join(raw_rows), level=6)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0))
    # cICP: primaries=9 (BT.2020), transfer=16 (PQ / ST 2084), matrix=0 (RGB), full_range=1
    cicp = _png_chunk(b"cICP", struct.pack(">BBBB", 9, 16, 0, 1))
    # cLLi: MaxCLL = 1000 nits (in 0.0001 cd/m^2 units -> 10_000_000), MaxFALL = 350 nits (3_500_000)
    clli = _png_chunk(b"cLLi", struct.pack(">II", 10_000_000, 3_500_000))
    idat = _png_chunk(b"IDAT", compressed)
    iend = _png_chunk(b"IEND", b"")

    path.write_bytes(sig + ihdr + cicp + clli + idat + iend)
    return path


# ---------------------------------------------------------------------------
# 4.1 Synthetic JPEG with real camera EXIF tags (ISO, ExposureTime, FNumber, FocalLength, Model)
# ---------------------------------------------------------------------------


def save_exif_camera_jpeg(
    path: Path,
    img: Image.Image,
    *,
    iso: int = 6400,
    exposure_time: Tuple[int, int] = (1, 15),
    f_number: Tuple[int, int] = (28, 10),
    focal_length: Tuple[int, int] = (50, 1),
    camera_model: str = "CalibCam Pro",
) -> Path:
    """Save a JPEG with standard Exif IFD (0x8769) tags readable by Pillow Image.getexif()."""
    from PIL.TiffImagePlugin import IFDRational

    exif = Image.Exif()
    exif[272] = camera_model  # Model
    exif_ifd = exif.get_ifd(0x8769)
    exif_ifd[34855] = int(iso)  # ISOSpeedRatings / PhotographicSensitivity
    exif_ifd[33434] = IFDRational(exposure_time[0], exposure_time[1])  # ExposureTime
    exif_ifd[33437] = IFDRational(f_number[0], f_number[1])  # FNumber
    exif_ifd[37386] = IFDRational(focal_length[0], focal_length[1])  # FocalLength
    img.save(path, format="JPEG", quality=92, exif=exif.tobytes())
    return path
