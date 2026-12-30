"""Input integrity: what the file declares, what the pixels suggest, and what that limits.

Two detectors look at decoded pixels, so they also work on a PNG made from a lossy source:

* ``block_grid_ratio``: mean absolute neighbour difference at each of the 8 column/row phases;
  strongest phase divided by the second strongest, averaged over both axes. 8x8 block codecs
  make one phase stand out.
* ``high_frequency_ratio``: windowed FFT power in (0.6, 1.0] of Nyquist divided by power in
  (0.15, 0.35], 75th percentile over textured 256 px tiles.

Thresholds were set on 9 screenshots plus JPEG/upscaled copies of them (2026-12-24). They are
in-sample heuristics, not calibrated probabilities.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

BLOCK_GRID_THRESHOLD = 1.07
# Share of the 8 px boundaries that stand out from both neighbours. Real codecs mark most of them (0.5-1.0 on
# video frames re-saved as JPEG 60-85); a panel, a wall or a tree drawn on the 8 px phase marks a few (0-0.25).
BLOCK_GRID_SUPPORT = 0.28
# Some renderers leave a step every 2 px (pixels are shaded in 2x2 groups). Its multiples fall on the 8 px phase too. Seen on
# lossless captures of a WebGL game: 1.19-2.09, against 1.07 at most on JPEG copies of video frames. With it, only a strong grid counts.
TWO_PX_PATTERN = 1.15
_GRID_OVER_TWO_PX = 1.25
HIGH_FREQUENCY_THRESHOLD = 0.008
# Level (0-255) that 99.9% of a black picture stays under. Black transitions of a compressed game video reached 1 to 2.
BLACK_PICTURE_LEVEL = 8.0
_MAX_SIDE = 2048
_SMALL_SIDE = 256


def block_grid_ratio(luma_255: np.ndarray) -> float | None:
    """Return the 8 px grid strength (1.0 = no grid), or None when too small or flat."""
    return block_grid(luma_255)[0]


def two_px_pattern(luma_255: np.ndarray) -> float | None:
    """How much stronger the steps are on every second pixel than on the others, leaving the strongest 8 px phase out."""
    found = []
    for arr in (luma_255, luma_255.T):
        if arr.shape[1] < 64:
            return None
        diff = np.abs(np.diff(arr, axis=1))
        n = (diff.shape[1] // 8) * 8
        smooth = diff[:, :n] < 20.0
        profile = np.where(smooth, diff[:, :n], 0.0).sum(axis=0, dtype=np.float64) / np.maximum(smooth.sum(axis=0), 1)
        phase = profile.reshape(-1, 8).mean(axis=0)
        top = int(phase.argmax())
        same = [phase[k] for k in range(8) if k != top and k % 2 == top % 2]
        other = [phase[k] for k in range(8) if k % 2 != top % 2]
        found.append(float(np.mean(same) / max(np.mean(other), 1e-3)) if np.mean(same) >= 0.02 else 1.0)
    return round(max(found), 3)


def block_grid(luma_255: np.ndarray) -> tuple[float | None, float | None]:
    """Grid strength, and the share of 8 px boundaries that carry it (the weaker of the two axes)."""
    ratios: list[float] = []
    supports: list[float] = []
    for arr in (luma_255, luma_255.T):
        if arr.shape[1] < 64:
            return None, None
        diff = np.abs(np.diff(arr, axis=1))
        smooth = diff < 20.0  # strong scene edges would drown the codec grid
        n = (diff.shape[1] // 8) * 8
        sums = np.where(smooth[:, :n], diff[:, :n], 0.0).sum(axis=0, dtype=np.float64)
        counts = smooth[:, :n].sum(axis=0, dtype=np.float64)
        phase = sums.reshape(-1, 8).sum(axis=0) / np.maximum(counts.reshape(-1, 8).sum(axis=0), 1.0)
        ordered = np.sort(phase)
        if ordered[-1] < 0.05:
            return None, None
        profile = sums / np.maximum(counts, 1.0)
        lines = np.arange(int(phase.argmax()), n, 8)
        lines = lines[(lines > 0) & (lines < n - 1)]
        supports.append(float(np.mean((profile[lines] > profile[lines - 1]) & (profile[lines] > profile[lines + 1]))))
        ratios.append(float(ordered[-1] / max(ordered[-2], 1e-3)))
    return round(float(np.mean(ratios)), 3), round(min(supports), 3)


def high_frequency_ratio(luma_255: np.ndarray) -> float | None:
    """Return the high/mid spatial-frequency power ratio, or None without textured tiles."""
    h, w = luma_255.shape
    tile = min(256, h, w)
    if tile < 64:
        return None
    window = np.outer(np.hanning(tile), np.hanning(tile))
    fy = np.fft.fftfreq(tile)[:, None]
    fx = np.fft.rfftfreq(tile)[None, :]
    radius = np.sqrt(fx * fx + fy * fy) / 0.5
    high = (radius > 0.6) & (radius <= 1.0)
    mid = (radius > 0.15) & (radius <= 0.35)
    values: list[float] = []
    for y in np.linspace(0, h - tile, 4).astype(int):
        for x in np.linspace(0, w - tile, 4).astype(int):
            patch = luma_255[y : y + tile, x : x + tile]
            if float(patch.std()) < 6.0:
                continue
            power = np.abs(np.fft.rfft2((patch - patch.mean()) * window)) ** 2
            values.append(float(power[high].mean() / max(float(power[mid].mean()), 1e-9)))
    return round(float(np.percentile(values, 75)), 4) if values else None


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _declared_color_space(path: Path) -> str:
    try:
        with Image.open(path) as img:
            if img.info.get("icc_profile"):
                return "icc_profile_embedded"
            if "srgb" in img.info:
                return "srgb_declared"
    except (OSError, ValueError):
        pass
    return "unknown"


ONE_COLOR_PCT = 80.0  # uncalibrated: a loading screen holds more, an ordinary sky with ground holds less
_SAME_COLOR = 6  # levels of 255 per channel


def dominant_color_pct(rgb: np.ndarray) -> float:
    """Share of the picture that is one and the same colour: loading screens, menus, a camera inside a block."""
    small = rgb[::2, ::2].astype(np.int32)
    packed = (small[..., 0] >> 3) * 1024 + (small[..., 1] >> 3) * 32 + (small[..., 2] >> 3)
    mode = np.bincount(packed.ravel()).argmax()
    center = small[packed == mode].mean(axis=0)
    # In a dark picture a whole textured cave fits inside a few levels, so "the same color" shrinks with it.
    tolerance = max(1.0, min(_SAME_COLOR, 0.08 * float(np.percentile(small.max(axis=2), 95.0))))
    return round(float((np.abs(small - center).max(axis=2) <= tolerance).mean()) * 100.0, 1)


def assess_input(
    path: Path,
    prep_meta: dict[str, Any],
    viewport: Image.Image,
    analysis_size: tuple[int, int],
) -> dict[str, Any]:
    """Build the input quality report for one image. Never modifies the original file."""
    vw, vh = viewport.size
    # Crop (never resize) large frames: resizing would erase both pixel signatures.
    left, top = max(0, (vw - _MAX_SIDE) // 2) // 8 * 8, max(0, (vh - _MAX_SIDE) // 2) // 8 * 8
    region = viewport.crop((left, top, min(vw, left + _MAX_SIDE), min(vh, top + _MAX_SIDE)))
    luma = np.asarray(region.convert("L"), dtype=np.float32)
    grid, support = block_grid(luma)
    pattern = two_px_pattern(luma)
    needed = _GRID_OVER_TWO_PX if pattern is not None and pattern >= TWO_PX_PATTERN else BLOCK_GRID_THRESHOLD
    hf = high_frequency_ratio(luma)

    empty = bool(np.percentile(luma, 99.9) < BLACK_PICTURE_LEVEL)
    dominant = dominant_color_pct(np.asarray(region.convert("RGB"), dtype=np.uint8))
    lossy = bool(prep_meta.get("lossy_input", False))
    suspected_compression = bool(
        grid is not None and grid >= needed and support is not None and support >= BLOCK_GRID_SUPPORT
    )
    low_hf = bool(hf is not None and hf < HIGH_FREQUENCY_THRESHOLD)
    mode = str(prep_meta.get("color_mode", ""))
    bit_depth = 16 if mode.startswith("I;16") else 32 if mode in ("I", "F") else 1 if mode == "1" else 8
    aspect = vw / max(1, vh)
    small = min(vw, vh) < _SMALL_SIDE
    downsampled = analysis_size[0] < vw or analysis_size[1] < vh

    limitations: list[str] = []
    if lossy:
        source = "Source declared lossy (--source-lossy)" if prep_meta.get("declared_lossy_source") else "Lossy file format"
        limitations.append(f"{source}: fine detail, noise and banding may be altered by compression.")
    if suspected_compression:
        limitations.append(
            f"8 px block grid found in pixels (ratio {grid}): probable earlier lossy compression "
            "(8 px pixel-art tiles can also trigger this)."
        )
    if empty:
        limitations.append("Practically the whole picture is black: there is nothing in it to judge.")
    if low_hf:
        limitations.append(
            f"Very little high-frequency content (ratio {hf}): possible upscaling, blur or heavy compression; "
            "these cannot be told apart from one frame."
        )
    if downsampled:
        limitations.append("Analysis runs below the image resolution; 1-2 px detail is attenuated.")
    if small:
        limitations.append(f"Shortest side under {_SMALL_SIDE} px: not enough data for micro-detail conclusions.")
    if prep_meta.get("has_alpha"):
        limitations.append("Alpha channel was composited onto a matte colour before analysis.")
    if bit_depth > 8:
        limitations.append(f"{bit_depth}-bit input was scaled to 8-bit for the standard analyzers.")
    if int(prep_meta.get("n_frames", 1) or 1) > 1:
        limitations.append("Multi-frame file: only the first frame was analyzed.")
    if aspect > 3.0 or aspect < 1.0 / 3.0:
        limitations.append(f"Unusual aspect ratio ({aspect:.2f}): grid and centre/periphery metrics are less meaningful.")

    transforms = [
        key
        for key in ("exif_transposed", "bit_depth_scaled", "applied_crop_pct", "auto_trimmed_bars_px", "alpha_composited_bg")
        if prep_meta.get(key)
    ]
    native = prep_meta.get("native_resolution", {"width": vw, "height": vh})
    return {
        "format": prep_meta.get("format"),
        "lossy_compression": lossy,
        "suspected_prior_compression": suspected_compression,
        "block_grid_ratio": grid,
        "block_grid_support": support,
        "two_px_pattern": pattern,
        "low_high_frequency_content": low_hf,
        "almost_black": empty,
        "dominant_color_pct": dominant,
        "mostly_one_color": bool(not empty and dominant >= ONE_COLOR_PCT),
        "declared_lossy_source": bool(prep_meta.get("declared_lossy_source")),
        "high_frequency_ratio": hf,
        "native_resolution": [native["width"], native["height"]],
        "analysis_resolution": [analysis_size[0], analysis_size[1]],
        "downsampled_for_analysis": downsampled,
        "small_image": small,
        "aspect_ratio": round(aspect, 3),
        "bit_depth": bit_depth,
        "color_mode": mode,
        "color_space": _declared_color_space(path),
        "has_alpha": bool(prep_meta.get("has_alpha", False)),
        "has_camera_metadata": prep_meta.get("camera_exif") is not None,
        "transforms_applied": transforms + (["analysis_resize"] if downsampled else []),
        "sha256": file_sha256(path),
        "limitations": limitations,
    }
