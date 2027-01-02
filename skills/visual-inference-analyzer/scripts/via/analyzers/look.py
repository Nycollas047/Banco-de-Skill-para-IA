"""Look of a frame: how light, color, material contrast and masses are laid out, and what changed in B.

Everything here describes encoded sRGB pixels. "Stops" are log2 ratios of linearised pixel luminance, so
they compare areas of the picture; they are not light in the scene. A frame does not say why it looks the
way it does: reading a mood or an intention out of these figures belongs to :mod:`via.art_direction`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from via.analyzers import gaussian_blur
from via.analyzers.semantic_roi import rgb_to_lab

LONG_SIDE = 512  # every scale below is relative to this canvas, so sizes are comparable between files
_FLOOR = 0.002  # linear luminance floor, keeps stops finite in pure black
_LIGHT_SIGMA = 0.055  # of the short side: smooth light, not objects
_MIN_SIDE = 96
_WARM_POOL_B = 18.0
_SATURATION = (0.25, 3.0)  # range searched
_SATURATION_GAIN = 0.25  # share of the error left by the curves that a saturation must clear to be kept
GRADE_NODES = 33
_TILE = 16
BANDS = {"fine": (0.7, 1.5), "medium": (2.5, 6.0), "broad": (12.0, 24.0)}
ZONES = tuple(f"{v}_{h}" for v in ("top", "middle", "bottom") for h in ("left", "centre", "right"))
TONES = ("shadows", "midtones", "highlights")


def canvas(rgb: np.ndarray, exclude: np.ndarray | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Frame reduced to the working size (0..1) and its usable pixels; None when it is too small."""
    height, width = rgb.shape[:2]
    if min(height, width) < _MIN_SIDE:
        return None
    scale = min(1.0, LONG_SIDE / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BOX), dtype=np.float32) / 255.0
    if exclude is None:
        return small, np.ones(small.shape[:2], dtype=bool)
    share = np.asarray(Image.fromarray(exclude.astype(np.uint8) * 255).resize(size, Image.Resampling.BOX))
    valid = share < 8
    return (small, valid) if valid.mean() >= 0.25 else None


def linear_luminance(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return (linear @ np.array([0.2126, 0.7152, 0.0722])).astype(np.float32)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return (rgb @ np.array([0.2126, 0.7152, 0.0722])).astype(np.float32)


def _smooth(values: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that ignores excluded pixels."""
    weight = gaussian_blur(valid.astype(np.float32), sigma)
    return gaussian_blur(np.where(valid, values, 0.0).astype(np.float32), sigma) / np.maximum(weight, 1e-3)


def _bands(luma: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Contrast at three sizes over mean brightness, so a brighter copy keeps the same figures."""
    mean = max(float(luma[valid].mean()), 0.02)
    out = {}
    for name, (small, large) in BANDS.items():
        band = _smooth(luma, valid, small) - _smooth(luma, valid, large)
        out[name] = round(float(np.sqrt((band[valid] ** 2).mean())) / mean, 4)
    return out


def _focus(lab: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    """Where the picture differs most from what surrounds it. Contrast attracts; meaning is not seen here."""
    height, width = valid.shape
    near, far = 0.02 * min(height, width), 0.12 * min(height, width)
    signal = np.zeros(valid.shape, dtype=np.float32)
    for channel in range(3):
        plane = lab[..., channel].astype(np.float32)
        signal += (_smooth(plane, valid, near) - _smooth(plane, valid, far)) ** 2
    signal = np.where(valid, _smooth(np.sqrt(signal), valid, 0.05 * min(height, width)), 0.0)
    total = float(signal.sum())
    if total <= 0:
        return {"focus_x_pct": None, "focus_y_pct": None, "focus_share_pct": None, "rival_count": None}
    peak_y, peak_x = np.unravel_index(int(signal.argmax()), signal.shape)
    # Greedy peaks at least a quarter of the short side apart.
    rivals, work, reach = 0, signal.copy(), 0.25 * min(height, width)
    yy, xx = np.mgrid[:height, :width]
    top = float(signal.max())
    while rivals < 9:
        y, x = np.unravel_index(int(work.argmax()), work.shape)
        if work[y, x] < 0.8 * top:
            break
        rivals += 1
        work[(yy - y) ** 2 + (xx - x) ** 2 < reach * reach] = 0.0
    around = (yy - peak_y) ** 2 + (xx - peak_x) ** 2 < (0.2 * min(height, width)) ** 2
    return {
        "focus_x_pct": round(100.0 * (peak_x + 0.5) / width, 1),
        "focus_y_pct": round(100.0 * (peak_y + 0.5) / height, 1),
        "focus_share_pct": round(100.0 * float(signal[around].sum()) / total, 2),
        "rival_count": max(0, rivals - 1),
    }


_BLACK_LUMA = 16 / 255
_FLAT_SPAN = 3 / 255


def _zone(values: np.ndarray, valid: np.ndarray) -> dict[str, float | None]:
    height, width = valid.shape
    out: dict[str, float | None] = {}
    for index, name in enumerate(ZONES):
        row, col = divmod(index, 3)
        area = (slice(row * height // 3, (row + 1) * height // 3), slice(col * width // 3, (col + 1) * width // 3))
        inside = values[area][valid[area]]
        out[name] = round(float(inside.mean()), 3) if inside.size >= 64 else None
    return out


def tone_masks(luma: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    """Darkest third, middle third and brightest third of the usable pixels."""
    low, high = np.percentile(luma[valid], (33.3, 66.7))
    return [valid & (luma <= low), valid & (luma > low) & (luma <= high), valid & (luma > high)]


def measure_look(rgb: np.ndarray, *, exclude_mask: np.ndarray | None = None) -> dict[str, Any]:
    prepared = canvas(rgb, exclude_mask)
    if prepared is None:
        return {"measurable": False, "reason": "too small, or too little left outside the excluded areas"}
    small, valid = prepared
    luma, lab = _luma(small), rgb_to_lab(small * 255.0)
    stops = np.log2(linear_luminance(small) + _FLOOR)
    values = luma[valid]
    p01, p05, p50, p95, p99 = (float(v) for v in np.percentile(values, (1, 5, 50, 95, 99)))
    if p99 <= _BLACK_LUMA:
        return {"measurable": False, "reason": "the picture is black or nearly black (fade, loading screen or cut)"}
    dark, _, bright = tone_masks(luma, valid)
    if p99 - p01 < _FLAT_SPAN or not dark.any() or not bright.any():
        return {"measurable": False, "reason": "the picture is one flat tone: there is no light or color structure to read"}
    sigma = _LIGHT_SIGMA * min(valid.shape)
    light = _smooth(stops, valid, sigma)
    low, high = (float(v) for v in np.percentile(light[valid], (10, 90)))
    shadow_lab, bright_lab = lab[dark].mean(axis=0), lab[bright].mean(axis=0)
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    mean_lab = lab[valid].mean(axis=0)

    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    colored = valid & (chroma > 8.0)
    warm_px, cool_px = colored & (hue >= 20) & (hue < 95), colored & (hue >= 170) & (hue < 290)

    # Bright spots well above their own surroundings: highlights on material, lamps, foam, snow glints.
    accent = valid & (stops - _smooth(stops, valid, 6.0) > 1.0) & (luma > 0.35)
    warm_pool = valid & (_smooth(lab[..., 2], valid, 0.03 * min(valid.shape)) > _WARM_POOL_B) & (
        light > np.percentile(light[valid], 80))
    rows, cols = luma.shape[0] // _TILE, luma.shape[1] // _TILE
    crop = (slice(0, rows * _TILE), slice(0, cols * _TILE))
    tiles = luma[crop].reshape(rows, _TILE, cols, _TILE)
    usable = valid[crop].reshape(rows, _TILE, cols, _TILE).mean(axis=(1, 3)) >= 0.75
    ratio = (tiles.std(axis=(1, 3)) / np.maximum(tiles.mean(axis=(1, 3)), 0.04))[usable]

    masses = [float((values < 0.2).mean()), float(((values >= 0.2) & (values < 0.55)).mean()), float((values >= 0.55).mean())]
    return {
        "measurable": True,
        "key": round(p50, 4),
        "black_floor": round(p05, 4),
        "tonal_range": round(p95 - p05, 4),
        "light_range_stops": round(high - low, 3),
        "warmth_b": round(float(mean_lab[2]), 2),
        "tint_a": round(float(mean_lab[1]), 2),
        "warm_area_pct": round(100.0 * float(warm_px[valid].mean()), 1),
        "cool_area_pct": round(100.0 * float(cool_px[valid].mean()), 1),
        "tone_split_b": round(float(bright_lab[2] - shadow_lab[2]), 2),
        "chroma_mean": round(float(chroma[valid].mean()), 2),
        "chroma_p90": round(float(np.percentile(chroma[valid], 90)), 2),
        "warm_cool_spread_b": round(float(np.subtract(*np.percentile(lab[..., 2][valid], (95, 5)))), 2),
        "accent_pct": round(100.0 * float(accent[valid].mean()), 3),
        "warm_pool_pct": round(100.0 * float(warm_pool[valid].mean()), 2),
        "plain_tiles_pct": round(100.0 * float((ratio < 0.06).mean()), 2) if ratio.size else None,
        "contrast_fine": (bands := _bands(luma, valid))["fine"],
        "contrast_medium": bands["medium"],
        "contrast_broad": bands["broad"],
        "mass_dark_pct": round(100.0 * masses[0], 1),
        "mass_mid_pct": round(100.0 * masses[1], 1),
        "mass_light_pct": round(100.0 * masses[2], 1),
        **_focus(lab, valid),
        "zone_light_stops": _zone(light - float(light[valid].mean()), valid),
        "zone_warmth_b": _zone(lab[..., 2], valid),
    }


def measure_subject(rgb: np.ndarray, box_pct: tuple[float, float, float, float]) -> dict[str, Any]:
    """Declared subject box against the ring around it (half its size wide). The box is the caller's word."""
    prepared = canvas(rgb, None)
    if prepared is None:
        return {"measurable": False, "reason": "image too small"}
    small, valid = prepared
    height, width = valid.shape
    x, y, w, h = box_pct
    yy, xx = np.mgrid[:height, :width]
    px, py = 100.0 * (xx + 0.5) / width, 100.0 * (yy + 0.5) / height
    inside = (px >= x) & (px < x + w) & (py >= y) & (py < y + h)
    ring = (px >= x - w / 2) & (px < x + 1.5 * w) & (py >= y - h / 2) & (py < y + 1.5 * h) & ~inside
    if inside.sum() < 64 or ring.sum() < 64:
        return {"measurable": False, "reason": "the subject box is too small or fills the frame"}
    luma, lab = _luma(small), rgb_to_lab(small * 255.0)
    return {
        "measurable": True, "box_pct": list(box_pct),
        "luma_delta": round(float(luma[inside].mean() - luma[ring].mean()), 4),
        "color_delta_e76": round(float(np.linalg.norm(lab[inside].mean(axis=0) - lab[ring].mean(axis=0))), 2),
    }


def _saturate(rgb: np.ndarray, saturation: float) -> np.ndarray:
    gray = (rgb @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
    return np.clip(gray + saturation * (rgb - gray), 0.0, 1.0)


def _fit_color(reference: np.ndarray, candidate: np.ndarray) -> tuple[np.ndarray, float]:
    """The curves plus one saturation, which curves per channel cannot express.

    Pixels that do not match (motion, new light) favour a grayer fit by themselves, so the saturation is kept
    only when it clears a good part of the error the curves leave. Hue rotation is not modelled.
    """
    step = max(1, len(reference) // 3000)
    ref, cand = reference[::step], candidate[::step]
    everything = np.ones(len(ref), dtype=bool)

    def miss(saturation: float) -> float:
        curves = _fit_grade(ref, _saturate(cand, 1.0 / saturation))
        return _color_error(_apply_grade(ref, curves, saturation), cand, everything)

    grid = np.geomspace(*_SATURATION, 11)
    at = int(np.argmin([miss(s) for s in grid]))
    low, high = grid[max(at - 1, 0)], grid[min(at + 1, len(grid) - 1)]
    for _ in range(8):
        a, b = low + 0.382 * (high - low), low + 0.618 * (high - low)
        low, high = (low, b) if miss(a) < miss(b) else (a, high)
    best = float(0.5 * (low + high))
    if miss(best) > (1.0 - _SATURATION_GAIN) * miss(1.0):
        best = 1.0
    return _fit_grade(reference, _saturate(candidate, 1.0 / best) if best != 1.0 else candidate), best


def _fit_grade(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """One rising curve per channel that gives A the tonal distribution of B; black and white stay put.

    A least-squares color transform scored a slightly lower error on real pairs, but it averaged snow and
    metal into gray and could turn white dark. Matching percentiles keeps contrast and never reverses tones.
    """
    share, nodes = np.linspace(0, 100, 65), np.linspace(0.0, 1.0, GRADE_NODES)
    curves = []
    for channel in range(3):
        x = np.concatenate([[0.0], np.percentile(reference[:, channel], share), [1.0]])
        y = np.concatenate([[0.0], np.percentile(candidate[:, channel], share), [1.0]])
        x, first = np.unique(np.round(x, 4), return_index=True)
        curves.append(np.interp(nodes, x, np.maximum.accumulate(y[first])))
    return np.stack(curves)


def _apply_grade(rgb: np.ndarray, grade: np.ndarray, saturation: float = 1.0) -> np.ndarray:
    nodes = np.linspace(0.0, 1.0, grade.shape[1])
    out = np.stack([np.interp(rgb[..., c], nodes, grade[c]) for c in range(3)], axis=-1)
    return (out if saturation == 1.0 else _saturate(out, saturation)).astype(np.float32)


def _color_error(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    return float(np.linalg.norm(rgb_to_lab(a * 255.0) - rgb_to_lab(b * 255.0), axis=-1)[valid].mean())


def decompose_change(
    reference_rgb: np.ndarray, candidate_rgb: np.ndarray, *, exclude_mask: np.ndarray | None = None
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Split the A to B change into one global grade, smooth light by area, and what is left.

    The grade is scored on blocks it was not fitted on. The light layer is read off B itself, so its figure
    says how much of the change *is* smooth light, not what a lamp placed by hand will achieve.
    """
    first, second = canvas(reference_rgb, exclude_mask), canvas(candidate_rgb, exclude_mask)
    if first is None or second is None or first[0].shape != second[0].shape:
        return {"measurable": False, "reason": "too small, or the two images have different shapes"}, None
    ref, valid = first
    cand = second[0]
    start = _color_error(ref, cand, valid)
    if start < 0.5:
        return {"measurable": False, "reason": "the two images are practically the same", "change_e76": round(start, 3)}, None

    yy, xx = np.mgrid[: valid.shape[0], : valid.shape[1]]
    fold = (yy // 32 + xx // 32) % 2 == 0
    held_out = np.empty_like(ref)
    for side in (fold, ~fold):
        train = valid & side
        if train.sum() < 500:
            return {"measurable": False, "reason": "too few pixels outside the excluded areas"}, None
        held_out[~side] = _apply_grade(ref[~side], *_fit_color(ref[train], cand[train]))
    grade, saturation = _fit_color(ref[valid], cand[valid])
    graded = _apply_grade(ref, grade, saturation)

    sigma = _LIGHT_SIGMA * min(valid.shape)
    offset = 0.02

    def relight(picture: np.ndarray) -> np.ndarray:
        light = np.log2((_smooth(_luma(cand), valid, sigma) + offset) / (_smooth(_luma(picture), valid, sigma) + offset))
        return np.clip((picture + offset) * np.exp2(light)[..., None] - offset, 0.0, 1.0)

    relit = relight(held_out)
    after_grade, after_light = _color_error(held_out, cand, valid), _color_error(relit, cand, valid)

    ref_luma, cand_luma = _luma(ref), _luma(cand)
    lab_ref, lab_cand = rgb_to_lab(ref * 255.0), rgb_to_lab(cand * 255.0)
    total = np.log2((_smooth(linear_luminance(cand), valid, sigma) + _FLOOR) / (_smooth(linear_luminance(ref), valid, sigma) + _FLOOR))
    bands_ref, bands_cand = _bands(ref_luma, valid), _bands(cand_luma, valid)
    result = {
        "measurable": True,
        "change_e76": round(start, 3),
        "after_grade_e76": round(after_grade, 3),
        "after_light_e76": round(after_light, 3),
        "grade_saturation": round(saturation, 3),
        "grade_share_pct": round(100.0 * max(0.0, start - after_grade) / start, 1),
        "light_share_pct": round(100.0 * max(0.0, min(after_grade, start) - after_light) / start, 1),
        "remaining_share_pct": round(100.0 * min(1.0, after_light / start), 1),
        "tones": {
            name: {k: round(float(v), 2) for k, v in zip(("lightness", "green_red", "blue_yellow"),
                                                         (lab_cand[m] - lab_ref[m]).mean(axis=0))}
            for name, m in zip(TONES, tone_masks(ref_luma, valid))
        },
        "zone_stops": _zone(total, valid),
        "contrast_ratio": {k: round(bands_cand[k] / max(bands_ref[k], 1e-4), 3) for k in BANDS},
    }
    return result, {"reference": ref, "graded": graded, "relit": relight(graded), "candidate": cand, "grade": grade, "saturation": saturation, "valid": valid}


def build_lut(layers: dict[str, np.ndarray]) -> np.ndarray:
    """The grade as an RGB cube, blue slowest."""
    axis = np.linspace(0.0, 1.0, GRADE_NODES)
    blue, green, red = np.meshgrid(axis, axis, axis, indexing="ij")
    return _apply_grade(np.stack([red, green, blue], axis=-1), layers["grade"], float(layers["saturation"]))


def apply_lut(rgb: np.ndarray, cube: np.ndarray) -> np.ndarray:
    """Trilinear lookup of ``rgb`` (0..1), the way an engine or a post-process tool reads the file."""
    size = cube.shape[0]
    place = np.clip(rgb, 0.0, 1.0) * (size - 1)
    base = np.minimum(place.astype(np.int64), size - 2)
    part = place - base
    out = np.zeros(rgb.shape, dtype=np.float64)
    for corner in range(8):
        bits = np.array([corner & 1, corner >> 1 & 1, corner >> 2 & 1])
        weight = np.where(bits, part, 1.0 - part).prod(axis=-1)
        node = base + bits
        out += weight[..., None] * cube[node[..., 2], node[..., 1], node[..., 0]]
    return out


def cube_text(cube: np.ndarray, title: str) -> str:
    """The cube in the plain-text .cube layout (red changes fastest)."""
    lines = [
        "# Color grade fitted by VIA between two captures of one scene, on encoded sRGB (SDR) pixels.",
        "# It holds no light, shadow or texture change. Check it on other scenes before using it there.",
        f'TITLE "{title}"', f"LUT_3D_SIZE {cube.shape[0]}", "DOMAIN_MIN 0.0 0.0 0.0", "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    lines += [" ".join(f"{v:.6f}" for v in node) for node in np.clip(cube, 0.0, 1.0).reshape(-1, 3)]
    return "\n".join(lines) + "\n"
