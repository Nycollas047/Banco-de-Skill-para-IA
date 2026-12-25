"""Named regions supplied by the user (polygon, rectangle or mask image) and figure/ground measures.

VIA does not recognise objects. A region called "player" is measured as the pixels the annotation marks,
whether or not a player is there.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers import dilate_3x3
from via.core import DEFAULT_MAX_MEGAPIXELS, ValidationError

MAX_REGIONS = 32
MAX_POINTS = 1000
_MAX_JSON_BYTES = 2_000_000
_NAME_LIMIT = 40
# Local luma step across a region boundary below which the outline is counted as weak.
WEAK_BOUNDARY_STEP = 0.05
_BOUNDARY_REACH = 2


def _invalid(message: str, **details: Any) -> ValidationError:
    return ValidationError("invalid_regions", message, details or None)


def _percent_points(value: Any, name: str) -> list[tuple[float, float]]:
    try:
        points = [(float(x), float(y)) for x, y in value]
    except (TypeError, ValueError):
        raise _invalid(f"Region {name!r}: polygon must be a list of [x, y] pairs.") from None
    if not 3 <= len(points) <= MAX_POINTS:
        raise _invalid(f"Region {name!r}: polygon needs 3 to {MAX_POINTS} points.")
    if not all(0.0 <= v <= 100.0 for point in points for v in point):
        raise _invalid(f"Region {name!r}: coordinates are percentages from 0 to 100.")
    return points


def load_regions(path: Path) -> list[dict[str, Any]]:
    """Read and validate a regions file. Mask paths must stay inside the folder of that file."""
    try:
        if path.stat().st_size > _MAX_JSON_BYTES:
            raise _invalid("Regions file is larger than 2 MB.")
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise _invalid(f"Cannot read regions file {path}: {exc}") from None
    items = data.get("regions") if isinstance(data, dict) else None
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_REGIONS:
        raise _invalid(f'Expected {{"regions": [...]}} with 1 to {MAX_REGIONS} entries.')

    base = path.resolve().parent
    specs: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            raise _invalid("Each region must be an object.")
        name = item.get("name")
        if not isinstance(name, str) or not 0 < len(name) <= _NAME_LIMIT or not name.isprintable():
            raise _invalid(f"Each region needs a printable name of up to {_NAME_LIMIT} characters.")
        if any(spec["name"] == name for spec in specs):
            raise _invalid(f"Region name {name!r} is used twice.")
        shapes = [key for key in ("polygon", "rect", "mask") if key in item]
        if len(shapes) != 1:
            raise _invalid(f"Region {name!r} needs exactly one of polygon, rect or mask.")
        role = item.get("role", "measure")
        if role not in ("measure", "exclude"):
            raise _invalid(f"Region {name!r}: role must be 'measure' or 'exclude'.")
        spec: dict[str, Any] = {"name": name, "role": role, "shape": shapes[0]}
        label = item.get("entity")
        if label is not None:
            if not isinstance(label, str) or len(label) > _NAME_LIMIT or not label.isprintable():
                raise _invalid(f"Region {name!r}: entity must be a short text.")
            spec["entity"] = label

        value = item[shapes[0]]
        if shapes[0] == "polygon":
            spec["polygon"] = _percent_points(value, name)
        elif shapes[0] == "rect":
            try:
                x, y, w, h = (float(v) for v in value)
            except (TypeError, ValueError):
                raise _invalid(f"Region {name!r}: rect must be [x, y, width, height] in percent.") from None
            if not (0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 100.001 and y + h <= 100.001):
                raise _invalid(f"Region {name!r}: rect must stay inside 0..100 percent.")
            spec["polygon"] = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            spec["rect"] = (x, y, w, h)
        else:
            if not isinstance(value, str):
                raise _invalid(f"Region {name!r}: mask must be a file name.")
            mask_path = (base / value).resolve()
            if not mask_path.is_relative_to(base) or not mask_path.is_file():
                raise _invalid(f"Region {name!r}: mask must be a file inside the folder of the regions file.")
            spec["mask_path"] = mask_path
        specs.append(spec)
    return specs


def _box_sum(values: np.ndarray, radius: int) -> np.ndarray:
    """Sum over the (2r+1) square around each pixel, clipped at the borders."""
    h, w = values.shape
    table = np.zeros((h + 1, w + 1), dtype=np.float64)
    table[1:, 1:] = values.cumsum(axis=0, dtype=np.float64).cumsum(axis=1)
    y0, y1 = np.clip(np.arange(h) - radius, 0, h), np.clip(np.arange(h) + radius + 1, 0, h)
    x0, x1 = np.clip(np.arange(w) - radius, 0, w), np.clip(np.arange(w) + radius + 1, 0, w)
    return table[y1][:, x1] - table[y0][:, x1] - table[y1][:, x0] + table[y0][:, x0]


def rasterize(spec: dict[str, Any], size: tuple[int, int]) -> np.ndarray:
    """Boolean mask of one region on a ``(width, height)`` canvas."""
    width, height = size
    if "mask_path" in spec:
        with Image.open(spec["mask_path"]) as image:
            mw, mh = image.size
            if mw * mh > DEFAULT_MAX_MEGAPIXELS * 1e6:
                raise _invalid(f"Region {spec['name']!r}: mask is larger than {DEFAULT_MAX_MEGAPIXELS:g} MP.")
            if abs((mw / mh) / (width / height) - 1.0) > 0.02:
                raise _invalid(
                    f"Region {spec['name']!r}: mask {mw}x{mh} does not have the aspect ratio of the "
                    f"analyzed image {width}x{height}."
                )
            data = image.convert("L").resize(size, Image.Resampling.NEAREST)
        return np.asarray(data) > 127
    if "rect" in spec:
        x, y, w, h = spec["rect"]
        mask = np.zeros((height, width), dtype=bool)
        mask[round(y * height / 100) : round((y + h) * height / 100), round(x * width / 100) : round((x + w) * width / 100)] = True
        return mask
    canvas = Image.new("1", size, 0)
    points = [(x / 100.0 * width - 0.5, y / 100.0 * height - 0.5) for x, y in spec["polygon"]]
    ImageDraw.Draw(canvas).polygon(points, fill=1)
    return np.asarray(canvas, dtype=bool)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB values in 0..255, shape (..., 3)."""
    v = rgb.astype(np.float64) / 255.0
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    matrix = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = linear @ matrix.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def _mean_lab(pixels: np.ndarray) -> np.ndarray:
    step = max(1, len(pixels) // 50_000)
    return rgb_to_lab(pixels[::step]).mean(axis=0)


def _boundary(luma: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> tuple[float | None, float | None]:
    """Median local luma step across the outline, and the share of the outline where it is weak."""
    outer = ~mask & valid
    near_outer, near_mask = outer, mask
    for _ in range(_BOUNDARY_REACH):
        near_outer, near_mask = dilate_3x3(near_outer), dilate_3x3(near_mask)
    inner_band, outer_band = mask & valid & near_outer, outer & near_mask
    if not inner_band.any() or not outer_band.any():
        return None, None
    reach = _BOUNDARY_REACH + 1
    inside_n = _box_sum(inner_band.astype(np.float64), reach)
    outside_n = _box_sum(outer_band.astype(np.float64), reach)
    usable = inner_band & (inside_n > 0) & (outside_n > 0)
    if not usable.any():
        return None, None
    inside_mean = _box_sum(np.where(inner_band, luma, 0.0), reach)[usable] / inside_n[usable]
    outside_mean = _box_sum(np.where(outer_band, luma, 0.0), reach)[usable] / outside_n[usable]
    steps = np.abs(inside_mean - outside_mean)
    return round(float(np.median(steps)), 4), round(float(100.0 * (steps < WEAK_BOUNDARY_STEP).mean()), 2)


def measure_region(rgb: np.ndarray, luma: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    """Appearance of one region and its contrast with a band of pixels just around it."""
    inside = mask & valid
    count = int(inside.sum())
    result: dict[str, Any] = {"area_pct": round(100.0 * count / mask.size, 3), "measurable": count >= 16}
    if not result["measurable"]:
        result["reason"] = "Fewer than 16 usable pixels."
        return result

    values, pixels = luma[inside], rgb[inside]
    peak, low = pixels.max(axis=1).astype(np.float32), pixels.min(axis=1).astype(np.float32)
    saturation = np.divide(peak - low, peak, out=np.zeros_like(peak), where=peak > 0)
    p05, p95 = np.percentile(values, [5, 95])
    result.update(
        luma_mean=round(float(values.mean()), 4),
        luma_p05=round(float(p05), 4),
        luma_p95=round(float(p95), 4),
        contrast_p95_p05=round(float(p95 - p05), 4),
        saturation_mean=round(float(saturation.mean()), 4),
        mean_rgb=[round(float(v), 1) for v in pixels.mean(axis=0)],
        clipped_shadows_pct=round(float(100.0 * (values <= 2 / 255).mean()), 3),
        clipped_highlights_pct=round(float(100.0 * (values >= 253 / 255).mean()), 3),
    )
    gy, gx = np.gradient(luma.astype(np.float32))
    core = inside & ~dilate_3x3(dilate_3x3(~mask))
    result["detail_gradient_mean"] = round(float(np.hypot(gx, gy)[core].mean()), 5) if core.sum() >= 16 else None

    # Surround: a band as wide as a small fraction of the region, just outside it.
    radius = int(np.clip(round(np.sqrt(count) * 0.15), 4, 40))
    ring = (_box_sum(mask.astype(np.float64), radius) > 0) & ~mask & valid
    if ring.sum() >= 16:
        result["surround"] = {
            "width_px": radius,
            "luma_delta": round(float(values.mean() - luma[ring].mean()), 4),
            "color_delta_e76": round(float(np.linalg.norm(_mean_lab(pixels) - _mean_lab(rgb[ring]))), 2),
        }
    else:
        result["surround"] = None
    step, weak = _boundary(luma, mask, valid)
    result["boundary_step_median"] = step
    result["weak_boundary_pct"] = weak
    return result


def compare_region(
    reference: tuple[np.ndarray, np.ndarray],
    candidate: tuple[np.ndarray, np.ndarray],
    mask: np.ndarray,
    valid: np.ndarray,
    *,
    per_pixel: bool,
) -> dict[str, Any]:
    """Change inside one region. Pixel differences only when the pair is comparable pixel by pixel."""
    inside = mask & valid
    if inside.sum() < 16:
        return {"measurable": False}
    (ref_rgb, ref_luma), (cand_rgb, cand_luma) = reference, candidate
    change: dict[str, Any] = {
        "measurable": True,
        "luma_mean_delta": round(float(cand_luma[inside].mean() - ref_luma[inside].mean()), 4),
        "color_delta_e76": round(float(np.linalg.norm(_mean_lab(cand_rgb[inside]) - _mean_lab(ref_rgb[inside]))), 2),
        "mae_0_255": None,
        "changed_over_5pct": None,
    }
    if per_pixel:
        diff = np.abs(cand_rgb[inside].astype(np.float32) - ref_rgb[inside].astype(np.float32))
        change["mae_0_255"] = round(float(diff.mean()), 3)
        change["changed_over_5pct"] = round(float(100.0 * (diff.mean(axis=1) > 12.75).mean()), 3)
    return change
