"""Project questions that a whole-frame metric does not answer.

Image tools (``contact``, ``match``, ``detail``, ``flip``) measure pixels where the caller points.
``depth`` reads a depth map exported from the game. Planning tools (``lod``, ``shadow``, ``ao``, ``rays``,
``budget``) do arithmetic on numbers the caller supplies; they measure nothing. Every result says which
of the two it is, and an unreadable case is ``unknown``, never "no problem".
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.core import ValidationError, ensure_not_input, protected_inputs, to_luma

MEASURED, CALCULATED = "measured_from_pixels", "calculated_from_your_numbers"


def _rgb(path: str) -> np.ndarray:
    from via.core import load_and_prepare_image

    return np.asarray(load_and_prepare_image(Path(path))[0].convert("RGB"))


def _numbers(text: str, count: int | None = None) -> list[float]:
    try:
        values = [float(v) for v in text.replace("x", ",").split(",")]
    except ValueError as exc:
        raise ValidationError("bad_numbers", f"Expected numbers separated by commas, got '{text}'.") from exc
    if (count is not None and len(values) != count) or not all(math.isfinite(v) for v in values):
        raise ValidationError("bad_numbers", f"Expected {count} finite numbers, got '{text}'.")
    return values


def _positive(**values: float) -> None:
    for name, value in values.items():
        if not (math.isfinite(value) and value > 0):
            raise ValidationError("bad_value", f"{name} must be above zero, got {value}.")


# -- where the picture does not use the shading it pays for ----------------------------------------

_RATES = (("2x2", 2, 2), ("2x1", 1, 2), ("1x2", 2, 1))                     # name, rows and columns that share one shade
_TOLERANCE = {"strict": 0.05, "balanced": 0.10}


def shading(rgb: np.ndarray, level: str, out: str | None, preview: str | None, tile: int = 16) -> dict[str, Any]:
    """Which 16x16 tiles would look the same if each shade covered 2 or 4 pixels.

    The idea is the published one behind content adaptive shading (Yang et al., I3D 2019; Intel VALAR): compare the loss
    with the brightness around it. Here the coarse version is simulated on the finished picture and the loss is measured.
    """
    height, width = (n // tile * tile for n in rgb.shape[:2])
    if height < tile * 4 or width < tile * 4:
        raise ValidationError("too_small", "--image must be at least 64 px on each side.")
    code = rgb[:height, :width].astype(np.float32) / 255
    light = np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4)
    weights = np.array((0.2126, 0.7152, 0.0722), np.float32)

    def tiles(a: np.ndarray) -> np.ndarray:
        return a.reshape(height // tile, tile, width // tile, tile).mean((1, 3))

    around = tiles(light @ weights) + 0.02                                 # 0.02: light of the room and eye on a dark area
    rate = np.zeros(around.shape, int)
    coarse = {}
    for index, (_, rows, cols) in enumerate(_RATES, 1):
        small = light.reshape(height // rows, rows, width // cols, cols, 3).mean((1, 3))
        coarse[index] = small.repeat(rows, 0).repeat(cols, 1)
        loss = np.sqrt(tiles(((coarse[index] - light) ** 2) @ weights)) / around
        rate[(rate == 0) & (loss < _TOLERANCE[level])] = index
    share = {name: round(float((rate == i).mean() * 100), 1) for i, (name, *_rest) in enumerate(_RATES, 1)}
    work = np.array([1.0, *(1 / (r * c) for _n, r, c in _RATES)])[rate]
    full = rate.repeat(tile, 0).repeat(tile, 1)
    if out:
        colors = np.array(((200, 60, 50), (60, 110, 220), (90, 190, 120), (90, 190, 120)), np.float32)
        grey = (code @ weights)[..., None] * 255
        _save(np.clip(grey * 0.55 + colors[full] * 0.45, 0, 255).astype(np.uint8), out)
    if preview:
        mixed = light.copy()
        for index, image in coarse.items():
            mixed[full == index] = image[full == index]
        back = np.where(mixed <= 0.0031308, mixed * 12.92, 1.055 * mixed ** (1 / 2.4) - 0.055)
        _save(np.clip(back * 255 + 0.5, 0, 255).astype(np.uint8), preview)
    return {
        "kind": MEASURED, "state": "measured", "level": level, "tiles_pct": {"1x1": round(float((rate == 0).mean() * 100), 1), **share},
        "pixel_shading_not_needed_pct": round(float((1 - work.mean()) * 100), 1),
        "spare_work_at": _grid_top(1 - work), "map": out, "preview": preview,
        "map_colors": "red: keep full rate; green: half; blue: a quarter",
        "reads_as": "Upper bound of pixel shading that this picture does not show. It is not a frame time: geometry, shadows, "
                    "ray tracing, CPU and passes that already run at low resolution gain nothing.",
        "cannot_say": ["milliseconds or FPS", "what each pass costs", "how it looks in motion",
                       "the real detail of a compressed, upscaled or motion-blurred capture, which looks cheaper than the game is"],
        "next": "Look at --preview against the original at full size, then measure the pass with GPU timestamps before and after.",
    }


# -- contact shadow ---------------------------------------------------------------------------------


def contact(luma: np.ndarray, x_pct: float, y_pct: float, width_pct: float) -> dict[str, Any]:
    """Is there a dark patch of ground joined to the feet, in any direction the light may throw it?"""
    height, width = luma.shape
    if not (0 <= x_pct <= 100 and 0 <= y_pct <= 100):
        raise ValidationError("bad_value", "--feet takes two percentages from 0 to 100.")
    _positive(width=width_pct)
    cx, cy, w = x_pct / 100 * width, y_pct / 100 * height, width_pct / 100 * width
    out: dict[str, Any] = {"kind": MEASURED, "state": "unknown", "patch_vs_ground": None, "ground_variation": None}
    if w < 12:
        return {**out, "reason": "the character is under 12 px wide here; use a larger capture"}
    step, half, rows = 0.2, 12, 6
    grid = np.full((rows, 2 * half + 1), np.nan)
    for j in range(rows):
        for i in range(2 * half + 1):
            x0, y0 = cx + ((i - half) * step - step / 2) * w, cy + (0.04 + j * step) * w
            block = luma[max(0, round(y0)) : max(0, min(height, round(y0 + step * w))), max(0, round(x0)) : max(0, min(width, round(x0 + step * w)))]
            if block.size >= 6 and 0 <= x0 and x0 + step * w <= width and y0 + step * w <= height:
                grid[j, i] = float(np.mean(block))
    seen = np.isfinite(grid)
    if seen.sum() < 60:
        return {**out, "reason": "not enough ground around the feet inside the picture"}
    ground = float(np.percentile(grid[seen], 65))
    if ground < 0.04:
        return {**out, "reason": "the ground is almost black, so a shadow could not show"}
    dark = seen & (np.nan_to_num(grid, nan=9.0) < 0.87 * ground)
    joined = np.zeros_like(dark)
    joined[:2, half - 3 : half + 4] = dark[:2, half - 3 : half + 4]
    for _ in range(40):
        p = np.pad(joined, 1)
        grown = dark & (p[1:-1, 1:-1] | p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:])
        if np.array_equal(grown, joined):
            break
        joined = grown
    rest = grid[seen & ~joined]
    variation = float(np.percentile(rest, 85) - np.percentile(rest, 15)) / ground if rest.size >= 20 else 1.0
    share = float(joined.sum() / seen.sum())
    out["ground_variation"] = round(variation, 3)
    if joined.sum() >= 4 and share <= 0.40:
        level = float(np.median(grid[joined])) / ground
        out["patch_vs_ground"] = round(level, 3)
        js, is_ = np.nonzero(joined)
        out["patch_offset_in_character_widths"] = [round(float((is_ - half).mean() * step), 2), round(float((js.mean() + 0.5) * step), 2)]
        if 1.0 - level > max(0.15, 0.85 * variation):
            out["state"] = "darker_at_the_feet"
            out["reads_as"] = "A dark patch joins the feet. A shadow does this; so do paint, a hole or another object."
            return out
        return {**out, "reason": "the dark patch is no stronger than the marks already on this ground"}
    if share > 0.40:
        return {**out, "reason": "most of the area is dark: the feet are inside a larger shadow, or next to a dark object"}
    if joined.any() or variation > 0.15:
        return {**out, "reason": "no patch was found, but this ground varies too much to rule one out"}
    out["state"] = "no_darkening"
    out["reads_as"] = "No dark patch over about 15% joins the feet. A fainter one can exist: with video, use the ground tool."
    return out


# -- what moved over a still background -------------------------------------------------------------


def ground(video: str, start: float, seconds: float, at: float, probes: str | None, out: str | None) -> dict[str, Any]:
    """Rebuild the background from a still-camera clip and show how much darker one frame is than it."""
    import shutil
    import subprocess

    if not shutil.which("ffmpeg"):
        raise ValidationError("ffmpeg_missing", "This tool needs ffmpeg.")
    _positive(seconds=seconds)
    if seconds > 10 or start < 0 or not start <= at < start + seconds:
        raise ValidationError("bad_value", "Use up to 10 seconds, with --at inside the clip.")
    if not Path(video).is_file():
        raise ValidationError("cannot_read", f"No such file: {video}")
    size = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(Path(video).resolve()), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"], capture_output=True)
    if not size.stdout:
        raise ValidationError("cannot_read", "The clip could not be decoded.")
    import io

    first = Image.open(io.BytesIO(size.stdout)).convert("RGB")
    width, height = first.size
    if width * height > 2_100_000:
        raise ValidationError("too_large", "Use a clip up to 1080p.")
    fps = 8
    raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", str(Path(video).resolve()), "-vf", f"fps={fps}",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8)
    frames = frames[: frames.size // (width * height) * width * height].reshape(-1, height, width)
    result: dict[str, Any] = {"kind": MEASURED, "state": "unknown", "frames": int(len(frames))}
    if len(frames) < 6:
        return {**result, "reason": "fewer than 6 frames were decoded"}
    middle = np.median(frames, axis=0).astype(np.float32)
    changed = [float((np.abs(f.astype(np.float32) - middle) > 12).mean()) for f in frames]
    result["changed_area_pct"] = round(100 * float(np.median(changed)), 2)
    if np.median(changed) > 0.15 or max(changed) > 0.40:
        return {**result, "reason": "the camera moves, the scene cuts or most of the picture changes; pick a still stretch"}
    index = min(len(frames) - 1, int(round((at - start) * fps)))
    ratio = frames[index].astype(np.float32) / np.maximum(middle, 12)
    result["state"] = "measured"
    if probes:
        rows = []
        for pair in probes.split(";"):
            x, y = _numbers(pair, 2)
            px, py, r = int(x / 100 * width), int(y / 100 * height), max(2, width // 320)
            patch = ratio[max(0, py - r) : py + r + 1, max(0, px - r) : px + r + 1]
            if patch.size:
                rows.append({"x_pct": x, "y_pct": y, "brightness_vs_empty_ground": round(float(np.median(patch)), 3)})
        result["probes"] = rows
    if out:
        result["map"] = _save((np.clip((ratio - 0.5) / 0.7, 0, 1) * 255).astype(np.uint8), out)
        result["map_key"] = "mid gray = unchanged ground, darker = shaded, lighter = brighter or the character itself"
    result["reads_as"] = ("Brightness of this frame over the empty ground. It works only where the character moved away during the clip: "
                          "one that stands still becomes part of the background.")
    return result


# -- character against surroundings -----------------------------------------------------------------


def match(rgb: np.ndarray, polygon: list[float]) -> dict[str, Any]:
    """How the finish of a drawn-around character differs from the band around it."""
    from via.analyzers.detail_scale import _smooth

    if len(polygon) < 6 or len(polygon) % 2:
        raise ValidationError("bad_polygon", "--polygon takes at least three x,y pairs in percent.")
    height, width = rgb.shape[:2]
    points = [(polygon[i] / 100 * width, polygon[i + 1] / 100 * height) for i in range(0, len(polygon), 2)]
    mask_image = Image.new("L", (width, height))
    ImageDraw.Draw(mask_image).polygon(points, fill=255)
    inside = np.asarray(mask_image) > 0
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    margin = 0.6 * max(max(xs) - min(xs), max(ys) - min(ys))
    band = np.zeros_like(inside)
    band[max(0, int(min(ys) - margin)) : int(max(ys) + margin), max(0, int(min(xs) - margin)) : int(max(xs) + margin)] = True
    # Keep the outline out of both sides: its step is not finish.
    edge = _smooth(inside.astype(np.float32), 3)
    inner, outer = inside & (edge > 0.999), band & (edge < 0.001)
    if inner.sum() < 400 or outer.sum() < 400:
        return {"kind": MEASURED, "state": "unknown", "reason": "the character or the area around it is too small"}
    luma = to_luma(rgb)
    near = _smooth(luma, 1)
    fine, medium = np.abs(luma - near), np.abs(near - _smooth(near, 5))
    top, low = rgb.max(axis=2).astype(np.float32), rgb.min(axis=2).astype(np.float32)
    saturation = np.where(top > 12, (top - low) / np.maximum(top, 1), 0)

    def read(area: np.ndarray) -> dict[str, float]:
        values = luma[area]
        color = rgb[area].astype(np.float32).mean(axis=0)
        return {
            "brightness": float(np.median(values)), "black_level": float(np.percentile(values, 3)),
            "white_level": float(np.percentile(values, 97)), "saturation": float(saturation[area].mean()),
            "warmth": float((color[0] - color[2]) / max(1.0, color.mean())),
            "crispness": float(fine[area].mean() / max(1e-4, medium[area].mean())),
        }

    a, b = read(inner), read(outer)
    return {
        "kind": MEASURED, "state": "measured",
        "character": {k: round(v, 3) for k, v in a.items()}, "surroundings": {k: round(v, 3) for k, v in b.items()},
        "difference": {k: round(a[k] - b[k], 3) for k in a},
        "reads_as": ("Differences of finish. The object's own colour is mixed in, so a red character reads warm under blue light. "
                     "Some difference is needed for the character to be seen: contrast helps finding it, not belonging."),
        "check_first": ["black_level", "crispness", "saturation"],
    }


# -- pairs ------------------------------------------------------------------------------------------


def _pair(a: str, b: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    from via.analyzers.comparability import assess_comparability

    first, second = _rgb(a), _rgb(b)
    if first.shape != second.shape:
        raise ValidationError("size_mismatch", f"Sizes differ: {first.shape[1]}x{first.shape[0]} and {second.shape[1]}x{second.shape[0]}.")
    return first, second, assess_comparability(to_luma(first), to_luma(second), None)


def _grid_top(values: np.ndarray, cols: int = 8, rows: int = 6, count: int = 5) -> list[dict[str, Any]]:
    height, width = values.shape
    cells = []
    for r in range(rows):
        for c in range(cols):
            cell = values[r * height // rows : (r + 1) * height // rows, c * width // cols : (c + 1) * width // cols]
            cells.append((float(np.nanmean(cell)) if np.isfinite(cell).any() else 0.0, c, r))
    cells.sort(reverse=True)
    return [{"x_pct": round(100 * c / cols, 1), "y_pct": round(100 * r / rows, 1), "mean": round(v, 4)} for v, c, r in cells[:count] if v > 0]


def _save(array: np.ndarray, target: str | None) -> str | None:
    if not target:
        return None
    path = ensure_not_input(Path(target))
    Image.fromarray(array).save(path)
    return str(path)


def detail(a: str, b: str, out: str | None) -> dict[str, Any]:
    """Where fine detail was lost or gained, with brightness cancelled out."""
    from via.analyzers.detail_scale import TILE_PX, compare_detail, direction

    first, second, pair = _pair(a, b)
    if pair["verdict"] != "comparable":
        return {"kind": MEASURED, "state": "unknown", "reason": f"the pair is {pair['verdict']}", "notes": pair["reasons"]}
    luma = to_luma(second)
    result, ratio = compare_detail(to_luma(first), luma)
    answer = {"kind": MEASURED, "state": direction(result), **result}
    if ratio is not None and out:
        base = np.repeat((luma * 150 + 50).astype(np.uint8)[..., None], 3, axis=2)
        for r, c in zip(*np.nonzero(np.isfinite(ratio))):
            value = ratio[r, c]
            colour = (220, 40, 40) if value < 0.8 else (40, 110, 240) if value > 1.25 else None
            if colour:
                tile = base[r * TILE_PX : (r + 1) * TILE_PX, c * TILE_PX : (c + 1) * TILE_PX]
                tile[:] = (0.45 * tile + 0.55 * np.array(colour)).astype(np.uint8)
        answer["map"] = _save(base, out)
        answer["map_key"] = "red = fine detail lost, blue = fine variation gained, gray = kept or not readable"
    return answer


def flip(a: str, b: str, out: str | None, ppd: float | None) -> dict[str, Any]:
    """NVIDIA FLIP: where a person alternating the two pictures would notice a change."""
    first, second, pair = _pair(a, b)
    try:
        import flip_evaluator
    except ImportError as exc:
        raise ValidationError("flip_missing", "FLIP is optional. Install it with: pip install flip-evaluator") from exc
    images = [(x.astype(np.float32) / 255.0) for x in (first, second)]
    parameters = {"ppd": ppd} if ppd else {}
    errors, mean, used = flip_evaluator.evaluate(images[0], images[1], "LDR", applyMagma=False, parameters=parameters)
    errors = np.asarray(errors, dtype=np.float32).reshape(first.shape[0], first.shape[1], -1)[..., 0]
    answer = {
        "kind": MEASURED, "state": "measured", "mean": round(float(mean), 4),
        "p95": round(float(np.percentile(errors, 95)), 4), "max": round(float(errors.max()), 4),
        "area_above_0_1_pct": round(100 * float((errors > 0.1).mean()), 2),
        "where": _grid_top(errors), "pixels_per_degree": round(float(used.get("ppd", ppd or 67.0)), 1),
        "pair": pair["verdict"],
        "reads_as": "How visible the change is and where. It never says which picture is better.",
    }
    if pair["verdict"] != "comparable":
        answer["warning"] = "The camera or content moved: most of this difference is misplacement, not a visual change."
    if out:
        t = np.clip(errors, 0, 1)
        heat = np.stack([np.clip(t * 3, 0, 1), np.clip(t * 3 - 1, 0, 1), np.clip(t * 3 - 2, 0, 1)], axis=-1)
        answer["map"] = _save((heat * 255).astype(np.uint8), out)
        answer["map_key"] = "black = no visible change, red to white = more visible"
    return answer


# -- depth map --------------------------------------------------------------------------------------


def _load_depth(path: str) -> np.ndarray:
    if path.lower().endswith(".npy"):
        values = np.load(path, allow_pickle=False)
    else:
        values = np.asarray(Image.open(path))
    if values.ndim == 3:
        values = values[..., 0]
    if values.ndim != 2:
        raise ValidationError("bad_depth", "A depth map must be a single channel picture or a 2D .npy array.")
    if values.dtype == np.uint8:
        raise ValidationError("bad_depth", "8-bit depth has only 256 steps, too few to tell touching from floating. Export 16-bit PNG or .npy.")
    scale = np.iinfo(values.dtype).max if values.dtype.kind in "ui" else 1
    if values.dtype == np.int32 and values.max() <= 65535:
        scale = 65535  # Pillow opens a 16-bit PNG as int32
    return values.astype(np.float64) / scale


def depth(path: str, x_pct: float, y_pct: float, width_pct: float, near: float, far: float, layout: str) -> dict[str, Any]:
    """Distance of the feet against the ground right below them, in scene units."""
    _positive(near=near, far=far, width=width_pct)
    if not near < far:
        raise ValidationError("bad_value", "--near must be smaller than --far.")
    raw = _load_depth(path)
    if layout == "reversed":
        z = near * far / np.maximum(near + raw * (far - near), 1e-12)
    elif layout == "standard":
        z = near * far / np.maximum(far - raw * (far - near), 1e-12)
    else:
        z = near + raw * (far - near)
    # NaN or infinity means "no depth here"; the reversed formula would turn infinity into a plausible zero.
    z[~np.isfinite(raw)] = np.nan
    height, width = z.shape
    cx, cy, w = x_pct / 100 * width, y_pct / 100 * height, width_pct / 100 * width
    x0, x1 = max(0, int(cx - 0.25 * w)), min(width, int(cx + 0.25 * w) + 1)
    row = int(round(cy))
    feet = z[max(0, row - max(2, int(0.08 * w))) : max(1, row - 1), x0:x1]
    ground = z[min(height, row + 2) : min(height, row + 2 + max(4, int(0.25 * w))), x0:x1]
    out: dict[str, Any] = {"kind": "measured_from_depth", "state": "unknown", "assumed": {"near": near, "far": far, "layout": layout}}
    if feet.size < 4 or ground.shape[0] < 4:
        return {**out, "reason": "the feet are too close to the border of the map"}
    rows = np.arange(ground.shape[0]) + row + 2
    usable = np.isfinite(ground).sum(axis=1) * 2 >= ground.shape[1]
    if np.isfinite(feet).sum() * 2 < feet.size or usable.sum() < 4:
        return {**out, "reason": "too many invalid depth values (NaN or infinity) at the feet or on the ground below them"}
    ignored = int((~np.isfinite(feet)).sum() + (~np.isfinite(ground)).sum())
    if ignored:
        out["invalid_samples_ignored"] = ignored
    feet, ground, rows = feet[np.isfinite(feet)], ground[usable], rows[usable]
    near_raw = raw[row + 2 : row + 12, x0:x1]
    if float(np.nanmax(ground) - np.nanmin(ground)) <= 1e-6 * float(np.nanmean(ground)) or float(np.median(near_raw[np.isfinite(near_raw)])) in (0.0, 1.0):
        return {**out, "state": "no_ground_depth",
                "reads_as": "The ground has no depth of its own (a flat or empty value). A painted background does this: shadows, "
                            "occlusion and ambient occlusion computed from depth cannot work there."}
    # On a flat floor 1/z is linear in screen y, so fit that and extend it up to the feet.
    inverse = np.nanmedian(1.0 / ground, axis=1)
    slope, base = np.polyfit(rows, inverse, 1)
    residual = float(np.std(inverse - (slope * rows + base)))
    at_feet = slope * row + base
    if at_feet <= 0:
        return {**out, "reason": "the ground below the feet is not a flat surface"}
    ground_z, feet_z = 1.0 / at_feet, float(np.median(feet))
    gap = ground_z - feet_z
    tolerance = max(0.02 * ground_z, 3.0 * residual * ground_z * ground_z)
    out.update(feet_distance=round(feet_z, 4), ground_distance_at_feet=round(ground_z, 4), gap=round(gap, 4), tolerance=round(tolerance, 4))
    if abs(gap) <= tolerance:
        out["state"] = "touching"
        out["reads_as"] = "Feet and ground are at the same distance. If the picture still looks wrong, the cause is light, shadow or finish, not position."
    elif gap > 0:
        out["state"] = "feet_nearer_than_ground"
        out["reads_as"] = "The feet are in front of the ground they seem to stand on: floating, a wrong depth offset, or a body part that sticks out."
    else:
        out["state"] = "feet_behind_ground"
        out["reads_as"] = "The feet are farther than the ground they seem to stand on: sunk in, or drawn over it without a depth test."
    return out


# -- planning ---------------------------------------------------------------------------------------


def _px_per_unit(fov_deg: float, screen_height: float, distance: float) -> float:
    return screen_height / (2.0 * math.tan(math.radians(fov_deg) / 2.0) * distance)


def read_obj(path: str) -> dict[str, float]:
    vertices, triangles = [], []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(v) for v in parts[1:4]])
        elif parts[0] == "f":
            index = [int(p.split("/")[0]) for p in parts[1:]]
            index = [i - 1 if i > 0 else len(vertices) + i for i in index]
            triangles += [(index[0], index[k], index[k + 1]) for k in range(1, len(index) - 1)]
    if not vertices or not triangles:
        raise ValidationError("bad_mesh", "No faces found. Only .obj text meshes are read; for others pass --triangles and --area.")
    v, t = np.array(vertices), np.array(triangles)
    if t.min() < 0 or t.max() >= len(v):
        raise ValidationError("bad_mesh", "A face points to a vertex that does not exist.")
    cross = np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    return {"triangles": len(t), "vertices": len(v), "area": float(areas.sum()), "size": float((v.max(0) - v.min(0)).max()),
            "zero_area_triangles": int((areas <= 1e-12 * max(areas.max(), 1e-30)).sum())}


def lod(triangles: int, area: float, fov: float, screen_height: float, distances: list[float], target: float) -> dict[str, Any]:
    """Average on-screen size of a visible triangle at each distance."""
    _positive(triangles=triangles, area=area, height=screen_height, target=target)
    if not 1 <= fov < 180:
        raise ValidationError("bad_value", "--fov is the vertical field of view, from 1 to 179 degrees.")
    rows = []
    for d in distances:
        _positive(distance=d)
        scale = _px_per_unit(fov, screen_height, d)
        # Averaged over directions a closed convex shape shows a quarter of its area through half its triangles.
        silhouette = area / 4.0 * scale * scale
        size = silhouette / (triangles / 2.0)
        rows.append({"distance": d, "covered_px": round(silhouette, 1), "px_per_visible_triangle": round(size, 2),
                     "triangles_for_target": min(int(triangles), max(4, int(2.0 * silhouette / target))),
                     "reading": "large enough" if size >= target else "below the target: candidate for a lighter mesh"})
    return {"kind": CALCULATED, "state": "calculated", "target_px_per_triangle": target, "levels": rows,
            "reads_as": "Averages for a closed, roughly convex shape. Hollow, thin or uneven meshes have many smaller triangles. "
                        "The target is a choice to test on your GPU, not a law; keep the outline first, then remove inner triangles."}


def shadow(map_size: float, coverage: float, fov: float, screen_height: float, distances: list[float], bias: float | None) -> dict[str, Any]:
    _positive(map=map_size, coverage=coverage, height=screen_height)
    texel = coverage / map_size
    rows = [{"distance": d, "screen_px_per_shadow_texel": round(texel * _px_per_unit(fov, screen_height, d), 2)} for d in distances]
    out = {"kind": CALCULATED, "state": "calculated", "texel_in_world_units": round(texel, 5), "at": rows,
           "reads_as": "Above 1, one shadow texel covers several pixels: blocky or crawling edges unless filtered."}
    if bias is not None:
        out["bias_in_texels"] = round(bias / texel, 2)
        out["bias_reading"] = ("Bias hides false self-shadowing; too much detaches the shadow from the feet. "
                               "Lower the texel size before raising the bias.")
    return out


def ao(radius: float, fov: float, screen_height: float, distances: list[float]) -> dict[str, Any]:
    _positive(radius=radius, height=screen_height)
    return {"kind": CALCULATED, "state": "calculated",
            "at": [{"distance": d, "radius_px": round(radius * _px_per_unit(fov, screen_height, d), 1)} for d in distances],
            "reads_as": "Radius on screen. Under about 2 px the effect disappears; very large radii darken whole areas and cost more cache misses."}


def rays(width: float, height: float, scale: float, spp: float, per_sample: float, fps: float) -> dict[str, Any]:
    _positive(width=width, height=height, scale=scale, spp=spp, rays=per_sample, fps=fps)
    pixels = width * height * scale * scale
    frame = pixels * spp * per_sample
    return {"kind": CALCULATED, "state": "calculated", "traced_pixels": int(pixels), "rays_per_frame_million": round(frame / 1e6, 3),
            "rays_per_second_billion": round(frame * fps / 1e9, 3), "noise_vs_1_sample": round(1.0 / math.sqrt(spp), 3) if spp >= 1 else None,
            "to_halve_the_noise": f"{4 * spp:g} samples per pixel, 4x the rays",
            "reads_as": "Ray count only. Cost per ray depends on the scene, materials and GPU: measure the pass with timestamps."}


def budget(passes: dict[str, Any], fps: float) -> dict[str, Any]:
    _positive(fps=fps)
    if not isinstance(passes, dict) or not passes:
        raise ValidationError("bad_passes", "The file must be an object of pass name to milliseconds.")
    clean = {}
    for name, value in passes.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValidationError("bad_passes", f"'{name}' is not a time in milliseconds.")
        clean[name] = float(value)
    limit, total = 1000.0 / fps, sum(clean.values())
    order = sorted(clean.items(), key=lambda kv: -kv[1])
    return {"kind": CALCULATED, "state": "over_budget" if total > limit else "within_budget", "frame_ms": round(limit, 3),
            "sum_of_passes_ms": round(total, 3), "left_ms": round(limit - total, 3),
            "passes": [{"pass": n, "ms": round(v, 3), "share_pct": round(100 * v / total, 1) if total else 0.0,
                        "budget_pct": round(100 * v / limit, 1)} for n, v in order],
            "reads_as": "Passes can overlap on the GPU, so their sum may exceed the real frame. CPU time is not here. Confirm with the whole-frame time."}


# -- command line -----------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="scene_tools", description="Answers to project questions about one place or one plan.")
    sub = parser.add_subparsers(dest="tool", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=text, description=text)

    def camera(p: argparse.ArgumentParser) -> None:
        p.add_argument("--fov", type=float, required=True, help="VERTICAL field of view in degrees")
        p.add_argument("--height", type=float, required=True, help="render height in pixels (before upscaling)")
        p.add_argument("--distances", required=True, help="camera distances, e.g. 2,5,10,20")

    p = add("contact", "Is the ground darker at the feet?")
    p.add_argument("image"); p.add_argument("--feet", required=True, help="x,y of the ground line of the feet, percent"); p.add_argument("--width", type=float, required=True, help="character width, percent of the picture")
    p = add("ground", "Faint shadows: one frame of a still-camera clip against its empty background")
    p.add_argument("video"); p.add_argument("--start", type=float, required=True); p.add_argument("--seconds", type=float, default=2.0); p.add_argument("--at", type=float, required=True, help="second to inspect, same clock as --start")
    p.add_argument("--probes", help="points on the ground, x,y;x,y in percent"); p.add_argument("--map")
    p = add("match", "How the finish of the character differs from its surroundings")
    p.add_argument("image"); p.add_argument("--polygon", required=True, help="x,y,x,y,... outline of the character, percent")
    p = add("detail", "Where fine detail was lost, with light cancelled out")
    p.add_argument("before"); p.add_argument("after"); p.add_argument("--map")
    p = add("flip", "Where a person would notice the change (NVIDIA FLIP)")
    p.add_argument("before"); p.add_argument("after"); p.add_argument("--map"); p.add_argument("--ppd", type=float, help="pixels per degree of the viewer")
    p = add("depth", "Do the feet touch the ground, by the depth map?")
    p.add_argument("depth_map"); p.add_argument("--feet", required=True); p.add_argument("--width", type=float, required=True)
    p.add_argument("--near", type=float, required=True); p.add_argument("--far", type=float, required=True)
    p.add_argument("--layout", choices=("standard", "reversed", "linear"), required=True, help="standard: 0 near 1 far; reversed: 1 near 0 far; linear: already linear")
    p = add("pixels", "Pixel art: one grid, mixed pixel sizes, or none"); p.add_argument("image")
    p = add("shading", "Where the picture does not show the pixel shading it pays for"); p.add_argument("image")
    p.add_argument("--level", choices=tuple(_TOLERANCE), default="strict"); p.add_argument("--map"); p.add_argument("--preview", help="picture with the coarse shading applied, to judge by eye")
    p = add("lod", "Triangle size on screen by distance")
    p.add_argument("--obj"); p.add_argument("--triangles", type=int); p.add_argument("--area", type=float, help="surface area, squared scene units"); p.add_argument("--target", type=float, default=16.0, help="wanted px per triangle"); camera(p)
    p = add("shadow", "Shadow map texel size on screen")
    p.add_argument("--map", type=float, required=True); p.add_argument("--coverage", type=float, required=True, help="world width covered by the map or cascade"); p.add_argument("--bias", type=float); camera(p)
    p = add("ao", "Ambient occlusion radius on screen")
    p.add_argument("--radius", type=float, required=True); camera(p)
    p = add("rays", "Rays per frame and per second")
    p.add_argument("--size", required=True, help="output WxH"); p.add_argument("--scale", type=float, default=1.0, help="trace resolution per axis, 0.5 = half"); p.add_argument("--spp", type=float, default=1.0); p.add_argument("--rays", type=float, default=1.0, help="rays per sample, bounces included"); p.add_argument("--fps", type=float, default=60.0)
    p = add("budget", "Pass times against the frame time")
    p.add_argument("passes", help="JSON object: pass name to ms"); p.add_argument("--fps", type=float, required=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    tool = args.tool
    if tool == "contact":
        return contact(to_luma(_rgb(args.image)), *_numbers(args.feet, 2), args.width)
    if tool == "ground":
        return ground(args.video, args.start, args.seconds, args.at, args.probes, args.map)
    if tool == "pixels":
        from via.analyzers.pixel_grid import analyze_pixel_grid

        return {"kind": "measured", **analyze_pixel_grid(_rgb(args.image))}
    if tool == "shading":
        return shading(_rgb(args.image), args.level, args.map, args.preview)
    if tool == "match":
        return match(_rgb(args.image), _numbers(args.polygon))
    if tool == "detail":
        return detail(args.before, args.after, args.map)
    if tool == "flip":
        return flip(args.before, args.after, args.map, args.ppd)
    if tool == "depth":
        return depth(args.depth_map, *_numbers(args.feet, 2), args.width, args.near, args.far, args.layout)
    if tool == "rays":
        return rays(*_numbers(args.size, 2), args.scale, args.spp, args.rays, args.fps)
    if tool == "budget":
        try:
            passes = json.loads(Path(args.passes).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValidationError("bad_passes", f"Cannot read {args.passes}: {exc}") from exc
        return budget(passes, args.fps)
    distances = _numbers(args.distances)
    if not 1 <= args.fov < 180:
        raise ValidationError("bad_value", "--fov is the vertical field of view, from 1 to 179 degrees.")
    for d in distances:
        _positive(distance=d)
    if tool == "shadow":
        return shadow(args.map, args.coverage, args.fov, args.height, distances, args.bias)
    if tool == "ao":
        return ao(args.radius, args.fov, args.height, distances)
    mesh = read_obj(args.obj) if args.obj else None
    triangles, area = (mesh["triangles"], mesh["area"]) if mesh else (args.triangles, args.area)
    if not triangles or not area:
        raise ValidationError("missing_mesh", "Give --obj, or both --triangles and --area.")
    return {**lod(triangles, area, args.fov, args.height, distances, args.target), **({"mesh": mesh} if mesh else {})}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    inputs = [Path(getattr(args, n)) for n in ("image", "video", "before", "after", "depth_map", "passes", "obj") if getattr(args, n, None)]
    try:
        with protected_inputs(inputs):
            result = run(args)
    except (ValidationError, OSError) as exc:
        code = getattr(exc, "code", "cannot_read")
        print(json.dumps({"error": {"code": code, "message": str(exc)}}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"tool": args.tool, **result}, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
