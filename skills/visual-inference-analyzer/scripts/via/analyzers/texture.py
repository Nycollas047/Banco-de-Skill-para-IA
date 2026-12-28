"""Does a surface texture survive being repeated side by side? Pixel measures only, NumPy.

Three questions: is there a visible step where opposite edges meet, do the sides differ in brightness
(a painted shadow shows up again in every copy), and is there a spot so different that it draws a grid.
Thresholds are heuristics checked on synthetic surfaces, not against human judgement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

SEGMENTS = 8
_STEP_FLOOR = 4.0  # levels of 0..255 below which a step is not reported
_DRIFT_LIMIT = 20.0
_FRAME_LIMIT = 14.0
_BLOCKS = 8
_SPOT_LIMIT = 28.0
_SPOT_SPREADS = 7.0  # plain filtered noise reaches about 6.6 times the typical distance
_FINE = 32  # cells per side; windows of 4 and 2 cells are 1/8 and 1/16 of the side
_WINDOWS = (4, 2)
_MAX_SPOTS = 6
MIN_SIDE = 32


def _steps(rgb: np.ndarray) -> np.ndarray:
    """Mean absolute color step between each column and the next, per segment; last row is the wrap."""
    height, width = rgb.shape[:2]
    edges = np.linspace(0, height, SEGMENTS + 1).astype(int)
    totals = np.zeros((width, SEGMENTS))
    for segment in range(SEGMENTS):
        band = rgb[edges[segment] : edges[segment + 1]].astype(np.int16)
        totals[: width - 1, segment] = np.abs(np.diff(band, axis=1)).mean(axis=(0, 2))
        totals[width - 1, segment] = np.abs(band[:, 0] - band[:, -1]).mean()
    return totals


def measure_seam(rgb: np.ndarray) -> dict[str, Any]:
    """Step where the right edge meets the left one, compared with the steps inside the picture.

    For the top and bottom edges, pass the picture transposed.
    """
    steps = _steps(rgb)
    inner, wrap = steps[:-1], steps[-1]
    typical = np.median(inner, axis=0)
    high = np.percentile(inner, 99, axis=0)
    broken = (wrap > 1.3 * high) & (wrap > 2.0 * typical) & (wrap - typical > _STEP_FLOOR)

    # A step inside the range the picture already has (a mortar line that falls on the border) is not a seam.
    whole = inner.mean(axis=1)
    whole_typical, whole_wrap, whole_high = float(np.median(whole)), float(wrap.mean()), float(np.percentile(whole, 99))
    above_floor = whole_wrap - whole_typical > _STEP_FLOOR
    everywhere = above_floor and whole_wrap > max(1.25 * whole_high, 1.8 * whole_typical)
    partly = int(broken.sum())
    if everywhere or partly >= 2:
        status = "visible"
    elif partly == 1 or (above_floor and whole_wrap > max(1.1 * whole_high, 1.5 * whole_typical)):
        status = "doubtful"
    else:
        status = "no_sign"
    return {
        "status": status,
        "edge_step": round(whole_wrap, 2),
        "inner_step_typical": round(whole_typical, 2),
        "inner_step_high": round(whole_high, 2),
        "ratio": round(whole_wrap / whole_typical, 2) if whole_typical > 0.05 else None,
        "segments_broken": [int(i) for i in np.flatnonzero(broken)],
    }


def _block_means(values: np.ndarray, count: int = _BLOCKS) -> np.ndarray:
    rows = np.linspace(0, values.shape[0], count + 1).astype(int)
    cols = np.linspace(0, values.shape[1], count + 1).astype(int)
    return np.array([[values[rows[r] : rows[r + 1], cols[c] : cols[c + 1]].mean(axis=(0, 1)) for c in range(count)]
                     for r in range(count)])


def measure_brightness(rgb: np.ndarray) -> dict[str, Any]:
    """Slope of brightness across the picture, and centre against border (vignette)."""
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    blocks = _block_means(luma)
    y, x = np.mgrid[0:_BLOCKS, 0:_BLOCKS] / (_BLOCKS - 1.0)
    design = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=1)
    (slope_x, slope_y, _), *_rest = np.linalg.lstsq(design, blocks.ravel(), rcond=None)
    centre = blocks[2:6, 2:6].mean()
    border = np.concatenate([blocks[0], blocks[-1], blocks[1:-1, 0], blocks[1:-1, -1]]).mean()
    left_to_right, top_to_bottom, centre_minus_border = float(slope_x), float(slope_y), float(centre - border)
    uneven = max(abs(left_to_right), abs(top_to_bottom), abs(centre_minus_border)) > _DRIFT_LIMIT
    return {
        "status": "uneven" if uneven else "even",
        "left_to_right": round(left_to_right, 1),
        "top_to_bottom": round(top_to_bottom, 1),
        "centre_minus_border": round(centre_minus_border, 1),
    }


def measure_frame(rgb: np.ndarray) -> dict[str, Any]:
    """A border drawn around the picture: the two seam sides match each other, yet every copy gets a grid."""
    height, width = rgb.shape[:2]
    luma = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    band_y, band_x = max(1, height // 50), max(1, width // 50)
    sides = [
        float(luma[:band_y].mean() - luma[band_y * 2 : band_y * 4].mean()),
        float(luma[-band_y:].mean() - luma[-band_y * 4 : -band_y * 2].mean()),
        float(luma[:, :band_x].mean() - luma[:, band_x * 2 : band_x * 4].mean()),
        float(luma[:, -band_x:].mean() - luma[:, -band_x * 4 : -band_x * 2].mean()),
    ]
    framed = min(sides) > _FRAME_LIMIT or max(sides) < -_FRAME_LIMIT
    return {"status": "frame" if framed else "no_sign", "border_minus_inside": [round(v, 1) for v in sides]}


def _groups(mask: np.ndarray, *, wrap: bool) -> list[list[tuple[int, int]]]:
    """Connected groups of cells; with ``wrap``, a group cut by a border is one group."""
    count = mask.shape[0]
    left, groups = {(int(r), int(c)) for r, c in np.argwhere(mask)}, []
    while left:
        stack, cells = [left.pop()], []
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for row, col in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                near = (row % count, col % count) if wrap else (row, col)
                if near in left:
                    left.remove(near)
                    stack.append(near)
        groups.append(cells)
    return sorted(groups, key=len, reverse=True)


def _box_of(cells: list[tuple[int, int]], count: int) -> list[float]:
    rows, cols = zip(*cells)
    return [min(cols) / count, min(rows) / count, (max(cols) - min(cols) + 1) / count, (max(rows) - min(rows) + 1) / count]


def _without_ramp(cells: np.ndarray) -> np.ndarray:
    """Cells minus their best-fit plane: a light ramp is reported on its own and must not hide a spot."""
    rows, cols = cells.shape[:2]
    y, x = np.mgrid[0:rows, 0:cols]
    basis = np.stack([np.ones(rows * cols), x.ravel(), y.ravel()], axis=1)
    values = cells.reshape(rows * cols, -1).astype(np.float64)
    fit = np.linalg.lstsq(basis, values, rcond=None)[0]
    return (values - basis @ fit).reshape(cells.shape)


def measure_spots(rgb: np.ndarray) -> dict[str, Any]:
    """A small area very unlike the rest: it reappears in a regular grid when the texture repeats.

    Windows of two sizes slide over a fine grid, wrapping at the borders as the repeated surface does, so a
    spot is seen wherever it falls.
    """
    fine = _without_ramp(_block_means(rgb.astype(np.float32), min(_FINE, rgb.shape[0], rgb.shape[1])))
    middle = np.median(fine, axis=(0, 1))
    near = np.linalg.norm(fine - middle, axis=-1)
    odd = np.zeros(near.shape, dtype=bool)
    for side in _WINDOWS:
        window = sum(np.roll(fine, (-dy, -dx), axis=(0, 1)) for dy in range(side) for dx in range(side)) / side**2
        distance = np.linalg.norm(window - middle, axis=-1)
        limit = max(_SPOT_LIMIT, _SPOT_SPREADS * float(np.median(distance)))
        for r, c in np.argwhere(distance > limit):
            rows, cols = (np.arange(side) + r) % near.shape[0], (np.arange(side) + c) % near.shape[1]
            cells = near[np.ix_(rows, cols)]
            odd[np.ix_(rows, cols)] |= cells > max(limit, 0.5 * float(cells.max()))
    if odd.any():
        # the box grows into touching cells the spot covers only in part, and nowhere else
        partly = near > max(_SPOT_LIMIT, 0.35 * float(near[odd].max()))
        for _ in range(2):
            odd |= partly & (np.roll(odd, 1, 0) | np.roll(odd, -1, 0) | np.roll(odd, 1, 1) | np.roll(odd, -1, 1))
    areas = len(_groups(odd, wrap=True))
    # a spot cut by a border is one area, but each of its pieces gets its own box
    boxes = [_box_of(cells, odd.shape[0]) for cells in _groups(odd, wrap=False)]
    # many odd areas, or a large total, are the pattern itself and not a landmark
    status = "landmark" if 0 < areas <= _MAX_SPOTS and odd.mean() <= 0.1 else "no_sign"
    return {"status": status, "odd_areas": areas, "boxes": boxes if status == "landmark" else []}


def measure_texture(rgb: np.ndarray, *, horizontal: bool = True, vertical: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if horizontal:
        out["seam_left_right"] = measure_seam(rgb)
    if vertical:
        out["seam_top_bottom"] = measure_seam(rgb.swapaxes(0, 1))
    out["brightness"] = measure_brightness(rgb)
    out["frame"] = measure_frame(rgb)
    out["spots"] = measure_spots(rgb)
    return out


# --- Conversion: one generated picture into the maps a material usually asks for -----------------------
# The colour is resampled pixels. Height, normal and roughness are guesses from brightness: a single
# picture carries no depth. NumPy only.

_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
_BLEND_BAND = 0.25  # fraction of the side, from each border, where the two copies are mixed


def luma_of(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) @ _LUMA


def blur(values: np.ndarray, sigma: float, wrap: tuple[bool, bool]) -> np.ndarray:
    """Gaussian blur of a 2D array; ``wrap`` is (left-right, top-bottom). Other borders are mirrored."""
    out = values.astype(np.float32)
    for axis, periodic in ((1, wrap[0]), (0, wrap[1])):
        size = out.shape[axis]
        pad = min(int(3 * sigma) + 1, size)
        widths = [(pad, pad) if a == axis else (0, 0) for a in range(2)]
        padded = np.pad(out, widths, mode="wrap" if periodic else "symmetric")
        frequencies = np.fft.rfftfreq(padded.shape[axis])
        gain = np.exp(-2.0 * (np.pi * sigma * frequencies) ** 2)
        shape = (-1, 1) if axis == 0 else (1, -1)
        spectrum = np.fft.rfft(padded, axis=axis) * gain.reshape(shape)
        kept = np.fft.irfft(spectrum, n=padded.shape[axis], axis=axis).astype(np.float32)
        out = kept[pad : pad + size] if axis == 0 else kept[:, pad : pad + size]
    return out


def _mix_with_shifted(rgb: np.ndarray, axis: int) -> np.ndarray:
    """Near both borders of ``axis`` use the picture shifted by half, whose borders already continue."""
    size = rgb.shape[axis]
    distance = np.minimum(np.arange(size), size - 1 - np.arange(size)).astype(np.float32)
    t = np.clip(distance / max(1.0, _BLEND_BAND * size), 0.0, 1.0)
    weight = (t * t * (3.0 - 2.0 * t)).reshape([-1 if a == axis else 1 for a in range(3)])
    shifted = np.roll(rgb, size // 2, axis=axis)
    mean = rgb.mean(axis=(0, 1))
    # dividing by the root of the squared weights keeps the grain from washing out in the mixed band
    mixed = (weight * (rgb - mean) + (1.0 - weight) * (shifted - mean)) / np.sqrt(weight**2 + (1.0 - weight) ** 2)
    return np.clip(mixed + mean, 0.0, 255.0)


def make_seamless(rgb: np.ndarray, *, horizontal: bool, vertical: bool) -> np.ndarray:
    """A copy whose chosen opposite borders continue. Regular patterns can show doubled lines."""
    out = rgb.astype(np.float32)
    if horizontal:
        out = _mix_with_shifted(out, 1)
    if vertical:
        out = _mix_with_shifted(out, 0)
    return np.rint(out).astype(np.uint8)


def flatten_light(rgb: np.ndarray) -> np.ndarray:
    """Divide out the slow changes of brightness. It also flattens slow changes that are the material."""
    low = blur(luma_of(rgb), max(rgb.shape[:2]) / 8.0, (False, False))
    gain = float(low.mean()) / np.maximum(low, 1.0)
    return np.rint(np.clip(rgb.astype(np.float32) * gain[..., None], 0.0, 255.0)).astype(np.uint8)


def height_from_luma(rgb: np.ndarray, wrap: tuple[bool, bool], *, invert: bool = False) -> tuple[np.ndarray, bool]:
    """Height in 0..1 guessed from brightness (lighter is higher), and whether there was any relief."""
    luma = luma_of(rgb)
    detail = blur(luma - blur(luma, max(rgb.shape[:2]) / 16.0, wrap), 1.0, wrap)
    low, high = np.percentile(detail, (1.0, 99.0))
    if high - low < 1.0:
        return np.full(luma.shape, 0.5, dtype=np.float32), False
    height = np.clip((detail - low) / (high - low), 0.0, 1.0)
    return (1.0 - height if invert else height), True


def _slope(height: np.ndarray, axis: int, periodic: bool) -> np.ndarray:
    if periodic:
        return (np.roll(height, -1, axis) - np.roll(height, 1, axis)) / 2.0
    return np.gradient(height, axis=axis)


def normals_from_height(height: np.ndarray, wrap: tuple[bool, bool], strength: float = 1.0) -> np.ndarray:
    """Tangent-space normals in the OpenGL convention (green points up) as 8-bit RGB."""
    depth = strength * max(height.shape) / 128.0  # relief in pixels, so the look does not change with size
    right = _slope(height, 1, wrap[0]) * depth
    down = _slope(height, 0, wrap[1]) * depth
    normal = np.stack([-right, down, np.ones_like(right)], axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.rint((normal * 0.5 + 0.5) * 255.0).astype(np.uint8)


def roughness_guess(rgb: np.ndarray, wrap: tuple[bool, bool]) -> np.ndarray:
    """A placeholder roughness between 0.65 and 0.95, higher where the picture has more grain."""
    luma = luma_of(rgb)
    mean = blur(luma, 2.0, wrap)
    spread = np.sqrt(np.maximum(blur(luma * luma, 2.0, wrap) - mean * mean, 0.0))
    top = max(float(np.percentile(spread, 95.0)), 1.0)
    return np.rint((0.65 + 0.3 * np.clip(spread / top, 0.0, 1.0)) * 255.0).astype(np.uint8)
