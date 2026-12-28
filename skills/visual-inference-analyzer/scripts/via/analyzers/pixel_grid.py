"""Pixel art: is every art pixel the same square, on one grid?

Pixel art is not judged by missing detail or few colours. It breaks when sprites of different pixel sizes meet
("mixels"), when it is enlarged by a fraction, or when a filter smears the squares. Colour changes between
neighbours are counted: on clean art they fall only on every k-th column and row.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_MAX_SCALE = 16
_ON_GRID = 0.995
_MIN_PLACES = 6  # fewer distinct columns or rows with a change fit almost any grid
_TILES = 6


def _axis_scale(changed: np.ndarray) -> tuple[int, int, float]:
    """Largest spacing that explains the changes along one axis, its phase, and the share it explains."""
    profile = changed.sum(axis=0).astype(np.float64)
    total = profile.sum()
    if total < 40 or np.count_nonzero(profile) < _MIN_PLACES:
        return 0, 0, 0.0
    place = np.arange(1, profile.size + 1)
    best = (1, 0, 1.0)
    for k in range(2, _MAX_SCALE + 1):
        by_phase = np.bincount(place % k, profile, k) / total
        phase = int(by_phase.argmax())
        used = np.count_nonzero(profile[(place % k) == phase])
        if by_phase[phase] >= _ON_GRID and used >= 3:
            best = (k, phase, float(by_phase[phase]))
    return best


def _changes(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = rgb.astype(np.int16)
    return np.abs(np.diff(a, axis=1)).max(axis=2) > 2, (np.abs(np.diff(a, axis=0)).max(axis=2) > 2).T


def analyze_pixel_grid(rgb: np.ndarray) -> dict[str, Any]:
    across, down = _changes(rgb)
    (kx, px, sx), (ky, py, sy) = _axis_scale(across), _axis_scale(down)
    height, width = rgb.shape[:2]
    tiles = []
    for r in range(_TILES):
        for c in range(_TILES):
            y0, y1, x0, x1 = r * height // _TILES, (r + 1) * height // _TILES, c * width // _TILES, (c + 1) * width // _TILES
            a, d = _changes(rgb[y0:y1, x0:x1])
            (tx, phase_x, _), (ty, phase_y, _) = _axis_scale(a), _axis_scale(d)
            if tx and ty:
                tiles.append({"box_pct": [round(100 * x0 / width), round(100 * y0 / height), round(100 / _TILES), round(100 / _TILES)],
                              "pixel": min(tx, ty), "phase": ((phase_x + x0) % tx, (phase_y + y0) % ty)})
    sizes = [t["pixel"] for t in tiles]
    # The size that most areas agree with, themselves or as a multiple; the larger one when two agree equally.
    common = max((k for k in range(2, _MAX_SCALE + 1)), key=lambda k: (sum(v % k == 0 for v in sizes), k)) if sizes else 0
    if sizes and sum(v % common == 0 for v in sizes) < 0.4 * len(sizes):
        common = 1
    odd = []
    if common > 1:
        # A sparse area may only show every second or third art pixel: a multiple of the common size still agrees.
        fits = [t for t in tiles if t["pixel"] % common == 0]
        phases = [(t["phase"][0] % common, t["phase"][1] % common) for t in fits]
        usual = max(set(phases), key=phases.count)
        odd = [t for t in tiles if t["pixel"] % common] + [{**t, "shifted": True} for t, p in zip(fits, phases) if p != usual]
    colours = int(len(np.unique(rgb.reshape(-1, 3), axis=0)))
    if not tiles:
        state, reads = "insufficient_data", "Too few colour changes to look for a grid."
    elif kx > 1 and kx == ky:
        state, reads = "one_grid", f"Every colour change falls on a {kx}x{kx} grid: whole-number scale, no mixels."
    elif common > 1 and len(odd) <= 0.6 * len(tiles):
        state = "mixed_sizes"
        reads = (f"Most of the picture uses {common}x{common} art pixels, but {len(odd)} of {len(tiles)} areas do not. Sprites of another "
                 "size, a smooth HUD or font, or a sub-pixel position do that: look at the areas listed.")
    else:
        state = "no_whole_number_grid"
        reads = ("No whole-number grid. The art is at native size (1x), was enlarged by a fraction such as 2.5x, was filtered, or is not "
                 "pixel art. One frame does not tell these apart; many colours together with this points to filtering.")
    return {"state": state, "pixel_size": kx if state == "one_grid" else common or None,
            "colour_changes_on_grid_pct": round(100 * min(sx, sy), 1) if state == "one_grid" else None,
            "areas_with_another_size": [{"box_pct": t["box_pct"], "pixel": t["pixel"], "off_the_common_grid": bool(t.get("shifted"))} for t in odd] if state == "mixed_sizes" else [],
            "areas_read": len(tiles), "unique_colours": colours, "reads_as": reads,
            "limits": "Needs a lossless capture at the original size: JPEG, video and window scaling erase the grid."}
