"""Straight edges of a picture, numbered, so that the caller chooses instead of drawing coordinates by eye.

Edges are thinned, then a Hough vote finds lines one at a time: the strongest line is cut into its longest
unbroken run, its pixels leave the vote, and the search goes on. It finds straight contrast. It does not know
which edges are parallel in the scene: that judgement belongs to whoever looks at the picture.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

_WORK_SIDE = 960
_ANGLES = 180


def _edges(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from via.analyzers import sobel_gradients

    gx, gy = (np.asarray(g, np.float32) for g in sobel_gradients(luma)[:2])
    size = np.hypot(gx, gy)
    across = np.abs(gx) >= np.abs(gy)
    peak = np.zeros(size.shape, bool)
    c = size[1:-1, 1:-1]
    side = (c >= size[1:-1, :-2]) & (c > size[1:-1, 2:])
    tall = (c >= size[:-2, 1:-1]) & (c > size[2:, 1:-1])
    peak[1:-1, 1:-1] = np.where(across[1:-1, 1:-1], side, tall)
    peak &= size >= max(float(np.percentile(size, 85)), 0.04 * float(size.max()), 1e-3)
    y, x = np.nonzero(peak)
    normal = np.degrees(np.arctan2(gy[y, x], gx[y, x])) % 180.0
    return x.astype(np.float32), y.astype(np.float32), normal


def find_lines(luma: np.ndarray, count: int = 60, min_length_pct: float = 4.5) -> list[dict[str, Any]]:
    """Up to ``count`` segments, longest first, in percent of the picture."""
    height, width = luma.shape
    scale = min(1.0, _WORK_SIDE / max(height, width))
    if scale < 1.0:
        small = Image.fromarray(np.clip(luma * 255, 0, 255).astype(np.uint8)).resize((round(width * scale), round(height * scale)), Image.Resampling.BOX)
        luma = np.asarray(small, np.float32) / 255.0
    h, w = luma.shape
    x, y, normal = _edges(luma)
    if x.size < 20:
        return []
    diagonal = math.hypot(h, w)
    theta = np.arange(_ANGLES) * math.pi / _ANGLES
    cos, sin = np.cos(theta), np.sin(theta)
    near = np.arange(-10, 11)  # noise turns the gradient of a faint edge by several degrees
    column = (np.rint(normal).astype(int)[:, None] + near[None]) % _ANGLES  # each pixel votes only near its own direction
    bins = int(2 * diagonal / 1.5) + 3
    row = np.rint((x[:, None] * cos[column] + y[:, None] * sin[column] + diagonal) / 1.5).astype(int)
    cell = row * _ANGLES + column
    votes = np.bincount(cell.ravel(), minlength=bins * _ANGLES)
    alive = np.ones(x.size, bool)
    shortest = min_length_pct / 100.0 * diagonal
    found: list[dict[str, Any]] = []
    for _ in range(count * 6):
        top = int(votes.argmax())
        if votes[top] < 0.5 * shortest or len(found) >= count:
            break
        angle = top % _ANGLES
        distance = (top // _ANGLES) * 1.5 - diagonal
        turn = np.abs((normal - angle + 90) % 180 - 90) <= 15
        member = np.nonzero(alive & turn & (np.abs(x * cos[angle] + y * sin[angle] - distance) <= 2.0))[0]
        if member.size == 0:
            votes[top] = 0
            continue
        along = -x[member] * sin[angle] + y[member] * cos[angle]
        order = np.argsort(along)
        member, along = member[order], along[order]
        breaks = np.nonzero(np.diff(along) > 6.0)[0]
        starts, ends = np.r_[0, breaks + 1], np.r_[breaks, along.size - 1]
        best = int(np.argmax(along[ends] - along[starts]))
        run = member[starts[best]:ends[best] + 1]
        length = float(along[ends[best]] - along[starts[best]])
        if length >= shortest and run.size >= 0.6 * length * max(abs(cos[angle]), abs(sin[angle])):
            px, py = x[run], y[run]
            middle = np.array([px.mean(), py.mean()])
            _, _, vt = np.linalg.svd(np.stack([px - middle[0], py - middle[1]], 1), full_matrices=False)
            d = vt[0]
            t = (px - middle[0]) * d[0] + (py - middle[1]) * d[1]
            a, b = middle + d * t.min() + 0.5, middle + d * t.max() + 0.5
            if (a[0], a[1]) > (b[0], b[1]):
                a, b = b, a
            found.append({"line": [round(float(v), 2) for v in (a[0] / w * 100, a[1] / h * 100, b[0] / w * 100, b[1] / h * 100)],
                          "slope_deg": round(math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0])), 1),
                          "length_pct_of_diagonal": round(100 * length / diagonal, 1)})
        gone = run if run.size else member
        alive[gone] = False
        np.subtract.at(votes, cell[gone].ravel(), 1)
        if length < shortest:
            votes[top] = 0
    found.sort(key=lambda f: -f["length_pct_of_diagonal"])
    return [{"number": i + 1, **f} for i, f in enumerate(found)]


def draw_numbers(image: Image.Image, lines: list[dict[str, Any]]) -> Image.Image:
    """The picture dimmed, with every found edge and its number."""
    from via.render import load_font

    out = Image.blend(image.convert("RGB"), Image.new("RGB", image.size, (12, 14, 20)), 0.35)
    pen, font = ImageDraw.Draw(out), load_font(max(12, image.width // 70))
    colours = ("#ff5a4f", "#35b6ff", "#5fdc6b", "#ffe14d", "#ff4fd8", "#ffa040")
    for f in lines:
        x0, y0, x1, y1 = (v / 100 * s for v, s in zip(f["line"], (image.width, image.height) * 2))
        colour = colours[f["number"] % len(colours)]
        pen.line((x0, y0, x1, y1), fill=colour, width=max(2, image.width // 500))
        pen.text(((x0 + x1) / 2, (y0 + y1) / 2), str(f["number"]), fill=colour, font=font, anchor="mm", stroke_width=3, stroke_fill="black")
    return out
