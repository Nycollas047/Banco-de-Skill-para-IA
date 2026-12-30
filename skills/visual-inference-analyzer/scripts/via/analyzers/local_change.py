"""Where did the picture change? Whole-frame averages can stay equal while one area gets worse.

Both pictures are reduced to small cells. Neighbouring cells that became darker, brighter or another colour are
joined into areas, largest effect first. It says where to look, not whether the change is good.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

_COLS = 64
_DARKER = 0.10  # share of the cell's own brightness
_FLOOR = 0.015
_COLOUR = 0.035
_LISTED = 4
_NEAR_BLACK = 0.05  # about 13 of 255


def _small(rgb: np.ndarray) -> np.ndarray:
    height, width = rgb.shape[:2]
    size = (_COLS, max(4, round(_COLS * height / width)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BOX), dtype=np.float32) / 255.0


def _words(x: float, y: float) -> str:
    column = "esquerda" if x < 1 / 3 else "direita" if x > 2 / 3 else "centro"
    row = "alto" if y < 1 / 3 else "baixo" if y > 2 / 3 else "meio"
    return f"{row}, {column}"


def local_changes(before: np.ndarray, after: np.ndarray) -> dict[str, Any]:
    """``before`` and ``after``: uint8 RGB of the same size, taken by the same camera."""
    if before.shape != after.shape:
        return {"measurable": False, "reason": "the two pictures have different sizes", "areas": []}
    a, b = _small(before), _small(after)
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    la, lb = a @ luma, b @ luma
    delta = lb - la
    strong = np.abs(delta) >= np.maximum(_FLOOR, _DARKER * np.maximum(la, lb))
    chroma = np.abs((b - lb[..., None]) - (a - la[..., None])).max(axis=2) >= _COLOUR
    kind = np.where(strong & (delta < 0), 1, np.where(strong, 2, np.where(chroma, 3, 0)))
    rows, cols = kind.shape
    seen, areas = np.zeros(kind.shape, bool), []
    for r0, c0 in zip(*np.nonzero(kind)):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for r1, c1 in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= r1 < rows and 0 <= c1 < cols and not seen[r1, c1] and kind[r1, c1] == kind[r0, c0]:
                    seen[r1, c1] = True
                    stack.append((r1, c1))
        if len(cells) < 4:
            continue
        rr, cc = np.array(cells).T
        was = float(la[rr, cc].mean())
        # A share of almost nothing explodes ("100000%"): from near black, say the step in levels instead.
        change = float(delta[rr, cc].mean() / was) if was >= _NEAR_BLACK else None
        areas.append({
            "what": ("escureceu", "clareou", "mudou de cor")[kind[r0, c0] - 1], "where": _words((cc.mean() + 0.5) / cols, (rr.mean() + 0.5) / rows),
            "screen_pct": round(100.0 * len(cells) / kind.size, 1), "brightness_change_pct": None if change is None else round(100.0 * change),
            "brightness_change_levels": round(255.0 * float(delta[rr, cc].mean())),
            "box_pct": [round(100 * cc.min() / cols), round(100 * rr.min() / rows),
                        round(100 * (cc.max() - cc.min() + 1) / cols), round(100 * (rr.max() - rr.min() + 1) / rows)],
            "_rank": float(np.abs(delta[rr, cc]).sum() + 0.3 * len(cells) * _COLOUR),
        })
    areas.sort(key=lambda v: -v.pop("_rank"))
    return {"measurable": True, "changed_pct": round(100.0 * float((kind > 0).mean()), 1), "areas_found": len(areas), "areas": areas[:_LISTED],
            "structure": structure_changes(before, after)}


_CELL = 8  # pixels of the reduced picture per cell side, to measure the detail inside a cell
_DETAIL = 0.08  # contrast inside a cell relative to its brightness: below it the cell was already plain
_GONE = 0.25  # share of that contrast left
_AREA_PCT = 3.0  # smaller patches are particles, leaves, an item


def _detail(rgb: np.ndarray) -> np.ndarray:
    """Contrast inside each cell divided by its brightness, so that a darker picture keeps the same figure."""
    rows = max(4, round(_COLS * rgb.shape[0] / rgb.shape[1]))
    grey = Image.fromarray(rgb).convert("L").resize((_COLS * _CELL, rows * _CELL), Image.Resampling.BOX)
    cells = (np.asarray(grey, dtype=np.float32) / 255.0).reshape(rows, _CELL, _COLS, _CELL)
    return cells.std(axis=(1, 3)) / (cells.mean(axis=(1, 3)) + 0.05)


def _patches(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    rows, cols = mask.shape
    seen, found = np.zeros(mask.shape, bool), []
    for r0, c0 in zip(*np.nonzero(mask)):
        if seen[r0, c0]:
            continue
        stack, cells = [(r0, c0)], []
        seen[r0, c0] = True
        while stack:
            r, c = stack.pop()
            cells.append((r, c))
            for r1, c1 in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if 0 <= r1 < rows and 0 <= c1 < cols and mask[r1, c1] and not seen[r1, c1]:
                    seen[r1, c1] = True
                    stack.append((r1, c1))
        found.append(cells)
    return found


def structure_changes(before: np.ndarray, after: np.ndarray) -> list[dict[str, Any]]:
    """Large patches whose detail disappeared or appeared: scenery not loaded, fog, crushed light, a removed object."""
    if before.shape != after.shape:
        return []
    a, b = _detail(before), _detail(after)
    out = []
    for what, mask in (("sumiu", (a >= _DETAIL) & (b <= _GONE * a)), ("apareceu", (b >= _DETAIL) & (a <= _GONE * b))):
        for cells in _patches(mask):
            share = 100.0 * len(cells) / mask.size
            if share < _AREA_PCT:
                continue
            rr, cc = np.array(cells).T
            rows, cols = mask.shape
            out.append({
                "what": what, "screen_pct": round(share, 1), "where": _words((cc.mean() + 0.5) / cols, (rr.mean() + 0.5) / rows),
                "box_pct": [round(100 * cc.min() / cols), round(100 * rr.min() / rows),
                            round(100 * (cc.max() - cc.min() + 1) / cols), round(100 * (rr.max() - rr.min() + 1) / rows)],
            })
    return sorted(out, key=lambda v: -v["screen_pct"])[:_LISTED]


def sentence(area: dict[str, Any]) -> str:
    x, y, w, h = area["box_pct"]
    share = area["brightness_change_pct"]
    if area["what"] == "mudou de cor":
        amount = ""
    elif share is None:
        amount = f" {abs(area['brightness_change_levels'])} níveis de 255 (partindo do quase preto)"
    else:
        amount = f" {abs(share)}%"
    return f"{area['what']}{amount} em {area['screen_pct']:g}% da tela ({area['where']}; caixa x {x}-{x + w}%, y {y}-{y + h}%)"
