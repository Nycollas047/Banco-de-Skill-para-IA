"""PNG maps of the structure analyzer: noise, complexity and edge kinds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.structure import CONTOUR, ISOLATED, TEXTURE, TILE_PX
from via.visualization.maps import _footer, _save, _source, render_scalar

_KINDS = {CONTOUR: ((250, 204, 21), "contour"), TEXTURE: ((74, 222, 128), "texture"),
          ISOLATED: ((244, 114, 182), "isolated")}


def _grow(tiles: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Tile values painted back over the image; the last partial row and column repeat their neighbor."""
    grown = np.repeat(np.repeat(tiles, TILE_PX, axis=0), TILE_PX, axis=1)
    pad = [(0, max(0, shape[i] - grown.shape[i])) for i in (0, 1)]
    return np.pad(grown, pad, mode="edge")[: shape[0], : shape[1]]


def render_noise(tiles: np.ndarray, shape: tuple[int, int], out_path: Path, *, colormap: str) -> Path:
    return render_scalar(
        _grow(tiles, shape), out_path, title=f"Noise estimate ({TILE_PX} px tiles)", colormap=colormap,
        vmin=0.0, vmax=0.05, low_label="0", high_label="0.05+",
        notes=["Standard deviation of encoded luma attributed to grain. Fine texture raises it too."],
    )


def render_complexity(tiles: np.ndarray, shape: tuple[int, int], out_path: Path, *, colormap: str) -> Path:
    return render_scalar(
        _grow(tiles, shape), out_path, title=f"Local complexity ({TILE_PX} px tiles)", colormap=colormap,
        vmin=0.0, vmax=1.0, low_label="uniform", high_label="varied",
        notes=["Entropy of gradient strength in each tile. Variety is not quality."],
    )


def render_edge_kinds(rgb: np.ndarray, kinds: np.ndarray, gaps: list[dict[str, int]], out_path: Path) -> Path:
    base = (rgb.astype(np.float32) * 0.25).astype(np.uint8)
    for value, (color, _) in _KINDS.items():
        base[kinds == value] = color
    image = Image.fromarray(base)
    draw = ImageDraw.Draw(image)
    for gap in gaps:
        draw.ellipse((gap["x"] - 6, gap["y"] - 6, gap["x"] + 6, gap["y"] + 6), outline=(248, 113, 113), width=2)
    keys = [(color, name) for color, name in _KINDS.values()] + [((248, 113, 113), "gap")]
    notes = ["Kinds are decided by the shape of each line, not by what it depicts. "
             + _source(rgb.shape[1], rgb.shape[0])]
    return _save(_footer(image, notes, keys=keys), "Edge kinds and gaps", out_path)
