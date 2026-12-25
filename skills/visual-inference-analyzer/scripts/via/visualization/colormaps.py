"""Colormaps that encode numbers as color. A colored map is not a temperature or a physical measurement."""

from __future__ import annotations

import base64
from functools import lru_cache

import numpy as np

from via.core import ValidationError
from via.visualization._lut_data import LUT_B64

SEQUENTIAL = ("viridis", "plasma", "inferno", "magma", "cividis", "gray")
NAMES = SEQUENTIAL + ("diverging", "orientation")
INVALID_RGB = (128, 128, 128)


@lru_cache(maxsize=None)
def lut(name: str) -> np.ndarray:
    """(256, 3) uint8 table. ``diverging`` is blue-white-orange; ``orientation`` wraps around."""
    if name in LUT_B64:
        data = np.frombuffer(base64.b64decode(LUT_B64[name]), dtype=np.uint8)
        return data.reshape(256, 3)
    v = np.linspace(0.0, 1.0, 256)
    if name == "gray":
        table = np.repeat(np.arange(256)[:, None], 3, axis=1)
    elif name == "diverging":
        stops = np.array([[33, 102, 172], [247, 247, 247], [230, 120, 0]], dtype=np.float64)
        table = np.stack([np.interp(v, [0.0, 0.5, 1.0], stops[:, c]) for c in range(3)], axis=1)
    elif name == "orientation":
        phase = 2.0 * np.pi * v[:, None] + np.array([0.0, -2.0 * np.pi / 3.0, 2.0 * np.pi / 3.0])
        table = 127.5 + 127.5 * np.cos(phase)
    else:
        raise ValidationError("invalid_colormap", f"Unknown colormap: {name!r}. Valid: {', '.join(NAMES)}.")
    out = np.asarray(table).round().astype(np.uint8)
    out.setflags(write=False)
    return out


def apply(
    values: np.ndarray,
    name: str = "viridis",
    vmin: float = 0.0,
    vmax: float = 1.0,
    invalid: np.ndarray | None = None,
) -> np.ndarray:
    """RGB image of ``values`` on a fixed range. Out-of-range values are clipped, invalid ones are gray."""
    if not vmax > vmin:
        raise ValidationError("invalid_range", f"Colormap range needs vmax > vmin, got {vmin}..{vmax}.")
    table = lut(name)
    finite = np.isfinite(values)
    scaled = np.clip((np.where(finite, values, vmin) - vmin) / (vmax - vmin), 0.0, 1.0)
    rgb = table[(scaled * 255.0 + 0.5).astype(np.uint8)]
    bad = ~finite if invalid is None else (~finite | invalid)
    if bad.any():
        rgb = rgb.copy()
        rgb[bad] = INVALID_RGB
    return rgb
