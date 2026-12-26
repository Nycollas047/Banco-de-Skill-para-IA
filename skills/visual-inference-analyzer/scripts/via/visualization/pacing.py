"""Frametime over time, with median, P95, P99 and the stutter threshold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.render import load_font
from via.visualization.maps import _BACKGROUND, _footer, _save

_TEXT = (226, 232, 240)
_WIDTH, _HEIGHT, _LEFT = 960, 300, 56


def render_frame_pacing(samples: list[float], fps: dict[str, Any], out_path: Path) -> float:
    """Write the graph and return the 95th percentile of the frametimes in ms."""
    values = np.asarray(samples, dtype=np.float64)
    p95 = float(np.percentile(values, 95))
    lines = [
        ("median", fps["median_frametime_ms"], (148, 163, 184)),
        ("P95", p95, (86, 180, 233)),
        ("P99", fps["frametime_p99_ms"], (240, 228, 66)),
        ("stutter threshold", fps["stutter_threshold_ms"], (230, 159, 0)),
    ]
    top_value = float(max(fps["stutter_threshold_ms"] * 1.25, fps["frametime_p99_ms"] * 1.25))
    plot_w, plot_h, top = _WIDTH - _LEFT - 10, _HEIGHT - 30, 12
    img = Image.new("RGB", (_WIDTH, _HEIGHT), _BACKGROUND)
    draw, font = ImageDraw.Draw(img), load_font(11)
    draw.rectangle((_LEFT, top, _LEFT + plot_w, top + plot_h), outline=(71, 85, 105))

    def y(value: float) -> float:
        return top + plot_h - min(value, top_value) / top_value * plot_h

    # One column per pixel keeps the worst and the best frame of the column, so no spike disappears.
    columns = min(plot_w, values.size)
    edges = np.linspace(0, values.size, columns + 1).astype(int)
    for index in range(columns):
        part = values[edges[index] : edges[index + 1]]
        x = _LEFT + (index + 0.5) / columns * plot_w
        draw.line((x, y(float(part.max())), x, y(float(part.min())) + 1), fill=_TEXT, width=1)
        if part.max() > top_value:
            draw.line((x, top, x, top + 5), fill=(204, 121, 167), width=2)
    for _, value, color in lines:
        draw.line((_LEFT, y(value), _LEFT + plot_w, y(value)), fill=color, width=1)
    for value in (0.0, top_value):
        draw.text((6, y(value) - 6), f"{value:.1f}", fill=_TEXT, font=font)
    draw.text((6, top + plot_h / 2), "ms", fill=_TEXT, font=font)

    notes = [
        f"x = sample in log order, 1 to {values.size}. White = frametimes; pink ticks = above the scale.",
        f"Max {values.max():.2f} ms. These are the log's times, not what a display showed.",
    ]
    if fps.get("derived_from_fps"):
        notes.append("Frametimes were derived from an FPS column and may hide short stutters.")
    keys = [(color, f"{name} {value:.1f}") for name, value, color in lines]
    _save(_footer(img, notes, keys=keys), "Frame pacing", out_path)
    return round(p95, 3)
