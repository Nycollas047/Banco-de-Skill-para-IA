"""The panels drawn over the video, with Pillow, so no text ever goes into an FFmpeg command.

1920x1080 layout: the recording sits at 1536x864 at the top, untouched by any text, and the explanation
and the graph go in the band under it. Text stays inside a 5% margin.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.render import load_font

SIZE = (1920, 1080)
VIDEO_BOX = (192, 0, 1536, 864)  # x, y, width, height
SAFE_X, SAFE_BOTTOM = 96, 1026
GRAPH_BOX = (1216, 884, 608, 142)
BACKGROUND = (15, 18, 22)
_TEXT = (242, 242, 242)
_MUTED = (158, 166, 176)
# Okabe-Ito colors; the title always says the verdict in words too.
TONES = {"supports": (230, 159, 0), "contradicts": (86, 180, 233), "missing": (190, 190, 190), "plain": _TEXT}


def _fit(draw: ImageDraw.ImageDraw, text: str, size: int, width: int):
    """The largest font up to ``size`` in which the text fits; the text is cut only below 16 px."""
    while size > 16 and draw.textlength(text, font=load_font(size)) > width:
        size -= 1
    font = load_font(size)
    while len(text) > 1 and draw.textlength(text, font=font) > width:
        text = text[:-2] + "…"
    return text, font


def _write(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, size: int, width: int, color) -> None:
    text, font = _fit(draw, text, size, width)
    draw.text((x, y), text, font=font, fill=color)


def graph(draw: ImageDraw.ImageDraw, box, data: dict[str, Any]) -> None:
    """Frame time over the window: one column per pixel, holding its longest frame.

    ``data``: ``begin_s``, ``end_s``, ``frametimes_ms`` on the clock of the graph, ``window`` (from, to),
    ``limit_ms`` with its label, and the label of the peak.
    """
    x, y, width, height = box
    draw.rectangle([x, y, x + width, y + height], fill=(26, 31, 38))
    low, high = data["window"]
    begin, end, ms = (np.asarray(data[key], dtype=np.float64) for key in ("begin_s", "end_s", "frametimes_ms"))
    inside = (end > low) & (begin < high)
    head = 30  # room for the labels
    top = max(float(ms[inside].max()) if inside.any() else 0.0, data["limit_ms"]) * 1.05
    scale = (height - head) / top
    columns = np.zeros(width)
    span = high - low
    for a, b, value in zip(begin[inside], end[inside], ms[inside]):
        first = int(max(0.0, (a - low) / span) * width)
        last = max(first + 1, int(min(1.0, (b - low) / span) * width))
        columns[first:last] = np.maximum(columns[first:last], value)
    for i, value in enumerate(columns):
        if value > 0:
            color = TONES["supports"] if value > data["limit_ms"] else (110, 170, 130)
            draw.line([x + i, y + height, x + i, y + height - max(1, int(value * scale))], fill=color)
    level = y + height - int(data["limit_ms"] * scale)
    for start in range(x, x + width, 14):
        draw.line([start, level, min(start + 7, x + width), level], fill=_MUTED)
    _write(draw, x + 8, y + 5, "tempo por quadro", 18, width // 3, _MUTED)
    labels = [text for text in (data.get("peak_label"), data.get("limit_label")) if text]
    text, font = _fit(draw, "   |   ".join(labels), 18, width * 2 // 3 - 16)
    draw.text((x + width - 8 - draw.textlength(text, font=font), y + 5), text, font=font, fill=_TEXT)


def segment_panel(text: dict[str, Any], graph_data: dict[str, Any] | None, badges: list[str], comment: str) -> Image.Image:
    """Transparent over the video, opaque around it."""
    panel = Image.new("RGBA", SIZE, BACKGROUND + (255,))
    left, top, width, height = VIDEO_BOX
    panel.paste((0, 0, 0, 0), (left, top, left + width, top + height))
    draw = ImageDraw.Draw(panel)
    tone = TONES[text["tone"]]
    room = (GRAPH_BOX[0] - 32 if graph_data else SIZE[0] - SAFE_X) - SAFE_X
    draw.rectangle([SAFE_X - 24, 884, SAFE_X - 14, SAFE_BOTTOM], fill=tone)
    _write(draw, SAFE_X, 876, text["title"]["text"], 36, room - 330, tone)
    info = " · ".join([text["when"]["text"], *badges])
    info, font = _fit(draw, info, 20, 320)
    draw.text((SAFE_X + room - draw.textlength(info, font=font), 888), info, font=font, fill=_MUTED)
    lines = [row["text"] for row in text["lines"]]
    if comment:
        lines = [*lines[:2], f"Comentário: {comment}"]
    for i, row in enumerate(lines[:3]):
        _write(draw, SAFE_X, 926 + 31 * i, row, 25, room, _TEXT)
    if text["footer"]:
        _write(draw, SAFE_X, 1024 - 20, text["footer"]["text"], 18, room, _MUTED)
    if graph_data:
        graph(draw, GRAPH_BOX, graph_data)
    return panel


def playhead() -> Image.Image:
    return Image.new("RGBA", (4, GRAPH_BOX[3] - 26), (255, 255, 255, 230))


def summary_card(text: dict[str, Any], graph_data: dict[str, Any] | None) -> Image.Image:
    card = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(card)
    room = SIZE[0] - 2 * SAFE_X
    _write(draw, SAFE_X, 80, text["title"]["text"], 64, room, _TEXT)
    y = 196
    for row in text["lines"]:
        _write(draw, SAFE_X, y, row["text"], 36, room, _TEXT)
        y += 58
    if text["declared"]:
        y += 18
        _write(draw, SAFE_X, y, "Informado por quem fez o vídeo (não foi medido):", 28, room, _MUTED)
        y += 46
        for row in text["declared"]:
            _write(draw, SAFE_X, y, row, 28, room, _MUTED)
            y += 40
    if graph_data:
        top = max(y + 30, 720)
        graph(draw, (SAFE_X, top, room, SAFE_BOTTOM - 50 - top), graph_data)
    if text["footer"]:
        _write(draw, SAFE_X, SAFE_BOTTOM - 28, text["footer"]["text"], 22, room, _MUTED)
    return card
