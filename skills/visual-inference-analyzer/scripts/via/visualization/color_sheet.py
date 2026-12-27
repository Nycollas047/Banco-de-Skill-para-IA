"""Color sheet: the picture, its tinted preview, the reference and the planned colors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers import harmony as hm
from via.color_guide import _ROLE_WORDS, hue_name
from via.render import load_font
from via.visualization.maps import _BACKGROUND, _footer, _save

_TEXT, _DIM = (248, 250, 252), (148, 163, 184)
_CELL = 380


def _hue_bar(measured: dict[str, Any], width: int) -> Image.Image:
    """Share of color by hue, from 0 to 360 degrees; taller is more."""
    bar = Image.new("RGB", (width, 46), _BACKGROUND)
    draw, hist = ImageDraw.Draw(bar), np.asarray(measured["hue_histogram"])
    top = max(float(hist.max()), 1e-6)
    for index, value in enumerate(hist):
        color = tuple(int(v) for v in hm.to_encoded(hm.lch_to_linear(0.7, 0.13, (index + 0.5) * 360 / hist.size)) * 255)
        x0, x1 = index * width // hist.size, (index + 1) * width // hist.size - 1
        draw.rectangle((x0, 38, x1, 45), fill=color)
        draw.rectangle((x0, 37 - int(34 * float(value) / top), x1, 37), fill=color)
    return bar


def render_color_sheet(panels: list[tuple[str, np.ndarray, dict[str, Any]]], plan: dict[str, Any], out_path: Path, *, lang: str) -> Path:
    pt, column = lang != "en", 1 if lang == "en" else 0
    width = max(len(panels) * (_CELL + 8), 4 * 240)
    views = []
    for label, rgb, measured in panels:
        view = Image.fromarray((np.clip(rgb, 0, 1) * 255).round().astype(np.uint8))
        view.thumbnail((_CELL, 420), Image.Resampling.LANCZOS)
        views.append((label, view, measured))
    tall = max((v.height for _, v, _ in views), default=0)
    head = tall + 84 if views else 0
    sheet = Image.new("RGB", (width, head + 112), _BACKGROUND)
    draw, font, small = ImageDraw.Draw(sheet), load_font(14), load_font(11)
    for index, (label, view, measured) in enumerate(views):
        x = index * (_CELL + 8)
        draw.text((x + 4, 4), label, fill=_TEXT, font=font)
        sheet.paste(view, (x, 26))
        sheet.paste(_hue_bar(measured, _CELL), (x, tall + 32))
    for index, role in enumerate(plan["roles"]):
        x = index * 240 + 4
        draw.rectangle((x, head + 4, x + 226, head + 58), fill=role["hex"])
        draw.text((x, head + 62), f"{_ROLE_WORDS[role['role']][0][column]}: {hue_name(role['hue'], lang)}", fill=_TEXT, font=font)
        draw.text((x, head + 82), role["hex"] + "  vec3(" + ", ".join(f"{v:.2f}" for v in role["tint_linear"]) + ")", fill=_DIM, font=small)
    notes = [
        "Barras: quanto de cada matiz há na imagem. A prévia muda só a cor, por área escura, média e clara; o jogo pode reagir diferente."
        if pt else "Bars: how much of each hue the picture holds. The preview changes only color, by dark, middle and bright area; the game may respond differently."
    ] if views else []
    return _save(_footer(sheet, notes), "Guia de cores" if pt else "Color guide", out_path)
