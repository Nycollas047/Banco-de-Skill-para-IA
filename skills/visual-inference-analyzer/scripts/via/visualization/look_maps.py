"""Pictures of the look analyzer: value study with the main contrast spot, and the A to B layers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.look import LONG_SIDE, canvas
from via.render import load_font
from via.visualization.maps import _BACKGROUND, _footer, _save

_TEXT = (248, 250, 252)
_VALUES = np.array([[24, 28, 38], [120, 126, 138], [236, 238, 242]], dtype=np.uint8)


def _strip(images: list[np.ndarray], labels: list[str]) -> Image.Image:
    height, width = images[0].shape[:2]
    top, gap = 26, 6
    out = Image.new("RGB", (len(images) * (width + gap) - gap, height + top), _BACKGROUND)
    draw, font = ImageDraw.Draw(out), load_font(14)
    for index, (image, label) in enumerate(zip(images, labels)):
        x = index * (width + gap)
        out.paste(Image.fromarray(image), (x, top))
        draw.text((x + 4, 4), label, fill=_TEXT, font=font)
    return out


def render_value_study(rgb: np.ndarray, look: dict[str, Any], out_path: Path, *, exclude: np.ndarray | None, lang: str) -> Path:
    prepared = canvas(rgb, exclude)
    assert prepared is not None and look["measurable"]
    small, valid = prepared
    soft = Image.fromarray((small * 255).astype(np.uint8)).convert("L").resize(
        (max(1, small.shape[1] // 12), max(1, small.shape[0] // 12)), Image.Resampling.BOX
    ).resize((small.shape[1], small.shape[0]), Image.Resampling.BILINEAR)
    luma = np.asarray(soft, dtype=np.float32) / 255.0
    study = _VALUES[(luma >= 0.2).astype(int) + (luma >= 0.55)]
    study[~valid] = (90, 40, 40)
    picture = Image.fromarray((small * 255).astype(np.uint8))
    if look["focus_x_pct"] is not None:
        x, y = look["focus_x_pct"] * small.shape[1] / 100, look["focus_y_pct"] * small.shape[0] / 100
        r = 0.1 * min(small.shape[:2])
        ImageDraw.Draw(picture).ellipse((x - r, y - r, x + r, y + r), outline=(250, 204, 21), width=3)
    pt = lang != "en"
    labels = ["Maior contraste", "Escuro, médio, claro"] if pt else ["Strongest contrast", "Dark, middle, light"]
    note = (
        f"Escuro {look['mass_dark_pct']}%, médio {look['mass_mid_pct']}%, claro {look['mass_light_pct']}%. O círculo marca contraste, não quem é o personagem."
        if pt else
        f"Dark {look['mass_dark_pct']}%, middle {look['mass_mid_pct']}%, light {look['mass_light_pct']}%. The circle marks contrast, not who the character is."
    )
    return _save(_footer(_strip([np.asarray(picture), study], labels), [note]), "Estudo de valores" if pt else "Value study", out_path)


def render_layers(layers: dict[str, np.ndarray], change: dict[str, Any], out_path: Path, *, lang: str) -> Path:
    pt = lang != "en"
    names = ["A (sua versão)", "A + cor", "A + cor + luz por área", "B (alvo)"] if pt else ["A (yours)", "A + color", "A + color + area light", "B (target)"]
    images = [(np.clip(layers[k], 0, 1) * 255).astype(np.uint8) for k in ("reference", "graded", "relit", "candidate")]
    notes = [
        f"Diferença média para B (CIE76): {change['change_e76']} no início, {change['after_grade_e76']} com cor, {change['after_light_e76']} com luz."
        if pt else
        f"Mean difference to B (CIE76): {change['change_e76']} at first, {change['after_grade_e76']} with color, {change['after_light_e76']} with light.",
        "A luz foi copiada de B: mostra o teto, não um resultado de engine." if pt else "The light was read off B: a ceiling, not an engine result.",
    ]
    assert max(images[0].shape[:2]) <= LONG_SIDE
    return _save(_footer(_strip(images, names), notes), "Camadas da mudança" if pt else "Layers of the change", out_path)
