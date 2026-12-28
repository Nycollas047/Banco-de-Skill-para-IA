"""``--scene-draft``: read colors and light of a reference picture as fields to paste into a scene."""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers.chroma import measure_chroma
from via.analyzers.look import measure_look
from via.art_direction import MOODS, mood_cues, traits
from via.bridge import loader
from via.core import ValidationError, load_and_prepare_image, resolve_output_path

# Only the words both vocabularies share. A near word (somber/ominous, dramatic/epic) is not the same mood.
SHARED_MOODS = {"tense": "tense", "melancholic": "melancholic", "cozy": "cozy"}
_MIN_SHARE_PCT = 3.0
_TRAIT_PT = {
    "key": {"low": "imagem escura", "mid": "brilho médio", "high": "imagem clara"},
    "light": {"soft": "luz uniforme", "medium": "contraste de luz médio", "hard": "claro e escuro bem separados"},
    "temperature": {"warm": "cor quente", "cool": "cor fria", "neutral": "cor neutra", "green": "domínio de verde",
                    "split": "quente contra frio"},
}


def run(args: Any) -> dict[str, Any]:
    if len(args.images) != 1:
        raise ValidationError("missing_input", "--scene-draft takes exactly one reference image.")
    image, meta = load_and_prepare_image(args.images[0])
    rgb = np.asarray(image.convert("RGB"))
    chroma = measure_chroma(rgb)
    if not chroma.get("measurable"):
        raise ValidationError("image_too_small", "The reference is too small to read its colors.")
    color = loader.scenelang("color")
    colors = [("#%02x%02x%02x" % tuple(entry["rgb"]), entry["pct"]) for entry in chroma["palette"] if entry["pct"] >= _MIN_SHARE_PCT][:5]
    found = traits(measure_look(rgb))
    mood, basis = args.mood_name, "declarado por quem pediu"
    if mood is None:
        cues = mood_cues(found)
        mood = cues[0]["mood"] if cues and cues[0]["share"] >= 1.0 else None
        basis = "hipótese pela luz e pela cor; confirme com quem pediu"

    lines = [f"# Rascunho lido de {args.images[0].name}. Confira cada campo; a imagem não diz a intenção."]
    lines.append("palette:")
    lines.append("  mode: fixed")
    lines.append("  colors:")
    for index, (value, share) in enumerate(colors, 1):
        rgb_value = color.parse_color(value)
        lines.append(f"    cor{index}: \"{value}\"   # {color.describe(rgb_value)}, {share:.0f}% da imagem")
    notes = []
    if mood in SHARED_MOODS:
        lines.append(f"atmosphere:   # {basis}")
        lines.append(f"  mood: {{name: {SHARED_MOODS[mood]}, level: normal}}")
    elif mood is not None:
        notes.append(f"O clima '{MOODS[mood][0]}' ({basis}) não existe na lista do SceneLang: escreva-o em intent.emotion.")
    light = ", ".join(_TRAIT_PT[k][found[k]] for k in ("key", "light", "temperature"))
    lines.append(f"# Luz e cor medidas: {light}. Use em style.base ou em lights.")
    text = "\n".join(lines) + "\n"
    result: dict[str, Any] = {"mode": "scene_draft", "reference": args.images[0].name, "draft_yaml": text, "files": [],
                              "warnings": ["Lossy compression can shift the colors read."] if meta.get("lossy_input") else []}
    if args.out_dir is not None:
        if args.out_dir.exists() and not args.out_dir.is_dir():
            raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {args.out_dir}")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        path = resolve_output_path(args.out_dir, "rascunho_cena.yaml", args.overwrite)
        path.write_text(text, encoding="utf-8")
        result["files"].append(str(path))
    result["summary_pt"] = [text.rstrip(), *notes]
    return result
