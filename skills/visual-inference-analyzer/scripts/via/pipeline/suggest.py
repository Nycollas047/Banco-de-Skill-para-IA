"""Output of ``--suggest``: one art reading per image, or per candidate against the first image."""

from __future__ import annotations

import argparse
from typing import Any

from via.core import atomic_write_json, dumps_strict_json, resolve_output_path

_REFUSED = {
    "aspect_ratio": ("as proporções das imagens são diferentes.", "the images have different aspect ratios."),
    "not_matched": ("não parecem a mesma cena.", "they do not look like the same scene."),
    "not_pixel_comparable": (
        "os pixels não batem. Exclua textos da tela com `--exclude-rect`; se câmera e instante são os mesmos, use `--same-camera`.",
        "the pixels do not match. Leave on-screen text out with `--exclude-rect`; if camera and instant are the same, use `--same-camera`.",
    ),
    "insufficient_data": ("a imagem é pequena ou lisa demais.", "the image is too small or too plain."),
}


def suggest(
    payload: dict[str, Any], args: argparse.Namespace, environment: dict[str, Any] | None,
    subject_box: tuple[float, float, float, float] | None,
) -> int:
    import numpy as np
    from via.analyzers.look import measure_subject
    from via.art_direction import build, markdown
    from via.core import load_and_prepare_image, parse_crop, parse_max_megapixels
    from via.evidence import build_report
    from via.provenance import source_files

    results = payload["results"]
    subject = None
    if subject_box is not None:
        image, _ = load_and_prepare_image(
            args.images[0], auto_trim=args.auto_trim_bars, crop_pct=parse_crop(args.crop) if args.crop else None, alpha_bg=args.alpha_bg,
            max_megapixels=parse_max_megapixels(args.max_megapixels),
        )
        subject = measure_subject(np.asarray(image.convert("RGB"), dtype=np.uint8), subject_box)

    base = results[0]
    jobs = [(base["name"], None)] if len(results) == 1 else [(f"A ({base['name']}) → B ({r['name']})", r["look_change"]) for r in results[1:]]
    column = 1 if args.lang == "en" else 0
    texts, entries = [], []
    for name, change in jobs:
        reading = build(base["look"], change, mood=args.mood_name, subject=subject)
        refused = _REFUSED.get(change.get("refused"), (None, None))[column] if change else None
        texts.append(markdown(reading, name=name, lang=args.lang, refused=refused))
        entries.append({"name": name, "subject": subject, **reading})
    text = "\n".join(texts)
    payload["art_direction"] = entries
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if args.report is not None:
        atomic_write_json(build_report(payload, environment, source_files(args)), args.report)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        resolve_output_path(args.out_dir, "suggestions.md", args.overwrite).write_text(text, encoding="utf-8")
    print(dumps_strict_json({"version": payload["version"], "art_direction": entries}) if args.json else text)
    return 0
