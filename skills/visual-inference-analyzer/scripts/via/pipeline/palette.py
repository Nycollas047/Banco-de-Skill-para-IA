"""``--palette``: color guide for up to two pictures. The second is a color reference and may show anything."""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import numpy as np

from via import __version__
from via.core import ValidationError, dumps_strict_json, load_and_prepare_image, parse_max_megapixels, resolve_output_path

_USES = {"images", "palette", "mood", "base_color", "exclude_rect", "out_dir", "json", "lang", "overwrite", "max_megapixels", "alpha_bg", "ignore_sky"}


def parse_base_color(text: str) -> tuple[float, float]:
    """Hue and chroma of ``#rrggbb``; a gray has no hue to build on."""
    from via.analyzers import harmony as hm

    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", text.strip()):
        raise ValidationError("bad_base_color", "--base-color takes a hex color such as #c98a4b.")
    digits = text.strip().lstrip("#")
    rgb = np.array([int(digits[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0
    _, chroma, hue = (float(v) for v in hm.linear_to_lch(hm.to_linear(rgb)))
    if chroma < 0.02:
        raise ValidationError("bad_base_color", "--base-color is almost gray: pick a color with a visible hue.")
    return hue, chroma


def run_palette(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from via import color_guide
    from via.analyzers import harmony as hm
    from via.analyzers.look import canvas
    from via.art_direction import parse_mood

    ignored = sorted("--" + k.replace("_", "-") for k, v in vars(args).items() if k not in _USES and v != parser.get_default(k))
    if ignored:
        raise ValidationError("unsupported_option", f"--palette does not use: {', '.join(ignored)}.")
    if len(args.images) > 2:
        raise ValidationError("bad_input", "--palette takes your picture and, if you like, one color reference.")
    if args.exclude_rect and not args.images:
        raise ValidationError("unsupported_option", "--exclude-rect needs a picture.")
    mood = parse_mood(args.mood) if args.mood is not None else None
    base = parse_base_color(args.base_color) if args.base_color is not None else None
    if not args.images and mood is None and base is None:
        raise ValidationError("missing_input", "--palette needs a picture, --mood or --base-color.")
    if base is not None and len(args.images) == 2:
        raise ValidationError("unsupported_option", "Give a reference picture or --base-color, not both.")

    def load(path: Path) -> np.ndarray:
        image, _ = load_and_prepare_image(path, alpha_bg=args.alpha_bg, max_megapixels=parse_max_megapixels(args.max_megapixels))
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    pictures = [load(p) for p in args.images]
    mask = None
    if pictures and args.exclude_rect:
        from via.core import build_exclude_mask, parse_exclude_rects

        height, width = pictures[0].shape[:2]
        mask, _ = build_exclude_mask(width, height, parse_exclude_rects(args.exclude_rect))
    if args.ignore_sky and not pictures:
        raise ValidationError("unsupported_option", "--ignore-sky needs a picture.")
    sky_pct = None
    if pictures:
        sky = color_guide.smooth_top(pictures[0])
        sky_pct = round(100.0 * float(sky.mean()), 1)
        if args.ignore_sky:
            if not 3.0 <= sky_pct <= 75.0:
                raise ValidationError("no_sky_found", f"--ignore-sky found {sky_pct}% of smooth area joined to the top edge, which is "
                                      "not a usable sky. Leave it out by hand with --exclude-rect.")
            mask = sky if mask is None else mask | sky
    current = hm.measure_harmony(pictures[0], exclude_mask=mask, keep_accent=True) if pictures else None
    reference = hm.measure_harmony(pictures[1]) if len(pictures) == 2 else None
    for measured, path in zip((current, reference), args.images):
        if measured is not None and not measured["measurable"]:
            raise ValidationError("not_measurable", f"{path.name}: {measured['reason']}.")

    plan = color_guide.build_plan(current, reference, mood=mood, base=base)
    result: dict[str, Any] = {
        "version": __version__, "mode": "palette", "declared_mood": mood, "current": current, "reference": reference,
        "findings": color_guide.findings(current, reference, sky_pct=None if args.ignore_sky else sky_pct) if current else [], "plan": plan,
        "smooth_top_pct": sky_pct, "sky_ignored": bool(args.ignore_sky),
        "limits": "experimental: checked on one shader test (6 scenes, one game reference), read by one AI model, no human panel",
    }
    shown = None
    if current and plan["status"] == "ok":
        small, valid = canvas(pictures[0], mask)  # type: ignore[misc]
        shown = color_guide.preview(small, valid, plan, current)
        after = hm.measure_harmony((shown * 255).round().astype(np.uint8), exclude_mask=~valid)
        result["preview"] = {"families": after["families"], "crushed_pct": after["crushed_pct"]}
        if reference:
            result["preview"].update(distance_before_deg=hm.hue_distance(current, reference), distance_after_deg=hm.hue_distance(after, reference))
    if reference:
        result["distance_deg"] = hm.hue_distance(current, reference)
    if pictures:
        from via.analyzers.stray import find_stray_color

        stray = find_stray_color(pictures[0], exclude_mask=mask)
        if stray["detected"]:
            result["findings"].append({"id": "stray", **stray})
    text = color_guide.markdown(result, lang=args.lang)
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.images[0].stem + "_" if args.images else ""
        resolve_output_path(args.out_dir, f"{stem}color_guide.md", args.overwrite).write_text(text, encoding="utf-8")
        if plan["status"] == "ok":
            from via.visualization.color_sheet import render_color_sheet

            pt, panels = args.lang != "en", []
            if shown is not None:
                panels = [("Sua imagem" if pt else "Your picture", small, current), ("Prévia da cor" if pt else "Color preview", shown, after)]
            if reference:
                panels.append(("Referência" if pt else "Reference", canvas(pictures[1], None)[0], reference))  # type: ignore[index]
            result["sheet"] = str(render_color_sheet(panels, plan, resolve_output_path(args.out_dir, f"{stem}color_sheet.png", args.overwrite), lang=args.lang))
    print(dumps_strict_json(result) if args.json else text)
    return 0 if plan["status"] == "ok" else 1
