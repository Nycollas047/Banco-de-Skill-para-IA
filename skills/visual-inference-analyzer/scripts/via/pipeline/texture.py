"""``--texture``, ``--texture-request`` and ``--texture-convert``: ask a generator for a repeatable surface,
check what came back and turn it into material maps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.semantic_roi import rgb_to_lab
from via.analyzers.texture import (
    MIN_SIDE,
    flatten_light,
    height_from_luma,
    make_seamless,
    measure_texture,
    normals_from_height,
    roughness_guess,
)
from via.bridge import loader
from via.core import ValidationError, atomic_save_png, load_and_prepare_image, resolve_output_path

_REQUEST_KEYS = {"desc", "material", "colors", "style", "size", "repeat"}
_REPEATS = {"both": (True, True), "horizontal": (True, False), "vertical": (False, True)}
_COLOR_TOLERANCE_E76 = 20.0
_MOSAIC_SIDE = 1536
_MAX_IMAGES = 16
_MAX_OUTPUT_SIDE = 4096
_MIN_OUTPUT_SIDE = 32
_SEAM_KEYS = {"seam_left_right": "esquerda/direita", "seam_top_bottom": "cima/baixo"}

_SEAM_TEXT = {
    "visible": "emenda visível",
    "doubtful": "emenda duvidosa: confira no mosaico",
    "no_sign": "sem sinal de emenda",
}


def load_request(path: Path) -> dict[str, Any]:
    """Validate a texture request; material words are SceneLang's closed vocabulary."""
    text = loader.read_text(path, "Texture request")
    loader.scenelang("validate")
    import yaml

    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValidationError("bad_texture_request", f"{path.name} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError("bad_texture_request", "A texture request is a YAML map with at least 'desc'.")
    unknown = sorted(str(k) for k in set(data) - _REQUEST_KEYS)
    if unknown:
        raise ValidationError("bad_texture_request", f"Unknown field(s): {', '.join(unknown)}. Accepted: {', '.join(sorted(_REQUEST_KEYS))}.")
    if not isinstance(data.get("desc"), str) or not data["desc"].strip():
        raise ValidationError("bad_texture_request", "'desc' is required: say in words what the surface is.")
    if data.get("style") is not None and not isinstance(data["style"], str):
        raise ValidationError("bad_texture_request", "'style' is a short text.")
    data.setdefault("repeat", "both")
    if data["repeat"] not in _REPEATS:
        raise ValidationError("bad_texture_request", f"'repeat' is one of: {', '.join(_REPEATS)}.")
    size = data.get("size", "1024x1024")
    parts = str(size).lower().split("x")
    if len(parts) != 2 or not all(p.isdigit() and 16 <= int(p) <= 8192 for p in parts):
        raise ValidationError("bad_texture_request", "'size' looks like 1024x1024 (16 to 8192 pixels).")
    data["size"] = f"{int(parts[0])}x{int(parts[1])}"

    color = loader.scenelang("color")
    colors = data.get("colors", [])
    if not isinstance(colors, list) or len(colors) > 8:
        raise ValidationError("bad_texture_request", "'colors' is a list of up to 8 colors, like \"#6b7a4f\".")
    try:
        data["colors_rgb"] = [color.parse_color(c) for c in colors]
    except color.ColorError as exc:
        raise ValidationError("bad_texture_request", f"'colors': {exc}") from exc

    if data.get("material") is not None:
        materials, validate = loader.scenelang("materials"), loader.scenelang("validate")
        collector = validate._Collector()
        materials.check(collector, {"materials": {"material": data["material"]}})
        errors = [d for d in collector.items if d.level == "error"]
        if errors:
            accepted = f" Accepted: {', '.join(map(str, errors[0].accepted))}." if errors[0].accepted else ""
            field = errors[0].path.replace("$.materials.material", "material")
            raise ValidationError("bad_texture_request", f"{field}: {errors[0].message}.{accepted}")
        data["material_warnings"] = [d.message for d in collector.items if d.level == "warning"]
        data["material_phrase"] = materials.describe(data["material"], data)
    return data


def prompt(request: dict[str, Any]) -> str:
    """Affirmative sentences only: generators tend to draw what a prompt tells them to leave out."""
    color = loader.scenelang("color")
    horizontal, vertical = _REPEATS[request["repeat"]]
    lines = [
        "Textura de superfície para repetir lado a lado, vista exatamente de frente (projeção ortográfica, plana).",
        f"Superfície: {request['desc'].strip().rstrip('.')}.",
    ]
    if request.get("style"):
        lines.append(f"Estilo: {request['style'].strip().rstrip('.')}.")
    if request.get("material_phrase"):
        lines.append(f"Material: {request['material_phrase']}.")
    if request["colors_rgb"]:
        lines.append("Cores: " + ", ".join(color.describe(c) for c in request["colors_rgb"]) + ".")
    if horizontal and vertical:
        lines.append("A borda esquerda continua na borda direita e a borda de cima continua na de baixo, sem emenda.")
    elif horizontal:
        lines.append("A borda esquerda continua na borda direita, sem emenda.")
    else:
        lines.append("A borda de cima continua na borda de baixo, sem emenda.")
    lines.append("Iluminação uniforme e difusa em toda a área, com o mesmo brilho no centro e nas bordas.")
    lines.append("A superfície preenche o quadro inteiro até as bordas, com detalhes distribuídos por igual e de importância parecida.")
    lines.append(f"Tamanho {request['size']}.")
    return "\n".join(lines) + "\n"


def _mosaic(image: Image.Image, horizontal: bool, vertical: bool) -> tuple[Image.Image, int, int]:
    cols, rows = 3 if horizontal else 1, 3 if vertical else 1
    scale = min(1.0, _MOSAIC_SIDE / max(image.width * cols, image.height * rows))
    tile = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    sheet = Image.new("RGB", (tile.width * cols, tile.height * rows))
    for row in range(rows):
        for col in range(cols):
            sheet.paste(tile, (col * tile.width, row * tile.height))
    return sheet, cols, rows


def _marked(sheet: Image.Image, cols: int, rows: int, report: dict[str, Any]) -> Image.Image:
    """The mosaic with the tile borders drawn (red where a seam was found) and repeated spots circled."""
    out = sheet.copy()
    draw = ImageDraw.Draw(out)
    width, height = out.width // cols, out.height // rows
    shades = {"visible": (255, 64, 64), "doubtful": (255, 196, 0), "no_sign": (255, 255, 255)}
    line = max(2, out.width // 512)
    if "seam_left_right" in report:
        for col in range(1, cols):
            x = col * width
            for start in range(0, out.height, 24):
                draw.line([(x, start), (x, start + 10)], fill=shades[report["seam_left_right"]["status"]], width=line)
    if "seam_top_bottom" in report:
        for row in range(1, rows):
            y = row * height
            for start in range(0, out.width, 24):
                draw.line([(start, y), (start + 10, y)], fill=shades[report["seam_top_bottom"]["status"]], width=line)
    for x, y, w, h in report["spots"]["boxes"]:
        for row in range(rows):
            for col in range(cols):
                left, top = (col + x) * width, (row + y) * height
                grow_x, grow_y = 0.3 * w * width, 0.3 * h * height  # ring around the spot, not on it
                draw.ellipse([left - grow_x, top - grow_y, left + w * width + grow_x, top + h * height + grow_y],
                             outline=(0, 224, 255), width=line)
    return out


def _findings(report: dict[str, Any]) -> list[str]:
    lines = []
    for key, label in (("seam_left_right", "Esquerda/direita"), ("seam_top_bottom", "Cima/baixo")):
        if key in report:
            seam = report[key]
            ratio = f" (degrau na borda {seam['ratio']}× o de dentro)" if seam["ratio"] is not None else ""
            lines.append(f"{label}: {_SEAM_TEXT[seam['status']]}{ratio}.")
    light = report["brightness"]
    if light["status"] == "uneven":
        lines.append(
            f"Brilho desigual: esquerda→direita {light['left_to_right']:+.0f}, cima→baixo {light['top_to_bottom']:+.0f}, "
            f"centro−borda {light['centre_minus_border']:+.0f} (de 255). Pode ser sombra pintada ou o próprio material."
        )
    else:
        lines.append("Brilho parecido em toda a área.")
    if report["frame"]["status"] == "frame":
        lines.append("Há uma moldura na borda: a repetição vai desenhar uma grade.")
    if report["spots"]["status"] == "landmark":
        lines.append(f"{report['spots']['odd_areas']} trecho(s) muito diferente(s) do resto: vai aparecer repetido em fileira.")
    return lines


def _fixes(report: dict[str, Any], request: dict[str, Any] | None) -> list[str]:
    """One affirmative sentence per problem, to append to the next prompt."""
    fixes = []
    if report.get("seam_left_right", {}).get("status") == "visible":
        fixes.append("O desenho na borda direita continua exatamente o desenho da borda esquerda.")
    if report.get("seam_top_bottom", {}).get("status") == "visible":
        fixes.append("O desenho na borda de baixo continua exatamente o desenho da borda de cima.")
    if report["brightness"]["status"] == "uneven":
        fixes.append("A luz é plana e igual nos quatro lados e no centro.")
    if report["frame"]["status"] == "frame":
        fixes.append("A superfície vai até o limite do quadro, com o mesmo aspecto na borda e no meio.")
    if report["spots"]["status"] == "landmark":
        fixes.append("Todos os detalhes têm tamanho e contraste parecidos, espalhados por igual.")
    return fixes


def run(args: Any) -> dict[str, Any]:
    request = load_request(args.texture_request) if args.texture_request is not None else None
    out_dir: Path | None = args.out_dir
    if out_dir is not None:
        if out_dir.exists() and not out_dir.is_dir():
            raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"mode": "texture", "files": [], "warnings": []}

    def write_text(name: str, text: str) -> None:
        if out_dir is not None:
            path = resolve_output_path(out_dir, name, args.overwrite)
            path.write_text(text, encoding="utf-8")
            result["files"].append(str(path))

    if request is not None:
        result["prompt"] = prompt(request)
        result["warnings"] += request.get("material_warnings", [])
    if not args.images:
        if request is None:
            raise ValidationError("missing_input", "--texture needs one or more images, or --texture-request FILE.yaml.")
        write_text("prompt_textura.txt", result["prompt"])
        result["summary_pt"] = ["Prompt da textura pronto. Gere a imagem e rode de novo com --texture IMAGEM."]
        return result
    if len(args.images) > _MAX_IMAGES:
        raise ValidationError("too_many_images", f"At most {_MAX_IMAGES} textures at a time.")

    horizontal, vertical = _REPEATS[request["repeat"]] if request else (True, True)
    result["textures"] = []
    result["summary_pt"] = []
    fixes: list[str] = []
    for path in args.images:
        image, meta = load_and_prepare_image(path)
        if min(image.size) < MIN_SIDE:
            raise ValidationError("image_too_small", f"A texture needs at least {MIN_SIDE} pixels per side: {path.name}")
        rgb = np.asarray(image.convert("RGB"))
        report = measure_texture(rgb, horizontal=horizontal, vertical=vertical)
        entry: dict[str, Any] = {"file": path.name, "width": image.width, "height": image.height, **report}
        lines = _findings(report)
        entry["power_of_two"] = all(v & (v - 1) == 0 for v in image.size)
        if not entry["power_of_two"]:
            lines.append(f"Tamanho {image.width}×{image.height}: muitos jogos pedem potência de 2 (512, 1024, 2048).")
        if meta.get("has_alpha"):
            result["warnings"].append(f"{path.name}: has transparency; it was measured over a gray background.")
        if meta.get("lossy_input"):
            result["warnings"].append(f"{path.name}: lossy compression can blur or create steps at the edges.")
        if request and request["colors_rgb"]:
            step = max(1, int((rgb.shape[0] * rgb.shape[1] / 100_000) ** 0.5))
            lab = rgb_to_lab(rgb[::step, ::step].reshape(-1, 3))
            wanted = rgb_to_lab(np.array(request["colors_rgb"]))
            near = np.linalg.norm(lab[:, None, :] - wanted[None], axis=-1).min(axis=1) <= _COLOR_TOLERANCE_E76
            entry["near_requested_colors_pct"] = round(float(100.0 * near.mean()), 1)
            lines.append(f"{entry['near_requested_colors_pct']:.0f}% dos pixels estão perto das cores pedidas.")
        if out_dir is not None:
            sheet, cols, rows = _mosaic(image.convert("RGB"), horizontal, vertical)
            for name, picture in ((f"{path.stem}_mosaico.png", sheet), (f"{path.stem}_mosaico_marcado.png", _marked(sheet, cols, rows, report))):
                target = atomic_save_png(picture, resolve_output_path(out_dir, name, args.overwrite))
                result["files"].append(str(target))
        entry["findings_pt"] = lines
        result["textures"].append(entry)
        result["summary_pt"].append(f"{path.name}:")
        result["summary_pt"] += [f"  {line}" for line in lines]
        fixes += [f for f in _fixes(report, request) if f not in fixes]
    if request is not None and fixes:
        result["next_prompt"] = result["prompt"] + "Ajustes em relação à versão anterior: " + " ".join(fixes) + "\n"
        write_text("prompt_textura_proximo.txt", result["next_prompt"])
    elif fixes:
        result["prompt_fixes"] = fixes
    result["limits_pt"] = [
        "A emenda é medida pelo degrau de cor nas bordas; ritmo quebrado (um tijolo mais curto) só aparece no mosaico.",
        "Limites de decisão testados em texturas sintéticas, sem julgamento humano.",
        "Mapas de relevo (normal) e rugosidade não são gerados nem medidos.",
    ]
    write_text("textura_relatorio.json", loader_json(result))
    return result


def _power_of_two(value: int) -> int:
    """The nearest power of two, inside the sizes the converter writes."""
    lower = 1 << (max(1, value).bit_length() - 1)
    nearest = lower if value - lower < 2 * lower - value else 2 * lower
    return min(max(nearest, _MIN_OUTPUT_SIDE), _MAX_OUTPUT_SIDE)


def _output_size(width: int, height: int, wanted: int | None) -> tuple[int, int]:
    if wanted is None:
        return _power_of_two(width), _power_of_two(height)
    scale = wanted / max(width, height)
    return _power_of_two(round(width * scale)), _power_of_two(round(height * scale))


def _resize(rgb: np.ndarray, size: tuple[int, int], wrap: tuple[bool, bool]) -> Image.Image:
    """Resample keeping the borders continuous: the filter reads across the wrap instead of stopping there."""
    height, width = rgb.shape[:2]
    if (width, height) == size:
        return Image.fromarray(rgb)
    pad_x = min(width, 4 * max(1, width // size[0] + 1)) if wrap[0] else 0
    pad_y = min(height, 4 * max(1, height // size[1] + 1)) if wrap[1] else 0
    padded = np.pad(rgb, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)), mode="wrap")
    return Image.fromarray(padded).resize(size, Image.Resampling.LANCZOS, box=(pad_x, pad_y, pad_x + width, pad_y + height))


def convert(args: Any) -> dict[str, Any]:
    """Turn generated pictures into colour, height, normal and roughness files, saying which are guesses."""
    if not args.images:
        raise ValidationError("missing_input", "--texture-convert needs one or more images.")
    if len(args.images) > _MAX_IMAGES:
        raise ValidationError("too_many_images", f"At most {_MAX_IMAGES} textures at a time.")
    out_dir: Path | None = args.out_dir
    if out_dir is None:
        raise ValidationError("missing_out_dir", "--texture-convert writes files: give --out-dir DIR.")
    if out_dir.exists() and not out_dir.is_dir():
        raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {out_dir}")
    wanted = args.texture_size
    if wanted is not None and (not _MIN_OUTPUT_SIDE <= wanted <= _MAX_OUTPUT_SIDE or wanted & (wanted - 1)):
        raise ValidationError("bad_texture_size", f"--texture-size is a power of two from {_MIN_OUTPUT_SIDE} to {_MAX_OUTPUT_SIDE}.")
    if not 0.0 < args.normal_strength <= 10.0:
        raise ValidationError("bad_normal_strength", "--normal-strength goes from just above 0 to 10.")
    request = load_request(args.texture_request) if args.texture_request is not None else None
    repeat = _REPEATS[request["repeat"]] if request else (True, True)
    loaded = []
    for path in args.images:  # every input is read before the first file is written
        image, meta = load_and_prepare_image(path)
        if min(image.size) < MIN_SIDE:
            raise ValidationError("image_too_small", f"A texture needs at least {MIN_SIDE} pixels per side: {path.name}")
        loaded.append((path, image, meta))
    out_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {"mode": "texture_convert", "files": [], "warnings": [], "textures": [], "summary_pt": []}
    for path, image, meta in loaded:
        rgb = np.asarray(image.convert("RGB"))
        if meta.get("has_alpha"):
            result["warnings"].append(f"{path.name}: has transparency; it was put over gray and the output has none.")
        if meta.get("lossy_input"):
            result["warnings"].append(f"{path.name}: lossy compression becomes false relief in the estimated maps.")
        before = measure_texture(rgb, horizontal=repeat[0], vertical=repeat[1])
        if args.flatten_light:
            rgb = flatten_light(rgb)
        fix = [
            repeat[axis] and (args.seam == "fix" or (args.seam == "auto" and before.get(key, {}).get("status") in ("visible", "doubtful")))
            for axis, key in enumerate(_SEAM_KEYS)
        ]
        mixed = make_seamless(rgb, horizontal=fix[0], vertical=fix[1]) if any(fix) else rgb
        changed = round(float(100.0 * (np.abs(mixed.astype(np.int16) - rgb).max(axis=-1) > 8).mean()), 1)
        size = _output_size(image.width, image.height, wanted)
        # a side that still has a seam must not be read across by the filters
        wrap = tuple(bool(repeat[axis] and (fix[axis] or before.get(key, {}).get("status") == "no_sign"))
                     for axis, key in enumerate(_SEAM_KEYS))
        color = _resize(mixed, size, wrap)
        pixels = np.asarray(color)
        after = measure_texture(pixels, horizontal=repeat[0], vertical=repeat[1])
        height, has_relief = height_from_luma(pixels, wrap, invert=args.height_invert)
        normal = normals_from_height(height, wrap, args.normal_strength)
        flipped = normal.copy()
        flipped[..., 1] = 255 - flipped[..., 1]
        sheet, _cols, _rows = _mosaic(color, *repeat)

        written: dict[str, dict[str, str]] = {}
        for key, suffix, picture, status in (
            ("color", "cor", color, "resampled from the input" if size != image.size else "input pixels"),
            ("height", "altura_estimada", Image.fromarray(np.rint(height * 65535.0).astype(np.uint16)), "estimate from brightness"),
            ("normal_opengl", "normal_opengl_estimada", Image.fromarray(normal), "estimate from brightness"),
            ("normal_directx", "normal_directx_estimada", Image.fromarray(flipped), "estimate from brightness"),
            ("roughness", "rugosidade_palpite", Image.fromarray(roughness_guess(pixels, wrap)), "placeholder guess"),
            ("mosaic", "mosaico", sheet, "preview"),
        ):
            target = atomic_save_png(picture, resolve_output_path(out_dir, f"{path.stem}_{suffix}.png", args.overwrite))
            written[key] = {"file": target.name, "status": status}
            result["files"].append(str(target))

        lines = [f"Tamanho: {image.width}×{image.height} → {size[0]}×{size[1]}."]
        if abs((size[0] / size[1]) / (image.width / image.height) - 1.0) > 0.02:
            lines.append("A proporção mudou para caber em potência de 2: a imagem foi esticada.")
        for key, label in _SEAM_KEYS.items():
            if key in before:
                lines.append(f"Emenda {label}: {_SEAM_TEXT[before[key]['status']]} → {_SEAM_TEXT[after[key]['status']]}.")
        if any(fix):
            lines.append(f"A mistura para tirar a emenda mudou {changed:.0f}% dos pixels. Confira o mosaico: "
                         "em padrão regular (tijolo, ladrilho) ela duplica linhas.")
        if after["brightness"]["status"] == "uneven" and not args.flatten_light:
            lines.append("O brilho é desigual e vai aparecer na repetição: --flatten-light tenta tirar.")
        if not has_relief:
            lines.append("Sem variação de brilho suficiente: altura e normal saíram planas.")
        lines.append("Altura e normal são estimativas pelo brilho (claro = alto); rugosidade é um palpite.")
        entry = {
            "file": path.name, "width": size[0], "height": size[1], "outputs": written,
            "seam_fixed": {"left_right": bool(fix[0]), "top_bottom": bool(fix[1])}, "changed_pixels_pct": changed,
            "before": before, "after": after, "findings_pt": lines,
        }
        result["textures"].append(entry)
        result["summary_pt"] += [f"{path.name}:", *(f"  {line}" for line in lines)]

    result["parameters"] = {"texture_size": wanted, "seam": args.seam, "flatten_light": bool(args.flatten_light),
                            "normal_strength": args.normal_strength, "height_invert": bool(args.height_invert)}
    result["limits_pt"] = [
        "Uma imagem só não traz profundidade: tinta escura vira buraco e sombra pintada vira relevo.",
        "Se o rejunte é mais claro que o tijolo, use --height-invert.",
        "A rugosidade é um valor de partida para ajustar à mão; metalicidade e oclusão não são geradas.",
        "A cor sai como veio: luz pintada na imagem continua nela.",
        "Testado em superfícies sintéticas, sem julgamento humano nem importação em um motor.",
    ]
    target = resolve_output_path(out_dir, "textura_conversao.json", args.overwrite)
    target.write_text(loader_json(result), encoding="utf-8")
    result["files"].append(str(target))
    return result


def loader_json(payload: dict[str, Any]) -> str:
    from via.core import dumps_strict_json

    return dumps_strict_json(payload) + "\n"
