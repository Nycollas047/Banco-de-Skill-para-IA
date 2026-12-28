"""``--scenelang``: turn a scene into a prompt, then check the generated picture against the same scene.

SceneLang says what was asked for. VIA measures the picture inside the boxes where each element was
*found*, never inside the boxes that were requested.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.semantic_roi import measure_region
from via.bridge import loader
from via.core import (
    ValidationError,
    atomic_save_png,
    dumps_strict_json,
    load_and_prepare_image,
    resolve_output_path,
    to_luma,
)

_SEEN = ("localizada", "parcial")
_BRIGHT_MARGIN = 0.02  # luma, 0..1
_SATURATION_MARGIN = 0.03
_MIN_VALUE = 0.2 * 255
_BEATEN_LIMIT_PCT = 2.0
_MAX_CORRECTIONS = 12
_MEASURE_SIDE = 1600


def _out_dir(args: Any) -> Path | None:
    out = args.out_dir
    if out is not None:
        if out.exists() and not out.is_dir():
            raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {out}")
        out.mkdir(parents=True, exist_ok=True)
    return out


def _writer(args: Any, result: dict[str, Any]):
    out = _out_dir(args)

    def write(name: str, text: str) -> None:
        if out is not None:
            path = resolve_output_path(out, name, args.overwrite)
            path.write_text(text, encoding="utf-8")
            result["files"].append(str(path))

    return out, write


def _source(result: dict[str, Any]) -> None:
    record = loader.vendored_record()
    result["scenelang_commit"] = record["commit"][:7]


def plan(args: Any) -> dict[str, Any]:
    """Without a picture: validate, check the layout and write the prompt, the guide and the box request."""
    scene, warnings = loader.load_scene(args.scenelang)
    compile_mod, locate = loader.scenelang("compile"), loader.scenelang("locate")
    assertions, losses = loader.scenelang("assertions"), loader.scenelang("loss")
    result: dict[str, Any] = {"mode": "scene_plan", "scene": scene.name, "files": [], "warnings": [w["message"] for w in warnings]}
    _source(result)
    out, write = _writer(args, result)

    layout = [{"assert": r.raw, "ok": r.ok, "detail": r.detail} for r in assertions.evaluate_all(scene)]
    items = losses.report(scene, "prose")
    result["layout_checks"] = layout
    result["prompt"] = compile_mod.to_prose(scene)
    result["not_carried_by_text"] = [str(i) for i in items if i.level not in ("preserved", "meta")]
    result["box_request"] = locate.form(scene)
    write("prompt.txt", result["prompt"])
    write("pedido_caixas.txt", result["box_request"])
    if out is not None:
        pack = loader.scenelang("pack")
        # build in a private folder, then copy only what is needed to collision-safe names
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            try:
                packed = pack.pack_result(scene, loader.read_text(args.scenelang, "Scene file"), tmp, "guide", None, 1024, "blocks")
            except RuntimeError as exc:  # no SVG to PNG converter on this machine; the prompt does not need one
                result["warnings"].append(f"guia.png não foi desenhado: {exc}.")
            else:
                result["warnings"] += packed["warnings"]
                guide = Path(tmp) / "guia.png"
                if guide.is_file():
                    with Image.open(guide) as picture:
                        result["files"].append(str(atomic_save_png(picture.copy(), resolve_output_path(out, "guia.png", args.overwrite))))

    failed = [c for c in layout if not c["ok"]]
    summary = [f"Cena: {scene.name} ({len(scene.entities)} elementos)."]
    if failed:
        summary.append(f"A própria cena se contradiz em {len(failed)} regra(s); ajuste antes de gerar:")
        summary += [f"  {c['assert']}: {c['detail']}" for c in failed[:8]]
    else:
        summary.append(f"Regras de layout da cena: {len(layout)} conferidas, todas coerentes.")
    if result["not_carried_by_text"]:
        summary.append(f"O texto sozinho não carrega {len(result['not_carried_by_text'])} parte(s) da cena (lista no relatório).")
    summary.append("Gere a imagem com o prompt, marque as caixas pedidas e rode de novo com a imagem e --boxes.")
    result["summary_pt"] = summary
    write("cena_plano.json", dumps_strict_json(result) + "\n")
    return result


def _box_mask(box: tuple[float, ...], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    x, y, w, h = box
    mask = np.zeros(shape, dtype=bool)
    mask[int(y * height) : max(int(y * height) + 1, round((y + h) * height)),
         int(x * width) : max(int(x * width) + 1, round((x + w) * width))] = True
    return mask


def _measure_entities(rgb: np.ndarray, scene: Any, located: list[Any]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    luma = to_luma(rgb)
    valid = np.ones(luma.shape, dtype=bool)
    rows, masks = [], {}
    for found in located:
        row: dict[str, Any] = {"id": found.id, "label": scene.by_id[found.id].label, "state": found.status, "reason": found.reason,
                               "asked_box": [round(float(v), 4) for v in found.declared],
                               "found_box": [round(float(v), 4) for v in found.measured] if found.measured else None,
                               "measures": None}
        if found.status in _SEEN and found.measured:
            masks[found.id] = _box_mask(found.measured, luma.shape)
            row["measures"] = measure_region(rgb, luma, masks[found.id], valid)
        rows.append(row)
    return rows, masks


def _standout_checks(rgb: np.ndarray, scene: Any, masks: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Entities declared ``brightness: max`` or ``saturation: max``: how much of the rest of the picture beats them.

    The comparison is against every pixel outside the element's box, not against other boxes: a neighbour's box
    holds background too, and naming it as the rival would be a guess.
    """
    luma = to_luma(rgb)
    peak = rgb.max(axis=2).astype(np.float32)
    saturation = np.divide(peak - rgb.min(axis=2), peak, out=np.zeros_like(peak), where=peak > 0)
    saturation[peak < _MIN_VALUE] = 0.0  # noise in near black reads as saturated
    checks = []
    for attribute, values, percentile, margin, word in (
        ("brightness", luma, 95, _BRIGHT_MARGIN, "brilhante"),
        ("saturation", saturation, 90, _SATURATION_MARGIN, "saturado"),
    ):
        for entity in scene.entities:
            if getattr(entity, attribute) != "max":
                continue
            check = {"check": f"{attribute}_max({entity.id})", "label": entity.label, "status": "not_verifiable", "detail": ""}
            mine = masks.get(entity.id)
            if mine is None or (~mine).sum() < 64:
                check["detail"] = "falta a caixa deste elemento"
            else:
                level = float(np.percentile(values[mine], percentile))
                above = ~mine & (values > level + margin)
                share = 100.0 * float(above.sum()) / float((~mine).sum())
                check["status"] = "measured_pass" if share <= _BEATEN_LIMIT_PCT else "measured_fail"
                check["detail"] = f"{share:.1f}% do resto da imagem está mais {word} que {entity.id}"
                if check["status"] == "measured_fail":
                    where = sorted(((int((above & m).sum()), k) for k, m in masks.items() if k != entity.id), reverse=True)
                    where = [k for count, k in where[:2] if count > 0.2 * above.sum()]
                    if where:
                        check["detail"] += f", em parte dentro das caixas de {' e '.join(where)}"
                check["sentence"] = f"Faça {entity.label} o elemento mais {word} da imagem, com todo o resto mais discreto."
            checks.append(check)
    return checks


def _overlay(image: Image.Image, rows: list[dict[str, Any]], failed_ids: set[str]) -> Image.Image:
    """Requested boxes dashed, found boxes solid (red when the element is named by a failed check)."""
    out = image.convert("RGB")
    if max(out.size) > 1600:
        out.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(out)
    width, height = out.size
    line = max(2, width // 400)
    from via.render import load_font

    font = load_font(max(12, width // 70))

    def corners(box):
        x, y, w, h = box
        return x * width, y * height, (x + w) * width - 1, (y + h) * height - 1

    for row in rows:
        left, top, right, bottom = corners(row["asked_box"])
        for x in np.arange(left, right, 16):
            draw.line([(x, top), (min(x + 8, right), top)], fill=(255, 255, 255), width=1)
            draw.line([(x, bottom), (min(x + 8, right), bottom)], fill=(255, 255, 255), width=1)
        for y in np.arange(top, bottom, 16):
            draw.line([(left, y), (left, min(y + 8, bottom))], fill=(255, 255, 255), width=1)
            draw.line([(right, y), (right, min(y + 8, bottom))], fill=(255, 255, 255), width=1)
        if row["found_box"]:
            shade = (255, 72, 72) if row["id"] in failed_ids else (64, 224, 128)
            box = corners(row["found_box"])
            draw.rectangle(box, outline=shade, width=line)
            tag = draw.textbbox((box[0] + line, box[1] + line), row["id"], font=font)
            draw.rectangle(tag, fill=(0, 0, 0))
            draw.text((box[0] + line, box[1] + line), row["id"], fill=shade, font=font)
    return out


def _presence_checks(path: Path | None, scene: Any, boxes: dict[str, Any] | None, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An element marked ``null`` did not appear. It is listed again, as passed, only to close an earlier failure."""
    missing_before: set[str] = set()
    if path is not None:
        try:
            before = json.loads(loader.read_text(path, "Previous round report"))
            missing_before = {c["check"] for c in before["checks"] if c["status"] == "measured_fail" and c["check"].startswith("presente(")}
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
            raise ValidationError("bad_report", f"{path.name} is not a report written by --scenelang.") from exc
    out = []
    for row in rows:
        name, element = f"presente({row['id']})", scene.by_id[row["id"]]
        if boxes is not None and row["id"] in boxes and boxes[row["id"]] is None:
            out.append({"check": name, "status": "measured_fail", "detail": "quem olhou a imagem informou que não aparece",
                        "by": "observer", "sentence": f"Inclua {element.label} na imagem: {scene.by_id[row['id']].desc or element.label}."})
        elif name in missing_before and row["state"] in _SEEN:
            out.append({"check": name, "status": "measured_pass", "detail": "apareceu nesta rodada", "by": "observer"})
    return out


def _previous(path: Path, checks: list[dict[str, Any]]) -> dict[str, list[str]]:
    try:
        before = json.loads(loader.read_text(path, "Previous round report"))
        old = {c["check"]: c["status"] for c in before["checks"]}
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValidationError("bad_report", f"{path.name} is not a report written by --scenelang.") from exc
    out: dict[str, list[str]] = {"fixed": [], "broke": [], "still_failing": [], "not_measured_now": []}
    now = {c["check"]: c["status"] for c in checks}
    for name, status in old.items():
        current = now.get(name, "not_verifiable")
        if current == "not_verifiable" and status != "not_verifiable":
            out["not_measured_now"].append(name)
        elif status == "measured_fail" and current == "measured_pass":
            out["fixed"].append(name)
        elif status == "measured_pass" and current == "measured_fail":
            out["broke"].append(name)
        elif status == current == "measured_fail":
            out["still_failing"].append(name)
    return out


def check(args: Any) -> dict[str, Any]:
    """With the generated picture: what was met, how each element looks, and the next prompt."""
    # SceneLang's own image measures import SciPy, the same "image" extra it declares
    if importlib.util.find_spec("scipy") is None:
        raise ValidationError("missing_dependency", "Checking a picture against a scene needs scipy: pip install scipy.")
    scene, warnings = loader.load_scene(args.scenelang)
    boxes = loader.load_boxes(args.boxes, scene) if args.boxes is not None else None
    path = args.images[0]
    image, meta = load_and_prepare_image(path)
    correct, compile_mod = loader.scenelang("correct"), loader.scenelang("compile")
    evalform, validate = loader.scenelang("evalform"), loader.scenelang("validate")
    result: dict[str, Any] = {"mode": "scene_check", "scene": scene.name, "image": path.name, "files": [],
                              "warnings": [w["message"] for w in warnings]}
    _source(result)

    # boxes are fractions, so everything that does not count exact pixels can run on a smaller copy
    small = image.convert("RGB")
    if max(small.size) > _MEASURE_SIDE:
        small.thumbnail((_MEASURE_SIDE, _MEASURE_SIDE), Image.Resampling.BOX)
        result["warnings"].append(f"Element measures were taken on a {small.width}x{small.height} copy.")
    if not scene.data.get("verify"):  # no pixel-exact verifier declared: locating by color can use the copy too
        picture = small
    elif meta.get("has_alpha"):
        with Image.open(path) as original:
            picture = original.convert("RGBA")
    else:
        picture = image.convert("RGB")
    measured = correct.measure_full(scene, picture, boxes, use_cache=False)

    rgb = np.asarray(small)
    rows, masks = _measure_entities(rgb, scene, measured.located)
    standout = _standout_checks(rgb, scene, masks)
    presence = _presence_checks(args.previous_round, scene, boxes, rows)
    checks = [{key: c[key] for key in ("check", "status", "detail", "by")} for c in presence]
    checks += [{"check": f.check, "status": "measured_pass" if f.ok else "measured_fail", "detail": f.detail, "by": "scenelang"}
              for f in measured.findings]
    checks += [{"check": c["check"], "status": c["status"], "detail": c["detail"], "by": "via"} for c in standout]
    checks += [{"check": str(raw), "status": "not_verifiable", "detail": "falta a caixa de algum elemento citado", "by": "scenelang"}
               for raw in measured.skipped_asserts]
    result["elements"], result["checks"] = rows, checks

    new_scene, scene_plan = correct.next_scene_plan(scene, measured.findings, measured.items, path.name)
    extra = [c["sentence"] for c in presence + standout if c["status"] == "measured_fail"]
    if extra:
        kept = [c for c in new_scene.get("corrections", []) if c not in extra]
        new_scene["corrections"] = (extra + kept)[:_MAX_CORRECTIONS]
    text = evalform.dump_scene(new_scene)
    diagnostics, next_scene, _ = validate.load_text(text, base_dir=args.scenelang.resolve().parent)
    result["corrections"] = list(new_scene.get("corrections", []))
    result["deferred"] = [f"{s.check}: {s.reason}" if hasattr(s, "reason") else str(s) for s in scene_plan.deferred]
    out, write = _writer(args, result)
    if next_scene is not None:
        result["next_prompt"] = compile_mod.to_prose(next_scene)
        write("cena.next.yaml", text)
        write("prompt_proximo.txt", result["next_prompt"])
    else:
        result["warnings"].append("The next-round scene did not validate; no next prompt: " + "; ".join(d.message for d in diagnostics[:3]))
    if args.previous_round is not None:
        result["since_previous_round"] = _previous(args.previous_round, checks)

    failed = [c for c in checks if c["status"] == "measured_fail"]
    failed_ids = {e.id for e in scene.entities for c in failed if f"({e.id}" in c["check"] or f" {e.id}" in c["check"]}
    if out is not None:
        target = resolve_output_path(out, f"{path.stem}_marcacao.png", args.overwrite)
        result["files"].append(str(atomic_save_png(_overlay(image, rows, failed_ids), target)))

    passed = sum(c["status"] == "measured_pass" for c in checks)
    unknown = sum(c["status"] == "not_verifiable" for c in checks)
    seen = sum(r["state"] in _SEEN for r in rows)
    summary = [f"Cena: {scene.name}. Elementos localizados: {seen} de {len(rows)}.",
               f"Regras: {passed} cumpridas, {len(failed)} não cumpridas, {unknown} sem como medir."]
    summary += [f"  Não cumprida: {c['check']} ({c['detail']})" for c in failed[:8]]
    if seen < len(rows) and boxes is None:
        summary.append("Sem --boxes, só dá para localizar o que tem cor de assinatura. Marque as caixas para medir o resto.")
    if "since_previous_round" in result:
        since = result["since_previous_round"]
        summary.append(f"Desde a rodada anterior: {len(since['fixed'])} corrigida(s), {len(since['broke'])} piorou(aram), "
                       f"{len(since['still_failing'])} continua(m), {len(since['not_measured_now'])} deixou(aram) de ser medida(s).")
    if meta.get("lossy_input"):
        result["warnings"].append("Lossy compression can shift color and brightness measures.")
    result["summary_pt"] = summary
    result["limits_pt"] = [
        "Caixas são retângulos: a medida de um elemento inclui o fundo que cai dentro dela.",
        "As posições valem o que valem as caixas marcadas; quem marcou foi o modelo ou a pessoa, a VIA não reconhece objetos.",
        "Regra sem instrumento ou sem caixa fica como 'sem como medir', nunca como cumprida.",
    ]
    write("cena_relatorio.json", dumps_strict_json(result) + "\n")
    return result


def run(args: Any) -> dict[str, Any]:
    if not args.images:
        for flag, value in (("--boxes", args.boxes), ("--previous-round", args.previous_round)):
            if value is not None:
                raise ValidationError("unsupported_option", f"{flag} needs the generated image.")
        return plan(args)
    if len(args.images) > 1:
        raise ValidationError("unsupported_option", "--scenelang checks one generated image at a time.")
    return check(args)
