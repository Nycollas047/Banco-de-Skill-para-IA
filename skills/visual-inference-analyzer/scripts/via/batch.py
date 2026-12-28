"""Compare two folders of captures, or two saved reports, scene by scene.

Every scene goes through the normal two-image analysis; this module only pairs the files and lays
the results side by side. A difference of whole-frame figures is shown only when the pair is the
same scene, or the caller declares the camera did not move.
"""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path
from typing import Any

from via.core import ValidationError, atomic_write_json, dumps_strict_json, ensure_not_input
from via.evidence_verifier import load_report

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# measurement id -> (Portuguese label, English label)
METRICS = {
    "photometric.crushed_blacks_pct": ("Preto total (%)", "Crushed blacks (%)"),
    "photometric.blown_highlights_pct": ("Branco estourado (%)", "Blown highlights (%)"),
    "tone.median_delta": ("Mudança de brilho típico", "Median brightness change"),
    "photometric.effective_contrast_p99_p01": ("Contraste (0 a 1)", "Contrast (0-1)"),
    "photometric.mean_saturation": ("Saturação (0 a 1)", "Saturation (0-1)"),
    "photometric.normalized_warmth_index": ("Cor quente(+) ou fria(-)", "Warm(+) / cool(-)"),
    "color.banding_staircase_pct": ("Degraus em degradê (%)", "Banding area (%)"),
    "sharpness.blur_score": ("Suavidade (0 a 100)", "Softness (0-100)"),
    "vignette.corner_to_center_ratio": ("Brilho dos cantos / centro", "Corner / centre brightness"),
}
_VERDICTS = {
    "comparable": ("mesma cena, pode comparar", "same shot, comparable"),
    "not_pixel_comparable": ("mesma cena, mas os pixels não batem (câmera, objetos ou luz mudaram)", "same content, but pixels do not match (camera, objects or light changed)"),
    "not_matched": ("não parecem a mesma cena", "do not look like the same shot"),
    "insufficient_data": ("imagem insuficiente", "insufficient data"),
}


def _images(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise ValidationError("not_a_folder", f"Not a folder: {folder}")
    found: dict[str, Path] = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            if path.stem in found:
                raise ValidationError("duplicate_scene", f"Two files named '{path.stem}' in {folder}.")
            found[path.stem] = path
    return found


def _values(report: dict[str, Any], image: str) -> dict[str, float]:
    out = {}
    for entry in report.get("measurements", []):
        owner, _, name = entry["id"].partition(":")
        value = entry["value"]
        if owner == image and name in METRICS and isinstance(value, (int, float)) and entry["reliability"]["level"] != "insufficient":
            out[name] = value
    return out


def _alerts(report: dict[str, Any], image: str) -> dict[str, str]:
    return {
        d["id"].partition(":")[2]: d.get("severity")
        for d in report.get("diagnostics", []) if d["id"].partition(":")[0] == image
    }


def scene_row(
    name: str, before: dict[str, Any], before_id: str, after: dict[str, Any], after_id: str,
    verdict: str | None, same_camera: bool,
) -> dict[str, Any]:
    """One scene: every headline figure before and after, and which alerts appeared or went away."""
    a, b = _values(before, before_id), _values(after, after_id)
    deltas_allowed = verdict is None or verdict in ("comparable", "not_pixel_comparable") or (
        same_camera and verdict == "not_matched"
    )
    metrics = {}
    for key in METRICS:
        if key == "tone.median_delta":
            value = b.get(key)
            if value is not None:
                metrics[key] = {"before": None, "after": None, "delta": value}
            continue
        if key in a or key in b:
            delta = round(b[key] - a[key], 4) if deltas_allowed and key in a and key in b else None
            metrics[key] = {"before": a.get(key), "after": b.get(key), "delta": delta}
    old, new = _alerts(before, before_id), _alerts(after, after_id)
    pair_notes = {k: v for k, v in new.items() if k.startswith("FID-")}  # about the comparison, not the picture
    new = {k: v for k, v in new.items() if k not in pair_notes}
    return {
        "scene": name, "comparability": verdict, "deltas_shown": deltas_allowed, "metrics": metrics,
        "new_alerts": {k: v for k, v in new.items() if k not in old},
        "resolved_alerts": {k: v for k, v in old.items() if k not in new},
        "kept_alerts": sorted(set(old) & set(new)),
        "changed_alerts": {k: [old[k], new[k]] for k in sorted(set(old) & set(new)) if old[k] != new[k]},
        "pair_notes": pair_notes,
        "camera_vouched": same_camera,
    }


def _auto_regions(reference: Path, folder: Path) -> Path | None:
    """Colour areas of the reference, saved as a --regions file. Not object recognition."""
    import numpy as np
    from PIL import Image

    from via.analyzers.region_tools import propose_regions
    from via.core import load_and_prepare_image

    image, _ = load_and_prepare_image(reference)
    items = []
    for index, proposal in enumerate(propose_regions(image), start=1):
        mask = Image.fromarray(proposal["mask"].astype(np.uint8) * 255)
        mask = mask.resize((mask.width * 4, mask.height * 4), Image.Resampling.NEAREST)
        rgb = "-".join(str(int(v)) for v in proposal["mean_rgb"])
        box = proposal["box_pct"]
        height = "alto" if box[1] + box[3] / 2 < 34 else "baixo" if box[1] + box[3] / 2 > 66 else "meio"
        file = folder / f"area_{index}.png"
        mask.save(file)
        items.append({"name": f"area{index}_{height}_rgb{rgb}", "mask": file.name})
    if not items:
        return None
    target = ensure_not_input(folder / "regions.json")
    target.write_text(json.dumps({"regions": items}), encoding="utf-8")
    return target


def _same_shape(a: Path, b: Path) -> bool:
    """Whether two files have the same aspect ratio, so one mask fits both."""
    from via.core import load_and_prepare_image

    (w1, h1), (w2, h2) = (load_and_prepare_image(p)[0].size for p in (a, b))
    return abs(w1 / h1 - w2 / h2) / (w1 / h1) <= 0.02


def _where(before: Path, after: Path) -> dict[str, Any]:
    """Areas that changed most, so that equal averages do not hide a local loss."""
    import numpy as np

    from via.analyzers.local_change import local_changes
    from via.core import load_and_prepare_image

    first, second = (np.asarray(load_and_prepare_image(p)[0].convert("RGB")) for p in (before, after))
    return local_changes(first, second)


def _region_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    values: dict[tuple[str, str], dict[str, float]] = {}
    for entry in report.get("measurements", []):
        owner, _, name = entry["id"].partition(":")
        if not name.startswith("region."):
            continue
        _, region, metric = name.split(".", 2)
        if metric in ("luma_mean", "saturation_mean"):
            values.setdefault((region, metric), {})[owner] = entry["value"]
    return [
        {"region": r, "metric": m, "before": v["img1"], "after": v["img2"], "delta": round(v["img2"] - v["img1"], 4)}
        for (r, m), v in values.items() if "img1" in v and "img2" in v
    ]


def compare_dirs(
    before: Path, after: Path, *, passthrough: list[str], same_camera: bool, scene: str | None,
    out_dir: Path | None, auto_regions: bool, same_camera_only: list[str] | None = None,
    analyzers: str = "all",
) -> dict[str, Any]:
    from via.cli import main
    from via.scene import SCENES

    scene_map: dict[str, str] = {}
    if scene and scene not in SCENES:
        try:
            scene_map = json.loads(Path(scene).read_text(encoding="utf-8"))
            bad = [v for v in scene_map.values() if v not in SCENES]
        except (OSError, ValueError, AttributeError) as exc:
            raise ValidationError("bad_scene", f"--scene takes {', '.join(SCENES)} or a JSON file of name to scene: {exc}") from exc
        if bad:
            raise ValidationError("bad_scene", f"Unknown scene(s) in the file: {', '.join(map(str, bad))}.")
        scene = None
    a, b = _images(before), _images(after)
    names = [n for n in a if n in b]
    if not names:
        raise ValidationError("no_matching_files", "No file name appears in both folders (extensions may differ).")
    unknown = [n for n in same_camera_only or [] if n not in names]
    if unknown:
        raise ValidationError("bad_scene_names", f"--same-camera-only names no scene in both folders: {', '.join(unknown)}.")
    # The table always needs these; anything asked for on top lands in each scene's own report.
    needed = ["all", "tone", "chroma", "vignette"]
    analyzer_list = ",".join(dict.fromkeys(needed + [a.strip() for a in analyzers.split(",") if a.strip()]))
    rows, errors = [], {}
    for name in names:
        with tempfile.TemporaryDirectory() as temp:
            work = out_dir / name if out_dir else Path(temp)
            work.mkdir(parents=True, exist_ok=True)
            report_path = work / "report.json"
            argv = [str(a[name]), str(b[name]), "--analyzers", analyzer_list, "--report", str(report_path),
                    "--summary", "--overwrite", *passthrough]
            vouched = same_camera or name in (same_camera_only or [])
            if vouched and "--same-camera" not in argv:
                argv.append("--same-camera")
            chosen = scene_map.get(name, scene)
            if chosen:
                argv += ["--scene", chosen]
            if out_dir:
                argv += ["--out-dir", str(work), "--maps", "before_after,diff"]
            regions_note = None
            if auto_regions:
                try:
                    same = _same_shape(a[name], b[name])
                    regions = _auto_regions(a[name], work) if same else None
                    if not same:
                        regions_note = "different aspect ratios"
                except (ValidationError, ValueError, OSError):
                    regions = None
                if regions:
                    argv += ["--regions", str(regions)]
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                code = main(argv)
            if code != 0:
                errors[name] = printed.getvalue().strip()[-400:]
                continue
            report = load_report(report_path)
        verdicts = [c["comparability"]["verdict"] for c in report.get("comparisons", [])]
        verdict = verdicts[0] if verdicts else "insufficient_data"
        row = scene_row(name, report, "img1", report, "img2", verdict, vouched)
        row["declared_scene"] = chosen
        if verdict in ("comparable", "not_pixel_comparable") or vouched:
            row["local_changes"] = _where(a[name], b[name])
        if regions_note:
            row["regions_note"] = regions_note
        if auto_regions and (verdict == "comparable" or vouched):
            row["regions"] = _region_rows(report)
        rows.append(row)
    return {
        "before": str(before), "after": str(after), "same_camera_declared": same_camera, "scenes": rows,
        "errors": errors,
        "only_before": sorted(set(a) - set(b)), "only_after": sorted(set(b) - set(a)),
    }


def diff_reports(before: Path, after: Path, *, same_camera: bool) -> dict[str, Any]:
    """Same table from two files written by --report. Their images are matched by position."""
    old, new = load_report(before), load_report(after)
    ids_old = [i["id"] for i in old.get("input", []) if i["id"].startswith("img")]
    ids_new = [i["id"] for i in new.get("input", []) if i["id"].startswith("img")]
    if not ids_old or len(ids_old) != len(ids_new):
        raise ValidationError("reports_differ", "Both reports need the same number of analyzed images, at least one.")
    names = {i["id"]: i.get("name") or i["id"] for i in new["input"]}
    rows = [scene_row(names[x], old, x, new, x, None, same_camera) for x in ids_old]
    return {
        "before": str(before), "after": str(after), "same_camera_declared": same_camera, "scenes": rows,
        "errors": {}, "only_before": [], "only_after": [],
        "note": "Saved reports carry no check that both show the same shot.",
    }


def _number(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def markdown(result: dict[str, Any], lang: str = "pt") -> str:
    """A table a person can read, one block per scene."""
    pt = lang != "en"
    col = 0 if pt else 1
    lines = ["# Comparação antes × depois" if pt else "# Before vs after", ""]
    if result["same_camera_declared"]:
        lines += [
            "> Você declarou que a câmera é a mesma. A ferramenta não conferiu isso." if pt
            else "> Same camera was declared by you; the tool did not check it.", "",
        ]
    for row in result["scenes"]:
        lines.append(f"## {row['scene']}")
        if row["comparability"]:
            lines.append(("Situação do par: " if pt else "Pair: ") + _VERDICTS.get(row["comparability"], (row["comparability"],) * 2)[col])
        if row["comparability"] == "not_matched" and row.get("camera_vouched"):
            lines.append(
                "> Atenção: você declarou a mesma câmera, mas as estruturas não batem. Confira se é o mesmo instante; se não for, ignore as diferenças." if pt
                else "> Warning: you declared the same camera, but the structures do not match. Check that it is the same instant; if not, ignore the changes."
            )
        if row.get("declared_scene"):
            lines.append(("Tipo de cena informado: " if pt else "Declared scene: ") + row["declared_scene"])
        if row["comparability"] == "insufficient_data":
            lines.append(
                "Diferenças não calculadas: use o mesmo tamanho e o mesmo recorte nas duas imagens." if pt
                else "Differences not computed: use the same size and crop for both images."
            )
        elif not row["deltas_shown"]:
            lines.append(
                "Diferenças não calculadas. Se a câmera era a mesma, use `--same-camera`." if pt
                else "Differences not computed. If the camera did not move, use --same-camera."
            )
        lines += ["", "| Medida | Antes | Depois | Diferença |" if pt else "| Measure | Before | After | Change |", "|---|---|---|---|"]
        for key, m in row["metrics"].items():
            lines.append(f"| {METRICS[key][col]} | {_number(m['before'])} | {_number(m['after'])} | {_number(m['delta'], True)} |")
        lines.append("")
        where = row.get("local_changes")
        if where and where["measurable"]:
            from via.analyzers.local_change import sentence

            if where["areas"]:
                lines.append("**Onde mudou** (abra a imagem e olhe ali, mesmo que a tabela pareça igual):" if pt
                             else "**Where it changed** (open the picture and look there, even if the table looks equal):")
                lines += ["", *(f"- {sentence(area)}" for area in where["areas"]), ""]
            else:
                lines += ["Nenhuma área mudou de forma visível." if pt else "No area changed visibly.", ""]
        for field, label in (("new_alerts", ("Alertas novos", "New alerts")), ("resolved_alerts", ("Alertas que sumiram", "Resolved alerts"))):
            if row[field]:
                lines.append(f"- {label[col]}: " + ", ".join(f"{k} ({v})" for k, v in row[field].items()))
        if row["changed_alerts"]:
            lines.append(f"- {'Alertas que mudaram de gravidade' if pt else 'Alerts that changed severity'}: "
                         + ", ".join(f"{k} ({x} → {y})" for k, (x, y) in row["changed_alerts"].items()))
        if row["pair_notes"]:
            lines.append(f"- {'Avisos sobre a comparação' if pt else 'Notes on the comparison'}: " + ", ".join(f"{k} ({v})" for k, v in row["pair_notes"].items()))
        if row.get("regions_note"):
            lines.append(
                "- Áreas não comparadas: as duas imagens têm proporções diferentes." if pt
                else "- Areas not compared: the two images have different aspect ratios."
            )
        for region in row.get("regions", []):
            if abs(region["delta"]) >= 0.02:
                what = ("brilho" if region["metric"] == "luma_mean" else "saturação") if pt else region["metric"]
                lines.append(f"- {region['region']}: {what} {region['delta']:+.3f}")
        lines.append("")
    passes = result.get("gpu_passes")
    if passes:
        tables = ([("Geral" if pt else "Overall", passes["overall"])] if "overall" in passes else []) + list(passes.get("scenes", {}).items())
        for title, table in tables:
            lines += [f"## {'Tempo de GPU informado' if pt else 'Declared GPU time'} — {title}", "",
                      "| Passe | Antes (ms) | Depois (ms) | Diferença (ms) |" if pt else "| Pass | Before (ms) | After (ms) | Change (ms) |",
                      "|---|---|---|---|"]
            for p in table["passes"]:
                lines.append(f"| {p['pass']} | {_number(p['reference_ms'])} | {_number(p['candidate_ms'])} | {_number(p['delta_ms'], True)} |")
            lines.append("")
        lines += [
            "> Os tempos vêm do seu arquivo, não das imagens. Só dá para ligar uma mudança visual a um passe se você mudou apenas aquele efeito."
            if pt else "> " + passes["note"], "",
        ]
    for name, message in result["errors"].items():
        lines.append(f"- {'Erro em' if pt else 'Error in'} {name}: {message}")
    for field, label in (("only_before", ("Só na pasta antes", "Only before")), ("only_after", ("Só na pasta depois", "Only after"))):
        if result[field]:
            lines.append(f"- {label[col]}: {', '.join(result[field])}")
    lines += [
        "", "Os números são medições da imagem, não uma nota de qualidade. Os alertas são hipóteses para conferir no olho."
        if pt else "Figures are image measurements, not a quality score. Alerts are hypotheses to check by eye.",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(result: dict[str, Any], out_dir: Path | None, as_json: bool, lang: str) -> None:
    text = markdown(result, lang)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        ensure_not_input(out_dir / "compare.md")  # check both before writing either
        atomic_write_json(result, out_dir / "compare.json")
        ensure_not_input(out_dir / "compare.md").write_text(text, encoding="utf-8")
    print(dumps_strict_json(result) if as_json else text)
