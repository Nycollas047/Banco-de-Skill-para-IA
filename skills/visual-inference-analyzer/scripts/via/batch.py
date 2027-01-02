"""Compare two folders of captures, or two saved reports, scene by scene.

Every scene goes through the normal two-image analysis; this module only pairs the files and lays
the results side by side. A difference of whole-frame figures is shown only when the pair is the
same scene, or the caller declares the camera did not move.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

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
    "sharpness.blur_score": ("Suavidade (0 nítido, 100 borrado)", "Softness (0 crisp, 100 blurred)"),
    "vignette.corner_to_center_ratio": ("Brilho dos cantos / centro", "Corner / centre brightness"),
}
# How to read each figure: none is "better" by being higher or lower.
_HOW_TO_READ = {
    "photometric.crushed_blacks_pct": ("subiu = mais área sem detalhe no escuro", "up = more dark area without detail"),
    "photometric.blown_highlights_pct": ("subiu = mais área sem detalhe no claro", "up = more bright area without detail"),
    "photometric.effective_contrast_p99_p01": (
        "distância entre o 1% mais claro e o 1% mais escuro. Tirar uma luz muito forte também faz cair",
        "distance between the brightest and darkest 1%. Removing one very strong light lowers it too"),
    "sharpness.blur_score": ("0 = nítido, 100 = borrado. Caiu = mais nítido; grão e serrilhado também fazem cair",
                             "0 = crisp, 100 = blurred. Down = crisper; grain and jagged edges lower it too"),
    "vignette.corner_to_center_ratio": ("abaixo de 1 = cantos mais escuros que o centro", "below 1 = corners darker than the centre"),
}
NOISE_FACTOR = 2.0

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
        # Alerts of two different shots come and go with the content: that is not something fixed or broken.
        "alerts_comparable": verdict not in ("not_matched", "insufficient_data"),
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


def _where(before: Path, after: Path, passthrough: list[str]) -> dict[str, Any]:
    """Areas that changed most, so that equal averages do not hide a local loss.

    Sees what the figures see: the same crop and bar trim, and nothing inside an ignored rectangle.
    """
    import numpy as np

    from via.analyzers.local_change import local_changes
    from via.core import build_exclude_mask, load_and_prepare_image, parse_crop, parse_exclude_rects

    values = list(zip(passthrough, passthrough[1:]))
    crop = next((parse_crop(v) for flag, v in values if flag == "--crop"), None)
    trim = "--auto-trim-bars" in passthrough
    first, second = (np.array(load_and_prepare_image(p, auto_trim=trim, crop_pct=crop)[0].convert("RGB")) for p in (before, after))
    rects = parse_exclude_rects([v for flag, v in values if flag == "--exclude-rect"])
    if rects and first.shape == second.shape:
        mask, _ = build_exclude_mask(first.shape[1], first.shape[0], rects)
        second[mask] = first[mask]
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


def _compare_pair(task: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Row of one pair, or the message of its error. At module level so another process can run it."""
    from via.cli import main

    before, after, name = task["before"], task["after"], task["name"]
    with tempfile.TemporaryDirectory() as temp:
        work = task["work"] or Path(temp)
        work.mkdir(parents=True, exist_ok=True)
        report_path = work / "report.json"
        argv = [str(before), str(after), "--analyzers", task["analyzers"], "--report", str(report_path),
                "--summary", "--overwrite", *task["passthrough"]]
        if task["vouched"] and "--same-camera" not in argv:
            argv.append("--same-camera")
        if task["scene"]:
            argv += ["--scene", task["scene"]]
        if task["work"]:
            argv += ["--out-dir", str(work), "--maps", "before_after,diff"]
        regions_note = None
        if task["auto_regions"]:
            try:
                same = _same_shape(before, after)
                regions = _auto_regions(before, work) if same else None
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
            return None, printed.getvalue().strip()[-400:]
        report = load_report(report_path)
    verdicts = [c["comparability"]["verdict"] for c in report.get("comparisons", [])]
    verdict = verdicts[0] if verdicts else "insufficient_data"
    row = scene_row(name, report, "img1", report, "img2", verdict, task["vouched"])
    row["declared_scene"] = task["scene"]
    if "FID-BORDER" in row["pair_notes"]:
        row["border_change_pct"] = next(
            (m["value"] for m in report["measurements"] if m["id"] == "img2:vignette.border_change_pct"), None)
    if not task.get("repeat") and (verdict in ("comparable", "not_pixel_comparable") or task["vouched"]):
        row["local_changes"] = _where(before, after, task["passthrough"])
    if regions_note:
        row["regions_note"] = regions_note
    if task["auto_regions"] and (verdict == "comparable" or task["vouched"]):
        row["regions"] = _region_rows(report)
    if task["target"]:
        try:
            _apply_target(row, before, after, task["target"])
        except (ValidationError, ValueError, OSError) as exc:
            return None, f"--target-dir: {exc}"
    return row, None


def _apply_target(row: dict[str, Any], before: Path, after: Path, target: Path) -> None:
    """Color distance of both versions to the look wanted. A sunset that got closer to it is not a new problem."""
    import numpy as np

    from via.analyzers.harmony import hue_distance, measure_harmony
    from via.core import load_and_prepare_image

    first, second, wanted = (measure_harmony(np.asarray(load_and_prepare_image(p)[0].convert("RGB"), np.uint8))
                             for p in (before, after, target))
    if not all(m["measurable"] and m["families"] for m in (first, second, wanted)):
        row["target"] = {"measurable": False}
        return
    a, b = hue_distance(first, wanted), hue_distance(second, wanted)
    row["target"] = {"measurable": True, "before_deg": a, "after_deg": b}
    if b < a and "SCN-SUNSET-COOL" in row["new_alerts"]:
        row["explained_alerts"] = {"SCN-SUNSET-COOL": row["new_alerts"].pop("SCN-SUNSET-COOL")}


def _apply_noise(row: dict[str, Any], repeat: dict[str, Any]) -> None:
    """Mark what the same version, captured twice, also changes. One repeat is one draw, hence the factor."""
    for key, m in row["metrics"].items():
        floor = (repeat["metrics"].get(key) or {}).get("delta")
        if floor is None:
            continue
        m["noise"] = round(abs(floor), 4)
        if m["delta"] is not None:
            m["within_noise"] = abs(m["delta"]) <= NOISE_FACTOR * m["noise"]
    row["noise_checked"] = True
    row["noise_comparability"] = repeat["comparability"]
    row["unstable_alerts"] = sorted({*repeat["new_alerts"], *repeat["resolved_alerts"]})
    if repeat.get("border_change_pct") is not None:
        row["noise_border_change_pct"] = repeat["border_change_pct"]


def run_suffix(out_dir: Path, names: list[str], overwrite: bool) -> str:
    """'' for the first run in a folder, then '_1', '_2'...: an earlier comparison stays where it is.

    The name is taken by creating its empty .md, so two runs at once never get the same one.
    """
    if overwrite:
        return ""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValidationError("bad_output_dir", f"Cannot use {out_dir} as output folder: {exc}") from exc
    number = 0
    while True:
        suffix = f"_{number}" if number else ""
        number += 1
        if (out_dir / f"compare{suffix}.json").exists() or any((out_dir / f"{name}{suffix}").exists() for name in names):
            continue
        try:
            (out_dir / f"compare{suffix}.md").open("x").close()
        except FileExistsError:
            continue
        return suffix


def compare_dirs(
    before: Path, after: Path, *, passthrough: list[str], same_camera: bool, scene: str | None,
    out_dir: Path | None, auto_regions: bool, same_camera_only: list[str] | None = None,
    analyzers: str = "all",
    noise: Path | None = None, target: Path | None = None, jobs: int = 1, overwrite: bool = False,
) -> dict[str, Any]:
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
    repeats, targets = _images(noise) if noise else {}, _images(target) if target else {}
    for folder, found in ((noise, repeats), (target, targets)):
        if folder and not set(found) & set(names):
            raise ValidationError("no_matching_files", f"No file in {folder} is named like a compared scene.")

    suffix = run_suffix(out_dir, names, overwrite) if out_dir else ""
    try:
        rows, errors, floors = _run_pairs(names, a, b, repeats, targets, out_dir, suffix, jobs, passthrough=passthrough,
                                          auto_regions=auto_regions, same_camera=same_camera,
                                          same_camera_only=same_camera_only, scene=scene, scene_map=scene_map,
                                          analyzers=analyzer_list)
    except BaseException:
        reserved = out_dir / f"compare{suffix}.md" if out_dir and not overwrite else None
        if reserved and reserved.is_file() and not reserved.stat().st_size:
            reserved.unlink()  # nothing was compared: give the name back
        raise
    for row in rows:
        if row["scene"] in floors:
            _apply_noise(row, floors[row["scene"]])
    return {
        "before": str(before), "after": str(after), "same_camera_declared": same_camera, "scenes": rows,
        "errors": errors,
        **({"run_suffix": suffix} if suffix else {}),
        "only_before": sorted(set(a) - set(b)), "only_after": sorted(set(b) - set(a)),
        **({"noise_dir": str(noise), "without_noise": [n for n in names if n not in floors]} if noise else {}),
        **({"target_dir": str(target), "without_target": [n for n in names if n not in targets]} if target else {}),
    }


def _run_pairs(
    names: list[str], a: dict[str, Path], b: dict[str, Path], repeats: dict[str, Path], targets: dict[str, Path],
    out_dir: Path | None, suffix: str, jobs: int, *, passthrough: list[str], auto_regions: bool, same_camera: bool,
    same_camera_only: list[str] | None, scene: str | None, scene_map: dict[str, str], analyzers: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Compare every pair: the rows, what failed, and the repeat captures that measure noise."""
    tasks: list[dict[str, Any]] = []
    for name in names:
        task = {
            "name": name, "before": a[name], "after": b[name], "passthrough": passthrough, "auto_regions": auto_regions,
            "vouched": same_camera or name in (same_camera_only or []), "scene": scene_map.get(name, scene),
            "work": out_dir / f"{name}{suffix}" if out_dir else None, "target": targets.get(name),
            "analyzers": analyzers,
        }
        tasks.append(task)
        if name in repeats:  # the same version captured again: whatever moves here is noise
            tasks.append({**task, "after": repeats[name], "work": None, "target": None, "auto_regions": False, "repeat": True})
    if jobs > 1 and len(tasks) > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(min(jobs, len(tasks)), mp_context=multiprocessing.get_context("spawn")) as pool:
            done = list(pool.map(_compare_pair, tasks))
    else:
        done = [_compare_pair(task) for task in tasks]

    rows, errors, floors = [], {}, {}
    for task, (row, error) in zip(tasks, done):
        if error is not None:
            errors[task["name"] + (" (repeat)" if task.get("repeat") else "")] = error
        elif task.get("repeat"):
            floors[task["name"]] = row
        else:
            rows.append(row)
    return rows, errors, floors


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


# key -> (Portuguese, English). Which way is better is said in the label, never judged in the table.
_FRAME_METRICS = {
    "median_frametime_ms": ("Frame time mediano (ms)", "Median frame time (ms)"),
    "frametime_p95_ms": ("Frame time P95 (ms)", "P95 frame time (ms)"),
    "frametime_p99_ms": ("Frame time P99 (ms)", "P99 frame time (ms)"),
    "avg_fps": ("FPS médio", "Average FPS"),
    "fps_1_pct_low": ("FPS 1% low (percentil)", "1% low FPS (percentile)"),
    "stutters_per_min": ("Engasgos por minuto", "Stutters per minute"),
    "uneven_pacing_pct": ("Quadros com ritmo irregular (%)", "Unevenly paced frames (%)"),
    "gpu_p50_ms": ("GPU mediana (ms, declarado)", "Median GPU (ms, declared)"),
    "cpu_p50_ms": ("CPU mediana (ms, declarado)", "Median CPU (ms, declared)"),
}


def _frame_run(path: Path, source: str, process: str | None) -> dict[str, Any]:
    """One run: a frametime log, or a small JSON summary that another tool measured (kept as declared)."""
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            run = {k: float(data[k]) for k in _FRAME_METRICS if k in data}
        except (OSError, ValueError, TypeError) as exc:
            raise ValidationError("bad_frametime_log", f"{path.name}: {exc}") from exc
        if not run:
            raise ValidationError("bad_frametime_log", f"{path.name} has none of: {', '.join(_FRAME_METRICS)}.")
        return {**run, "file": path.name, "declared": True}
    from via.analyzers.fps import analyze_fps_csv

    samples: list[float] = []
    found = analyze_fps_csv(path, source_hint=source, process=process, samples=samples)
    if found.get("status") != "ok":
        raise ValidationError("bad_frametime_log", f"{path.name}: {found.get('error')}")
    run = {k: found[k] for k in _FRAME_METRICS if found.get(k) is not None}
    if samples:
        run["frametime_p95_ms"] = round(float(np.percentile(samples, 95.0)), 3)
    if found.get("duration_s"):
        run["stutters_per_min"] = round(60.0 * found["stutter_count"] / found["duration_s"], 3)
    return {**run, "file": path.name, "declared": False, "duration_s": found.get("duration_s"),
            "format": found.get("detected_format"), "locked_hz": found.get("locked_to_refresh_hz"),
            "warnings": found.get("warnings", [])}


def _frame_side(path: Path, source: str, process: str | None) -> list[dict[str, Any]]:
    if path.is_dir():
        files = sorted(f for f in path.iterdir() if f.suffix.lower() in (".csv", ".json") and not f.stem.lower().endswith("_summary"))
        if not files:
            raise ValidationError("no_matching_files", f"No .csv or .json run in {path}.")
    elif path.is_file():
        files = [path]
    else:
        raise ValidationError("missing_input", f"No such file or folder: {path}")
    return [_frame_run(f, source, process) for f in files]


def compare_frametimes(before: Path, after: Path, *, source: str = "auto", process: str | None = None) -> dict[str, Any]:
    """Runs of one side against runs of the other. Each side is a file, or a folder of repeated runs."""
    a, b = _frame_side(before, source, process), _frame_side(after, source, process)
    rows = {}
    for key in _FRAME_METRICS:
        x, y = [r[key] for r in a if key in r], [r[key] for r in b if key in r]
        if not x or not y:
            continue
        first, second = float(np.median(x)), float(np.median(y))
        chance = None
        if min(len(x), len(y)) < 2:
            state = "no_repeat"
        elif min(len(x), len(y)) < _MIN_RUNS:
            state = "few_runs"
        else:
            # Equal versions still split into two separate ranges this often, by luck alone.
            chance = round(200.0 / math.comb(len(x) + len(y), len(x)), 1)
            state = "outside_runs" if min(y) > max(x) or max(y) < min(x) else "inside_runs"
        rows[key] = {"before": round(first, 3), "after": round(second, 3), "delta": round(second - first, 3),
                     "delta_pct": round(100.0 * (second - first) / first, 1) if first else None,
                     "before_range": [min(x), max(x)], "after_range": [min(y), max(y)], "state": state,
                     "luck_pct": chance}
    warnings = []
    durations = [r["duration_s"] for r in a + b if r.get("duration_s")]
    if durations and max(durations) > 1.25 * min(durations):
        warnings.append("durations_differ")
    if any(r.get("locked_hz") for r in a + b):
        warnings.append("capped")
    if any(r["declared"] for r in a + b):
        warnings.append("declared")
    return {"runs_before": len(a), "runs_after": len(b), "metrics": rows, "warnings": warnings, "runs": {"before": a, "after": b}}


_MIN_RUNS = 3  # a side; with 2 a side, equal versions split into separate ranges one time in three

_FRAME_WARNINGS = {
    "durations_differ": ("As execuções têm durações bem diferentes: confira se é o mesmo trecho.",
                         "Run lengths differ a lot: check that they cover the same stretch."),
    "capped": ("Há execução presa ao limite da tela: o ganho real pode estar escondido.",
               "A run is locked to the refresh rate: a real gain may be hidden."),
    "declared": ("Há valores declarados em JSON, não medidos pela VIA.", "Some figures were declared in JSON, not measured by VIA."),
}


def frametime_markdown(data: dict[str, Any], pt: bool) -> list[str]:
    col = 0 if pt else 1
    states = {
        "no_repeat": ("uma execução só: não dá para saber a variação", "single run: variation unknown"),
        "few_runs": ("só 2 execuções de um lado: faça 3 ou mais", "only 2 runs on one side: record 3 or more"),
        "outside_runs": ("fora da faixa das execuções", "outside the range of the runs"),
        "inside_runs": ("dentro da variação entre execuções", "inside run-to-run variation"),
    }
    lines = ["## Desempenho (frame time)" if pt else "## Performance (frame time)", "",
             (f"Execuções: {data['runs_before']} antes, {data['runs_after']} depois. Valor = mediana das execuções." if pt
              else f"Runs: {data['runs_before']} before, {data['runs_after']} after. Value = median of the runs."), "",
             "| Medida | Antes | Depois | Diferença | Leitura |" if pt else "| Measure | Before | After | Change | Reading |",
             "|---|---|---|---|---|"]
    for key, row in data["metrics"].items():
        pct = "" if row["delta_pct"] is None else f" ({row['delta_pct']:+g}%)"
        lines.append(f"| {_FRAME_METRICS[key][col]} | {row['before']:g} | {row['after']:g} | {row['delta']:+g}{pct} | {states[row['state']][col]} |")
    lines.append("")
    luck = max((row["luck_pct"] for row in data["metrics"].values() if row["state"] == "outside_runs"), default=None)
    if luck is not None:
        lines.append(f"> Entre versões iguais, uma medida sairia \"fora da faixa\" por sorte em {luck:g}% das vezes. Mais execuções diminuem isso." if pt
                     else f"> Between equal versions, a measure would land \"outside the range\" by luck {luck:g}% of the time. More runs lower this.")
    lines += [f"> {_FRAME_WARNINGS[w][col]}" for w in data["warnings"]]
    lines.append("> Frame time menor é melhor; FPS maior é melhor. Faça 3 execuções de cada lado, com o mesmo percurso." if pt
                 else "> Lower frame time is better; higher FPS is better. Record 3 runs per side over the same route.")
    return lines + [""]


def _segment_times(path: Path) -> dict[str, dict[str, list[float]]]:
    """``{"cave": {"before": [12.5, 14], "after": [40, 41.5]}}``: seconds in each video."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data
        out = {}
        for name, sides in data.items():
            out[str(name)] = {side: [float(t) for t in sides[side]] for side in ("before", "after")}
            assert all(1 <= len(v) <= 12 and all(0 <= t < 1e7 for t in v) for v in out[str(name)].values())
    except (OSError, ValueError, TypeError, KeyError, AssertionError) as exc:
        raise ValidationError(
            "bad_segments", f'{path.name}: expected {{"scene": {{"before": [seconds], "after": [seconds]}}}}, 1 to 12 times a side. {exc}'
        ) from exc
    return out


def compare_segments(
    spec: Path, video_a: Path, video_b: Path, *, out_dir: Path, passthrough: list[str], overwrite: bool = False,
) -> dict[str, Any]:
    """Median, lowest and highest figure over the chosen frames of each scene, plus a sheet to check them."""
    from PIL import Image, ImageDraw

    from via.analyzers.media_probe import probe_video
    from via.cli import main
    from via.core import atomic_save_png, resolve_output_path
    from via.pipeline.video import video_frames

    scenes = _segment_times(spec)
    videos = {"before": video_a, "after": video_b}
    info = {side: probe_video(path) for side, path in videos.items()}
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"mode": "video_segments", "before": video_a.name, "after": video_b.name, "scenes": {}}
    thumbs: list[tuple[str, list[tuple[float, Image.Image]]]] = []
    with tempfile.TemporaryDirectory() as temp:
        for number, (name, sides) in enumerate(scenes.items()):
            scene: dict[str, Any] = {}
            for side, times in sides.items():
                width = min(1280, info[side]["width"])
                size = (width, max(1, round(info[side]["height"] * width / info[side]["width"])))
                values: dict[str, list[float]] = {}
                alerts: dict[str, int] = {}
                row: list[tuple[float, Image.Image]] = []
                for index, second in enumerate(times):
                    frame = next(iter(video_frames(videos[side], info[side], size, second, 1)), None)
                    if frame is None:
                        raise ValidationError("bad_segments", f"{videos[side].name} has no frame at {second:g} s.")
                    picture = Image.fromarray(frame)
                    image_path = Path(temp) / f"{number}_{side}_{index}.png"
                    picture.save(image_path)
                    report_path = image_path.with_suffix(".json")
                    printed = io.StringIO()
                    with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
                        code = main([str(image_path), "--source-lossy", "--analyzers", "all,tone,chroma,vignette",
                                     "--report", str(report_path), "--summary", "--no-overlay", *passthrough])
                    if code != 0:
                        raise ValidationError("bad_segments", printed.getvalue().strip()[-400:])
                    report = load_report(report_path)
                    for key, value in _values(report, "img1").items():
                        values.setdefault(key, []).append(value)
                    for alert in _alerts(report, "img1"):
                        alerts[alert] = alerts.get(alert, 0) + 1
                    picture.thumbnail((240, 240))
                    row.append((second, picture))
                thumbs.append((f"{name} / {side}", row))
                scene[side] = {
                    "frames": len(times), "alerts": alerts,
                    "metrics": {k: {"median": round(float(np.median(v)), 4), "min": min(v), "max": max(v), "frames": len(v)}
                                for k, v in values.items()},
                }
            result["scenes"][name] = scene
    cell_w, cell_h = 248, max(t.height for _, row in thumbs for _, t in row) + 34
    sheet = Image.new("RGB", (cell_w * max(len(row) for _, row in thumbs) + 8, cell_h * len(thumbs) + 4), (15, 23, 42))
    draw = ImageDraw.Draw(sheet)
    for y, (label, row) in enumerate(thumbs):
        draw.text((8, y * cell_h + 4), label, fill=(226, 232, 240))
        for x, (second, thumb) in enumerate(row):
            sheet.paste(thumb, (x * cell_w + 8, y * cell_h + 18))
            draw.text((x * cell_w + 8, y * cell_h + 20 + thumb.height), f"{second:g} s", fill=(148, 163, 184))
    result["sheet"] = str(atomic_save_png(sheet, resolve_output_path(out_dir, "segments_frames.png", overwrite)))
    return result


def segments_markdown(result: dict[str, Any], lang: str = "pt") -> str:
    pt = lang != "en"
    col = 0 if pt else 1
    lines = ["# Trechos de vídeo" if pt else "# Video segments", "",
             ("> Confira primeiro a folha de quadros: se um quadro não for da cena, os números dela não valem." if pt
              else "> Check the frame sheet first: a frame from another place spoils the figures of that scene."), ""]
    for name, scene in result["scenes"].items():
        a, b = scene["before"], scene["after"]
        lines += [f"## {name}", "",
                  f"| {'Medida' if pt else 'Measure'} | {'Antes' if pt else 'Before'}: mediana (mín–máx) | {'Depois' if pt else 'After'}: mediana (mín–máx) | {'Leitura' if pt else 'Reading'} |",
                  "|---|---|---|---|"]
        for key, labels in METRICS.items():
            x, y = a["metrics"].get(key), b["metrics"].get(key)
            if not x or not y:
                continue
            if min(x["frames"], y["frames"]) < 3:
                reading = "poucos quadros (use 3 ou mais)" if pt else "too few frames (use 3 or more)"
            elif y["min"] > x["max"] or y["max"] < x["min"]:
                reading = "faixas separadas" if pt else "ranges apart"
            else:
                reading = "faixas se sobrepõem: não concluir" if pt else "ranges overlap: do not conclude"
            cells = " | ".join(f"{v['median']:g} ({v['min']:g}–{v['max']:g})" for v in (x, y))
            lines.append(f"| {labels[col]} | {cells} | {reading} |")
        for label, side in (("Alertas antes" if pt else "Alerts before", a), ("Alertas depois" if pt else "Alerts after", b)):
            if side["alerts"]:
                lines.append(f"- {label}: " + ", ".join(f"{k} ({n}/{side['frames']})" for k, n in sorted(side["alerts"].items())))
        lines.append("")
    lines.append("Quadros de vídeo trazem compressão; os números são medições da imagem, não nota de qualidade." if pt
                 else "Video frames carry compression; the figures measure the picture, they do not grade it.")
    return "\n".join(lines) + "\n"


def budget_markdown(result: dict[str, Any], pt: bool) -> list[str]:
    """What was gained against what changed. Only with frame times and a repeat of the reference (--noise-dir)."""
    cost = (result.get("frametime") or {}).get("metrics", {}).get("median_frametime_ms")
    if not cost or not result.get("noise_dir"):
        return []
    col = 0 if pt else 1
    state = {"no_repeat": ("uma execução só", "single run"), "few_runs": ("poucas execuções", "too few runs"),
             "outside_runs": ("fora da variação", "outside the runs"),
             "inside_runs": ("dentro da variação", "inside the runs")}[cost["state"]][col]
    lines = ["## Orçamento: ganho e mudança visual" if pt else "## Budget: gain and visual change", "",
             (f"- Frame time mediano: {cost['delta']:+g} ms ({state}); negativo = mais rápido." if pt
              else f"- Median frame time: {cost['delta']:+g} ms ({state}); negative = faster.")]
    for row in result["scenes"]:
        above = [METRICS[k][col] for k, m in row["metrics"].items() if m.get("delta") and m.get("within_noise") is False]
        checked = any("within_noise" in m for m in row["metrics"].values())
        found = ", ".join(above) if above else ("nada acima do ruído" if pt else "nothing above noise")
        if not checked:
            found = "sem repetição válida desta cena" if pt else "no valid repeat of this scene"
        lines.append(f"- {row['scene']}: {found}")
    lines.append("> Medidas iguais não provam que o olho não vê diferença: confira as imagens lado a lado." if pt
                 else "> Equal figures do not prove the eye sees no difference: check the pictures side by side.")
    return lines + [""]


def markdown(result: dict[str, Any], lang: str = "pt") -> str:
    """A table a person can read, one block per scene."""
    pt = lang != "en"
    col = 0 if pt else 1
    lines = ["# Comparação antes × depois" if pt else "# Before vs after", ""]
    if result["same_camera_declared"]:
        if any(row["comparability"] for row in result["scenes"]):
            said = ("> Você declarou que a câmera é a mesma. A ferramenta compara a estrutura de cada par, mas não consegue provar a câmera." if pt
                    else "> Same camera was declared by you; the tool compares the structure of each pair but cannot prove the camera.")
        else:
            said = ("> Você declarou que a câmera é a mesma. A ferramenta não conferiu isso." if pt
                    else "> Same camera was declared by you; the tool did not check it.")
        lines += [said, ""]
    lines += budget_markdown(result, pt)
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
        if row.get("border_change_pct") is not None:
            lines.append(
                f"> Atenção: só a borda da imagem mudou de brilho ({row['border_change_pct']:+.0f}%), o centro não. Parece vinheta diferente entre as capturas. "
                "Preto total, contraste e brilho carregam essa mudança: não culpe o resto do shader sem repetir a captura." if pt
                else f"> Warning: only the border changed in brightness ({row['border_change_pct']:+.0f}%), the centre did not. It looks like a vignette that differs "
                "between the captures. Black, contrast and brightness carry it: capture again before blaming the rest of the shader."
            )
        noisy = row.get("noise_checked")
        head = ["Medida", "Antes", "Depois", "Diferença"] if pt else ["Measure", "Before", "After", "Change"]
        if noisy:
            head += ["Ruído", "Leitura"] if pt else ["Noise", "Reading"]
        lines += ["", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
        for key, m in row["metrics"].items():
            cells = [METRICS[key][col], _number(m["before"]), _number(m["after"]), _number(m["delta"], True)]
            if noisy:
                known = "within_noise" in m
                cells += ["±" + _number(m["noise"]) if "noise" in m else "—",
                          "—" if not known else ("igual" if pt else "equal") if not m["delta"] else ("dentro do ruído" if pt else "within noise") if m["within_noise"]
                          else ("acima do ruído" if pt else "above noise")]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        where = row.get("local_changes")
        for patch in (where or {}).get("structure", []):
            box = patch["box_pct"]
            lines.append(
                f"> Atenção: o detalhe {patch['what']} em {patch['screen_pct']:g}% da tela ({patch['where']}; caixa x {box[0]}-{box[0] + box[2]}%, y {box[1]}-{box[1] + box[3]}%). "
                "Pode ser cenário que não carregou, névoa, luz que esmagou a área ou objeto que saiu: confira antes de culpar o shader." if pt
                else f"> Warning: detail {'disappeared' if patch['what'] == 'sumiu' else 'appeared'} in {patch['screen_pct']:g}% of the screen (box x {box[0]}-{box[0] + box[2]}%, y {box[1]}-{box[1] + box[3]}%). "
                "Scenery that did not load, fog, light that crushed the area or a removed object all do this: check before blaming the shader.")
        if where and where["measurable"]:
            from via.analyzers.local_change import sentence

            if where["areas"]:
                lines.append("**Onde mudou** (abra a imagem e olhe ali, mesmo que a tabela pareça igual):" if pt
                             else "**Where it changed** (open the picture and look there, even if the table looks equal):")
                lines += ["", *(f"- {sentence(area)}" for area in where["areas"]), ""]
            else:
                lines += ["Nenhuma área mudou de forma visível." if pt else "No area changed visibly.", ""]
        if row.get("noise_comparability") not in (None, "comparable"):
            lines.append("- A repetição não bate com a imagem de antes: o ruído desta cena não é confiável." if pt
                         else "- The repeat does not match the before picture: the noise of this scene is not reliable.")
        if row.get("noise_border_change_pct") is not None:
            lines.append(f"- A borda muda {row['noise_border_change_pct']:+.0f}% até entre capturas da mesma versão." if pt
                         else f"- The border changes {row['noise_border_change_pct']:+.0f}% even between captures of the same version.")
        if row.get("unstable_alerts"):
            lines.append(("- Alertas instáveis (mudam sem mexer no shader): " if pt else "- Unstable alerts (they change with the shader untouched): ")
                         + ", ".join(row["unstable_alerts"]))
        goal = row.get("target")
        if goal and goal["measurable"]:
            trend = (("mais perto", "closer") if goal["after_deg"] < goal["before_deg"] else
                     ("mais longe", "farther") if goal["after_deg"] > goal["before_deg"] else ("igual", "equal"))[col]
            lines.append(f"- {'Distância de cor até o visual desejado' if pt else 'Color distance to the look wanted'}: "
                         f"{goal['before_deg']:.0f}° → {goal['after_deg']:.0f}° ({trend})")
        elif goal:
            lines.append("- Visual desejado: uma das imagens quase não tem cor para comparar." if pt
                         else "- Look wanted: one of the pictures has almost no color to compare.")
        if row.get("explained_alerts"):
            lines.append("- SCN-SUNSET-COOL apareceu, mas a cor chegou mais perto do visual desejado: siga a referência." if pt
                         else "- SCN-SUNSET-COOL appeared, but the color got closer to the look wanted: follow the reference.")
        labels = (("new_alerts", ("Alertas novos", "New alerts")), ("resolved_alerts", ("Alertas que sumiram", "Resolved alerts")))
        if not row.get("alerts_comparable", True):
            labels = (("new_alerts", ("Alertas só na imagem depois (as duas não são a mesma cena)", "Alerts only in the after picture (not the same shot)")),
                      ("resolved_alerts", ("Alertas só na imagem antes (não quer dizer que foi corrigido)", "Alerts only in the before picture (does not mean fixed)")))
        elif row["comparability"] is None and not row.get("camera_vouched"):  # saved reports: nothing shows it is the same shot
            labels = (("new_alerts", ("Alertas novos (sem conferir se é a mesma cena)", "New alerts (same shot not checked)")),
                      ("resolved_alerts", ("Alertas que sumiram (sem conferir se é a mesma cena)", "Resolved alerts (same shot not checked)")))
        for field, label in labels:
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
    for found in (result.get("environment") or {}).get("comparisons", []):
        lines += ["## Condições de captura (declaradas)" if pt else "## Capture conditions (declared)", ""]
        lines += [f"- {key}: {was} → {now}" for key, (was, now) in found["changed"].items()]
        if found["recorded_on_one_side_only"]:
            lines.append(("- Anotado só de um lado: " if pt else "- Recorded on one side only: ") + ", ".join(found["recorded_on_one_side_only"]))
        if found["verdict"] == "several_variables_changed":
            lines.append("> Mais de uma coisa mudou: não dá para atribuir a diferença a uma só." if pt
                         else "> More than one thing changed: the difference cannot be put down to one of them.")
        elif found["verdict"] == "no_recorded_change":
            lines.append("- Nenhuma diferença anotada." if pt else "- No recorded difference.")
        if result["environment"]["ignored_fields"]:
            lines.append(("- Campos ignorados (nome desconhecido): " if pt else "- Ignored fields (unknown name): ")
                         + ", ".join(result["environment"]["ignored_fields"]))
        lines.append("")
    if result.get("frametime"):
        lines += frametime_markdown(result["frametime"], pt)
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
    lines += ["## Como ler" if pt else "## How to read", ""]
    lines += [f"- **{METRICS[k][col]}**: {words[col]}." for k, words in _HOW_TO_READ.items()]
    if result.get("noise_dir"):
        lines.append(
            f"- **Ruído**: quanto a mesma versão mudou entre duas capturas. Até {NOISE_FACTOR:g}x isso conta como dentro do ruído, porque uma repetição só é pouca amostra." if pt
            else f"- **Noise**: how much the same version changed between two captures. Up to {NOISE_FACTOR:g}x counts as within noise, since one repeat is a small sample.")
    lines.append("")
    for name, message in result["errors"].items():
        lines.append(f"- {'Erro em' if pt else 'Error in'} {name}: {message}")
    for field, label in (("only_before", ("Só na pasta antes", "Only before")), ("only_after", ("Só na pasta depois", "Only after")),
                         ("without_noise", ("Sem repetição para medir o ruído", "Without a repeat to measure noise")),
                         ("without_target", ("Sem visual desejado", "Without a look wanted"))):
        if result.get(field):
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
        suffix = result.get("run_suffix", "")
        table = out_dir / f"compare{suffix}.md"
        ensure_not_input(table)  # check both before writing either
        atomic_write_json(result, out_dir / f"compare{suffix}.json")
        ensure_not_input(table).write_text(text, encoding="utf-8")
        if suffix:
            print(f"Já havia uma comparação nesta pasta: esta foi gravada em {table.name}." if lang != "en"
                  else f"The folder already held a comparison: this one is in {table.name}.", file=sys.stderr)
    print(dumps_strict_json(result) if as_json else text)
