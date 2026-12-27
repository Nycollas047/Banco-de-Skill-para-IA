"""First half of the studio: choose the moments, write the plan and the preview images, and stop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from via import __version__
from via.core import ValidationError, atomic_save_png, atomic_write_json, resolve_output_path
from via.input_quality import file_sha256
from via.ves import PLAN_VERSION, draw, events, script

_HDR = ("smpte2084", "arib-std-b67")


def read_declared(path: Path | None) -> dict[str, str]:
    """What the person typed about the machine. Shown on screen as informed, never as measured."""
    if path is None:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ValidationError("bad_replay_info", f"--replay-info is not readable JSON: {exc}") from exc
    allowed = ", ".join(script.DECLARED_LABELS)
    if not isinstance(data, dict) or set(data) - set(script.DECLARED_LABELS):
        raise ValidationError("bad_replay_info", f"--replay-info is a JSON object with any of: {allowed}.")
    if not all(isinstance(value, str) and 0 < len(value) <= 60 for value in data.values()):
        raise ValidationError("bad_replay_info", "Each --replay-info value is a text of 1 to 60 characters.")
    return {key: data[key] for key in script.DECLARED_LABELS if key in data}


def parse_marks(values: list[str] | None) -> list[tuple[float, str]]:
    marks = []
    for text in values or []:
        second, _, comment = text.partition(":")
        try:
            at = float(second)
        except ValueError:
            at = -1.0
        if not 0 <= at < float("inf"):
            raise ValidationError(
                "bad_replay_mark", f"--replay-mark is SECOND or SECOND:comment, such as 42.5:olha o chão; got {text!r}."
            )
        marks.append((at, comment.strip()[:80]))
    return marks


def load_log(path: Path, source: str | None, process: str | None) -> dict[str, np.ndarray]:
    """Per-frame times of the log, read by the same analyzer that produced the report."""
    from via.capabilities import registry

    log: dict[str, Any] = {}
    registry.load("fps")(path, source_hint=source, process=process, timeline=log)
    return log


def graph_data(
    report: dict[str, Any], log: dict[str, np.ndarray] | None, window: tuple[float, float] | None,
    peak: tuple[str, float] | None,
) -> dict[str, Any] | None:
    """The graph of one window on the video clock, or of the whole log (window None) on its own clock.

    A window needs the two clocks aligned: without that there is no honest place to put the log.
    """
    limit = script.measurement(report, "fps:stutter_threshold_ms")
    if not log or limit is None:
        return None
    sync = report.get("log_sync") or {}
    offset, rate = 0.0, 1.0
    if window is not None:
        if sync.get("status") != "synchronized":
            return None
        offset, rate = sync["offset_s"], sync["rate"]
    begin, end = offset + rate * log["begin_s"], offset + rate * log["end_s"]
    whole_log = window is None
    if window is None:
        window = (float(begin[0]), float(end[-1]))
    elif not np.any((end > window[0]) & (begin < window[1])):
        return None
    labels = {"limit_label": script.line("limite de engasgo {v} ms", v=script.Num(limit, "fps:stutter_threshold_ms", "value"))}
    if peak is None and whole_log:  # the longest frame of the log may be outside a window
        longest = script.measurement(report, "fps:max_frametime_ms")
        peak = None if longest is None else ("fps:max_frametime_ms", longest)
    if peak is not None:
        labels["peak_label"] = script.line(
            "pico {v} ms", v=script.Num(peak[1], peak[0], "frametime_ms" if peak[0].startswith("corr:") else "value", 1)
        )
    return {
        "begin_s": begin, "end_s": end, "frametimes_ms": log["frametimes_ms"], "window": window, "limit_ms": limit,
        "labels": list(labels.values()), **{key: value["text"] for key, value in labels.items()},
    }


def segment_assets(report: dict[str, Any], segment: dict[str, Any], log: dict[str, np.ndarray] | None) -> dict[str, Any]:
    """Everything one moment puts on screen. The preview and the render both come from here."""
    start, end = segment["start_s"], segment["end_s"]
    text = script.segment_text(report, segment["events"], start, end)
    main = script.main_event(segment["events"])
    peak = None
    if main["source"] == "log":
        event = next(e for e in report["correlations"]["events"] if e["id"] == main["evidence"][0])
        peak = (event["id"], event["frametime_ms"])
    data = graph_data(report, log, (start, end), peak)
    speed, zoom = segment.get("speed", 1.0), segment.get("zoom_pct")
    badges, on_screen = [], [text["title"], text["when"], *text["lines"]]
    if speed != 1.0:
        label = script.line("câmera lenta {v}×", v=script.Num(speed, "plan:speed", "speed", 2))
        badges.append(label["text"])
        on_screen.append(label)
    if zoom:
        label = script.line("zoom {v}×", v=script.Num(round(100.0 / max(zoom[2], zoom[3]), 1), "plan:zoom", "zoom_pct", 1))
        badges.append(label["text"])
        on_screen.append(label)
    if text["footer"]:
        on_screen.append(text["footer"])
    if data:
        on_screen += data["labels"]
    panel = draw.segment_panel(text, data, badges, segment.get("comment", ""))
    return {"panel": panel, "text": text, "graph": data, "on_screen": on_screen}


def summary_assets(report: dict[str, Any], declared: dict[str, str], log) -> dict[str, Any] | None:
    text = script.summary_text(report, declared)
    if text is None:
        return None
    data = graph_data(report, log, None, None)
    on_screen = [text["title"], *text["lines"], *([text["footer"]] if text["footer"] else []), *(data["labels"] if data else [])]
    return {"card": draw.summary_card(text, data), "on_screen": on_screen, "declared": text["declared"]}


def zoom_box(width: int, height: int, zoom: list[float] | None) -> tuple[int, int, int, int]:
    if not zoom:
        return 0, 0, width, height
    x, y, w, h = zoom
    return (round(width * x / 100), round(height * y / 100), round(width * (x + w) / 100), round(height * (y + h) / 100))


def _preview(video: Path, info: dict[str, Any], segment: dict[str, Any], assets: dict[str, Any], at: float) -> Image.Image:
    from via.pipeline.video import _target_size, video_frames

    size = _target_size(info["width"], info["height"], 1920)
    frame = next(video_frames(video, info, size, at, 1), None)
    canvas = Image.new("RGBA", draw.SIZE, draw.BACKGROUND + (255,))
    if frame is not None:
        picture = Image.fromarray(frame)
        picture = picture.crop(zoom_box(picture.width, picture.height, segment.get("zoom_pct")))
        left, top, width, height = draw.VIDEO_BOX
        scale = min(width / picture.width, height / picture.height)
        picture = picture.resize((round(picture.width * scale), round(picture.height * scale)), Image.Resampling.LANCZOS)
        canvas.paste(picture, (left + (width - picture.width) // 2, top + (height - picture.height) // 2))
    canvas.alpha_composite(assets["panel"])
    if assets["graph"]:
        x, y, width, height = draw.GRAPH_BOX
        fraction = (at - segment["start_s"]) / (segment["end_s"] - segment["start_s"])
        canvas.alpha_composite(draw.playhead(), (x + int(fraction * (width - 4)), y + 26))
    return canvas.convert("RGB")


def build_plan(args: Any, payload: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Write relatorio.json, plano.json and one preview per moment. Renders nothing."""
    info = payload["media"]
    if info.get("color_transfer") in _HDR:
        raise ValidationError(
            "replay_hdr", "This recording is HDR and the replay does no tone mapping. Export it in SDR first."
        )
    marks, declared = parse_marks(args.replay_mark), read_declared(args.replay_info)
    duration = info.get("duration_s")
    if not duration:
        raise ValidationError("replay_no_duration", "The file does not say how long it is. Convert it to MP4 or MKV first.")
    if any(t > duration for t, _ in marks):
        raise ValidationError("bad_replay_mark", f"--replay-mark is past the end of the video ({duration:g} s).")
    found = events.candidates(report, marks)
    chosen, left_out = events.select(
        found, duration_s=duration, before_s=args.replay_before, after_s=args.replay_after, limit=args.replay_max
    )
    out: Path = args.replay_dir
    if out.exists() and not out.is_dir():
        raise ValidationError("invalid_out_dir", f"--replay-dir exists and is not a directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    report_path = Path(resolve_output_path(out, "relatorio.json"))
    atomic_write_json(report, report_path)

    log = None
    if args.fps_csv is not None:
        log = load_log(args.fps_csv, args.fps_source, args.fps_process)

    segments, previews = [], []
    for number, chosen_segment in enumerate(chosen, start=1):
        comment = next((e.pop("comment") for e in chosen_segment["events"] if e.get("comment")), "")
        segment = {
            "id": f"trecho{number}", "include": True,
            "start_s": round(chosen_segment["start_s"], 3), "end_s": round(chosen_segment["end_s"], 3),
            "speed": 1.0, "zoom_pct": None, "comment": comment,
            "events": [{key: e[key] for key in ("source", "kind", "evidence", "from_s", "to_s")}
                       for e in chosen_segment["events"]],
        }
        assets = segment_assets(report, segment, log)
        main = script.main_event(segment["events"])
        at = min((main["from_s"] + main["to_s"]) / 2, segment["end_s"] - 0.05)
        path = Path(resolve_output_path(out, f"previa_{number}.png"))
        atomic_save_png(_preview(args.video, info, segment, assets, max(at, 0.0)), path)
        previews.append(str(path))
        segment["shows"] = [row["text"] for row in (assets["text"]["title"], *assets["text"]["lines"])]
        segments.append(segment)

    summary = summary_assets(report, declared, log)
    if summary:
        path = Path(resolve_output_path(out, "previa_resumo.png"))
        atomic_save_png(summary["card"], path)
        previews.append(str(path))

    warnings = []
    if left_out:
        warnings.append(f"{left_out} moment(s) were left out by --replay-max, the 20 s limit or the end of the video.")
    seen = payload.get("timeline")
    if seen:
        warnings.append(
            f"Cuts and brightness steps were looked for between {seen['start_s']:g} and {seen['end_s']:g} s only "
            "(widen with --video-max-frames)."
        )
    if args.fps_csv is not None and (report.get("log_sync") or {}).get("status") != "synchronized":
        warnings.append("The log is not aligned with the video: its long frames are not placed in the replay.")
    if not segments:
        warnings.append("No moment was chosen. Mark one with --replay-mark SECOND.")

    def source(path: Path) -> dict[str, str]:
        return {"path": str(path.resolve()), "name": path.name, "sha256": file_sha256(path)}

    plan = {
        "plan_version": PLAN_VERSION, "via_version": __version__, "language": "pt-BR",
        "how_to_edit": "Change include, start_s, end_s, speed (0.25 to 1), zoom_pct [x, y, width, height] and "
                       "comment. The titles and figures come from the report and cannot be typed here.",
        "sources": {
            "video": source(args.video),
            "log": None if args.fps_csv is None else {**source(args.fps_csv), "source": args.fps_source,
                                                      "process": args.fps_process},
            "report": {**source(report_path), "analysis_id": report["analysis_id"]},
        },
        "declared": declared, "segments": segments,
        "summary_card": {"include": summary is not None, "seconds": 6.0},
        "warnings": warnings,
    }
    plan_path = Path(resolve_output_path(out, "plano.json"))
    atomic_write_json(plan, plan_path)
    return {
        "plan": str(plan_path), "report": str(report_path), "previews": previews,
        "segments": [{"id": s["id"], "start_s": s["start_s"], "end_s": s["end_s"], "shows": s["shows"]} for s in segments],
        "warnings": warnings,
        "next": f"Show the previews to the person. After they approve: --replay-render {plan_path.name} --approve",
    }
