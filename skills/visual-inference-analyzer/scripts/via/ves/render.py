"""Second half of the studio: render what was approved and write where every frame and figure came from."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from via import __version__
from via.core import ValidationError, atomic_write_json, ensure_not_input, resolve_output_path
from via.input_quality import file_sha256
from via.ves import MANIFEST_VERSION, PLAN_VERSION, draw
from via.ves import plan as planning

_TIMEOUT_S = 1800
_MIN_SPEED = 0.25
_MAX_SEGMENTS = 20


def _bad(message: str) -> ValidationError:
    return ValidationError("bad_replay_plan", message)


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise _bad(f"Expected a number of zero or more, got {value!r}.")
    return float(value)


def load_plan(path: Path) -> dict[str, Any]:
    """The plan as edited by the person, checked before anything is decoded."""
    try:
        plan = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise _bad(f"Cannot read the plan: {exc}") from exc
    if not isinstance(plan, dict) or plan.get("plan_version") != PLAN_VERSION:
        raise _bad(f"This is not a replay plan of version {PLAN_VERSION}.")
    try:
        segments = [s for s in plan["segments"] if s.get("include", True)]
        if len(segments) > _MAX_SEGMENTS:
            raise _bad(f"At most {_MAX_SEGMENTS} moments.")
        for segment in segments:
            start, end = _number(segment["start_s"]), _number(segment["end_s"])
            if not 0.1 <= end - start <= 60:
                raise _bad(f"{segment['id']}: a moment lasts from 0.1 to 60 s.")
            if not _MIN_SPEED <= _number(segment.get("speed", 1.0)) <= 1.0:
                raise _bad(f"{segment['id']}: speed goes from {_MIN_SPEED} to 1.")
            zoom = segment.get("zoom_pct")
            if zoom is not None:
                if not isinstance(zoom, list) or len(zoom) != 4:
                    raise _bad(f"{segment['id']}: zoom_pct is [x, y, width, height] in percent.")
                x, y, w, h = (_number(v) for v in zoom)
                if not (10 <= w and 10 <= h and x + w <= 100 and y + h <= 100):
                    raise _bad(f"{segment['id']}: zoom_pct stays inside the picture and is at least 10% wide and tall.")
            if not isinstance(segment.get("comment", ""), str) or len(segment.get("comment", "")) > 80:
                raise _bad(f"{segment['id']}: comment is a text of up to 80 characters.")
            if not segment["events"]:
                raise _bad(f"{segment['id']}: a moment needs its event.")
        card = plan["summary_card"]
        if card.get("include") and not 1 <= _number(card.get("seconds", 6.0)) <= 30:
            raise _bad("The summary card lasts from 1 to 30 s.")
        plan["sources"]["video"]["path"], plan["sources"]["report"]["path"]
    except (KeyError, TypeError, AttributeError) as exc:
        raise _bad(f"The plan is missing a field: {exc}") from exc
    if not segments and not card.get("include"):
        raise _bad("Nothing is included: there is nothing to render.")
    return plan


def _verified(source: dict[str, Any], what: str) -> Path:
    path = Path(source["path"])
    if not path.is_file():
        raise ValidationError("replay_source_missing", f"The {what} of the plan is not there: {path}")
    if file_sha256(path) != source["sha256"]:
        raise ValidationError(
            "replay_source_changed", f"The {what} changed after the plan was made ({path.name}). Make a new plan."
        )
    return path


def _run(command: list[str]) -> None:
    try:
        done = subprocess.run(command, capture_output=True, timeout=_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        raise ValidationError("replay_render_error", f"ffmpeg took more than {_TIMEOUT_S} s.") from None
    if done.returncode != 0:
        lines = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValidationError("replay_render_error", f"ffmpeg failed: {lines[-1] if lines else 'unknown error'}")


def _encoder() -> dict[str, Any]:
    from via.analyzers.media_probe import binary

    found = subprocess.run([binary("ffmpeg"), "-hide_banner", "-encoders"], capture_output=True, timeout=60).stdout
    version = subprocess.run([binary("ffmpeg"), "-version"], capture_output=True, timeout=60).stdout
    facts = {"ffmpeg": version.decode("utf-8", "replace").splitlines()[0]}
    if b" libx264 " in found:
        return {**facts, "video": "libx264", "options": ["-c:v", "libx264", "-preset", "fast", "-crf", "18"],
                "license_note": "libx264 is GPL. The FFmpeg installed on this machine is used; VIA ships no binary."}
    return {**facts, "video": "mpeg4", "options": ["-c:v", "mpeg4", "-q:v", "3"],
            "license_note": "FFmpeg's own MPEG-4 encoder (libx264 is not installed); quality is lower."}


_OUTPUT = [
    "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-color_range", "tv", "-video_track_timescale", "90000",
    # Uncompressed in the clips: AAC pads every file it writes, and joined pads would drift the sound away.
    "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "2",
]
_SILENCE = ["-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000"]


def _segment_clip(
    video: Path, info: dict[str, Any], segment: dict[str, Any], span: tuple[float, float], rate: float,
    panel: Path, head: Path | None, encoder: list[str], out: Path,
) -> int:
    """One moment. ``span`` is (first frame second, seconds of source). Returns the frames written."""
    from via.analyzers.media_probe import INPUT_GUARD, binary, input_url, seek_options

    first, length = span
    speed = segment.get("speed", 1.0)
    frames = max(1, round(length / speed * rate))
    seconds = frames / rate
    before, after = seek_options(video, max(0.0, first - 0.0005))
    cut = f"trim=start={first - 0.0005:.6f}:duration={length:.6f}," if after else f"trim=duration={length:.6f},"
    zoom = segment.get("zoom_pct")
    crop = "" if not zoom else "crop=iw*{2}/100:ih*{3}/100:iw*{0}/100:ih*{1}/100,".format(*zoom)
    left, top, width, height = draw.VIDEO_BOX
    # An untagged HD recording is BT.709; assuming BT.601 would shift its colors.
    matrix = "" if info.get("color_space") or info["height"] < 720 else "in_color_matrix=bt709:"
    background = "0x{:02x}{:02x}{:02x}".format(*draw.BACKGROUND)
    graph = (
        f"[0:v:0]{cut}setpts=(PTS-STARTPTS)/{speed},{crop}"
        f"scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos:"
        f"{matrix}out_color_matrix=bt709:out_range=tv,"
        f"pad={draw.SIZE[0]}:{draw.SIZE[1]}:{left}+({width}-iw)/2:{top}+({height}-ih)/2:color={background},"
        f"fps={rate}:start_time=0,tpad=stop_mode=clone:stop_duration=1,format=yuv420p[base];"
        "[1:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[panel];[base][panel]overlay=0:0[v]"
    )
    inputs = [*INPUT_GUARD, *before, "-i", input_url(video), "-i", f"file:{panel}"]
    last = "[v]"
    if head is not None:
        x, y, span_w, _ = draw.GRAPH_BOX
        inputs += ["-i", f"file:{head}"]
        graph += (
            ";[2:v]scale=out_color_matrix=bt709:out_range=tv,format=yuva420p[head];"
            f"[v][head]overlay=x='{x}+{span_w - 4}*min(t/{seconds:.6f},1)':y={y + 26}:eval=frame[vh]"
        )
        last = "[vh]"
    with_sound = speed == 1.0 and info.get("audio_streams")
    if with_sound:
        trim = f"atrim=start={first:.6f}:duration={length:.6f}" if after else f"atrim=duration={length:.6f}"
        graph += f";[0:a:0]aresample=async=1:first_pts=0,{trim},asetpts=PTS-STARTPTS,apad[a]"
        sound = "[a]"
    else:
        sound = f"{2 if head is None else 3}:a"
        inputs += _SILENCE
    _run([
        binary("ffmpeg"), "-v", "error", "-nostdin", "-y", *inputs, "-filter_complex", graph, "-map", last,
        "-map", sound, "-frames:v", str(frames), "-t", f"{seconds:.6f}", *encoder, *_OUTPUT, str(out),
    ])
    return frames


def _card_clip(card: Path, seconds: float, rate: float, encoder: list[str], out: Path) -> int:
    from via.analyzers.media_probe import binary

    frames = round(seconds * rate)
    _run([
        binary("ffmpeg"), "-v", "error", "-nostdin", "-y", "-loop", "1", "-framerate", str(rate), "-i", f"file:{card}",
        *_SILENCE, "-map", "0:v", "-map", "1:a", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-frames:v", str(frames), "-t", f"{frames / rate:.6f}", *encoder, *_OUTPUT, str(out),
    ])
    return frames


def render(plan_path: Path, out_dir: Path | None, approved: bool) -> dict[str, Any]:
    """``replay.mp4`` and ``manifesto.json`` next to the plan (or in ``out_dir``); never over an existing file."""
    if not approved:
        raise ValidationError(
            "replay_not_approved",
            "Rendering needs --approve, given only after the person saw the previews and agreed to the plan.",
        )
    plan = load_plan(plan_path)
    sources = plan["sources"]
    video = _verified(sources["video"], "video")
    report_path = _verified(sources["report"], "report")
    log_path = None if sources.get("log") is None else _verified(sources["log"], "log")
    report = json.loads(report_path.read_text(encoding="utf-8"))

    from via.analyzers.media_probe import binary, packet_stamps, probe_video

    info = probe_video(video)
    time_base, stamps = packet_stamps(video)
    if not stamps:
        raise ValidationError("replay_no_stamps", "Some frames carry no time stamp. Convert the file to MP4 or MKV.")
    origin = info["container_start_time_s"] or 0.0
    stamps = [(t - origin, pts) for t, pts in stamps if t >= origin - 0.0005]
    rate = min(60.0, info.get("average_fps") or 60.0)
    rate = round(rate) if abs(rate - round(rate)) < 0.05 else rate
    frame_s = 1.0 / (info.get("average_fps") or rate)

    log = None
    if log_path is not None:
        log = planning.load_log(log_path, sources["log"].get("source"), sources["log"].get("process"))
    declared = {key: str(value)[:60] for key, value in (plan.get("declared") or {}).items()
                if key in planning.script.DECLARED_LABELS}

    out = out_dir if out_dir is not None else plan_path.resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    target = Path(resolve_output_path(out, "replay.mp4"))
    encoder = _encoder()
    segments, clips, position = [], [], 0

    with tempfile.TemporaryDirectory(prefix="via_replay_") as folder:
        work = Path(folder)
        head = work / "head.png"
        draw.playhead().save(head)
        for number, segment in enumerate(s for s in plan["segments"] if s.get("include", True)):
            inside = [(t, pts) for t, pts in stamps if segment["start_s"] - 0.0005 <= t < segment["end_s"] - 0.0005]
            if not inside:
                raise _bad(f"{segment['id']}: the video has no frame between {segment['start_s']} and {segment['end_s']} s.")
            first, last = inside[0], inside[-1]
            span = (first[0], last[0] - first[0] + frame_s)
            try:
                assets = planning.segment_assets(report, segment, log)
            except (KeyError, StopIteration) as exc:
                raise _bad(f"{segment['id']}: it cites evidence that the report does not have ({exc}).") from exc
            panel = work / f"panel{number}.png"
            assets["panel"].save(panel)
            clip = work / f"clip{number}.mov"
            written = _segment_clip(
                video, info, segment, span, rate, panel, head if assets["graph"] else None, encoder["options"], clip
            )
            speed, zoom = segment.get("speed", 1.0), segment.get("zoom_pct")
            transforms = [{"kind": "fit", "box_px": list(draw.VIDEO_BOX)}, {"kind": "retime", "fps": rate}]
            if speed != 1.0:
                transforms.append({"kind": "speed", "factor": speed})
            if zoom:
                transforms.append({"kind": "crop", "box_pct": zoom})
            comment = segment.get("comment", "")
            segments.append({
                "id": segment["id"], "kind": "source", "asset": "video",
                "output_ms": [round(1000 * position / rate, 3), round(1000 * (position + written) / rate, 3)],
                "output_frames": [position, position + written - 1],
                "source_pts": [first[1], last[1]], "source_s": [round(first[0], 6), round(last[0], 6)],
                "source_frames": len(inside), "transforms": transforms,
                "audio": "source" if speed == 1.0 and info.get("audio_streams") else "silence",
                "evidence": sorted({i for event in segment["events"] for i in event["evidence"]}),
                "on_screen": assets["on_screen"],
                **({"author_comment": comment} if comment else {}),
            })
            clips.append(clip)
            position += written

        summary = planning.summary_assets(report, declared, log) if plan["summary_card"].get("include") else None
        if summary:
            card, clip = work / "card.png", work / "card.mov"
            summary["card"].save(card)
            written = _card_clip(card, plan["summary_card"].get("seconds", 6.0), rate, encoder["options"], clip)
            segments.append({
                "id": "resumo", "kind": "card",
                "output_ms": [round(1000 * position / rate, 3), round(1000 * (position + written) / rate, 3)],
                "output_frames": [position, position + written - 1],
                "on_screen": summary["on_screen"], "declared_by_person": summary["declared"],
            })
            clips.append(clip)
            position += written

        listing = work / "clips.txt"
        listing.write_text("".join(f"file '{clip.name}'\n" for clip in clips), encoding="utf-8")
        joined = work / "replay.mp4"
        _run([binary("ffmpeg"), "-v", "error", "-nostdin", "-y", "-f", "concat", "-i", str(listing),
              "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(joined)])
        # Copied last, and only then: a failed render leaves nothing behind that looks finished.
        ensure_not_input(target)
        with joined.open("rb") as done, target.open("xb") as final:
            while block := done.read(1 << 20):
                final.write(block)

    manifest = {
        "manifest_version": MANIFEST_VERSION, "via_version": __version__,
        "report_schema_version": report.get("schema_version"),
        "assets": [
            {"id": "video", "name": video.name, "sha256": sources["video"]["sha256"], "time_base": time_base},
            {"id": "report", "name": report_path.name, "sha256": sources["report"]["sha256"],
             "analysis_id": report.get("analysis_id")},
            *([{"id": "log", "name": log_path.name, "sha256": sources["log"]["sha256"]}] if log_path else []),
        ],
        "sync": report.get("log_sync"),
        "plan": {"name": plan_path.name, "sha256": file_sha256(plan_path)},
        "approved_by_user": True,
        "declared_by_person": declared,
        "encoder": {key: value for key, value in encoder.items() if key != "options"},
        "segments": segments,
        "output": {"name": target.name, "sha256": file_sha256(target), "frames": position, "fps": rate,
                   "width": draw.SIZE[0], "height": draw.SIZE[1]},
    }
    manifest_path = Path(resolve_output_path(out, "manifesto.json"))
    atomic_write_json(manifest, manifest_path)
    return {
        "replay": str(target), "manifest": str(manifest_path), "seconds": round(position / rate, 2),
        "segments": len(segments), "encoder": encoder["video"],
    }
