"""Audio-only analysis, and the audio side of a video run (levels and time relation)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from via.analyzers.audio import AudioAccumulator, compare
from via.analyzers.audio_io import open_audio
from via.core import resolve_output_path

AUDIO_MAPS = ("waveform", "spectrogram", "audio_spectrum", "levels", "audio_diff")
AV_MAPS = ("av_timeline",)
MAX_SECONDS_LIMIT = 3600


def accumulate(path: Path, start_s: float, max_s: float, *, force_ffmpeg: bool = False) -> tuple[dict, AudioAccumulator]:
    info, blocks = open_audio(path, start_s, max_s, force_ffmpeg=force_ffmpeg)
    acc = AudioAccumulator(info["sample_rate"], info["channels"], info.get("channel_layout"))
    for block in blocks:
        acc.add(block)
    acc.finish()
    return info, acc


def _input_warnings(name: str, info: dict[str, Any]) -> list[str]:
    found = []
    if info.get("lossy_codec"):
        found.append(f"{name}: lossy codec; clipping and high-frequency content may differ from the source.")
    elif info.get("lossy_codec") is None:
        found.append(f"{name}: the codec was not identified, so lossy compression cannot be excluded.")
    if info.get("non_finite_samples"):
        found.append(
            f"{name}: {info['non_finite_samples']} samples were not finite numbers and were replaced; "
            "levels and loudness describe the replaced signal."
        )
    return found


def _targets(args: Any, stem: str, artifacts: dict[str, str]):
    args.out_dir.mkdir(parents=True, exist_ok=True)

    def target(suffix: str, name: str | None = None) -> Path:
        key = name or suffix
        artifacts[key] = str(resolve_output_path(args.out_dir, f"{stem}_{key}.png", args.overwrite))
        return Path(artifacts[key])

    return target


def _write_audio_maps(
    args: Any, items: list[tuple[Path, AudioAccumulator, dict]], comparison: dict | None, maps: set[str]
) -> dict[str, str]:
    from via.visualization import audio_maps as draw

    artifacts: dict[str, str] = {}
    usable = [(p, a, r) for p, a, r in items if r["status"] == "ok"]
    if not usable:
        return artifacts
    for index, (path, acc, result) in enumerate(items):
        if result["status"] != "ok":
            continue
        target = _targets(args, path.stem or "audio", artifacts)
        suffix = "" if len(items) == 1 else f"_{'ab'[index]}"
        if "waveform" in maps:
            draw.render_waveform(acc, result, target("waveform", f"waveform{suffix}"))
        if "spectrogram" in maps:
            draw.render_spectrogram(acc, result, target("spectrogram", f"spectrogram{suffix}"), colormap=args.colormap)
        if "levels" in maps:
            draw.render_levels(acc, result, target("levels", f"levels{suffix}"))
    target = _targets(args, usable[0][0].stem or "audio", artifacts)
    if "audio_spectrum" in maps:
        draw.render_spectrum([a for _, a, _ in usable], [p.name for p, _, _ in usable], target("audio_spectrum"))
    alignment = (comparison or {}).get("alignment") or {}
    if (
        "audio_diff" in maps and len(usable) == 2 and alignment.get("same_content_supported")
        and usable[0][1].rate == usable[1][1].rate
    ):
        draw.render_difference(usable[0][1], usable[1][1], alignment["candidate_lag_ms"], target("audio_diff"))
    return artifacts


def run_audio(args: Any, *, maps: set[str]) -> dict[str, Any]:
    """Payload for ``--audio`` (one file, or two to compare)."""
    warnings: list[str] = []
    entries, items = [], []
    for path in args.audio:
        info, acc = accumulate(path, args.audio_start, args.audio_max_seconds)
        result = acc.result()
        entries.append({"media": info, "audio": result})
        if result["status"] == "ok":
            entries[-1]["window_s"] = [
                round(args.audio_start, 3), round(args.audio_start + result["duration_analyzed_s"], 3)
            ]
        items.append((path, acc, result))
        warnings += _input_warnings(path.name, info)
        if info.get("truncated_file"):
            warnings.append(f"{path.name}: the file is shorter than its header says.")
        if result["status"] != "ok":
            warnings.append(f"{path.name}: no samples in this window; check --audio-start.")
        elif info.get("duration_s") and info["duration_s"] > args.audio_start + args.audio_max_seconds + 0.01:
            warnings.append(f"{path.name}: only {args.audio_max_seconds:g} s were analyzed (--audio-max-seconds).")
    payload: dict[str, Any] = {"source": {"start_s": args.audio_start, "max_seconds": args.audio_max_seconds}}
    comparison = None
    if len(entries) == 1:
        payload.update(entries[0])
    else:
        comparison = compare(items[0][1], items[1][1])
        payload["files"] = entries
        payload["comparison"] = comparison
        if items[0][1].rate != items[1][1].rate:
            warnings.append("Different sample rates: no difference map.")
    payload["warnings"] = warnings
    if maps and args.out_dir is not None:
        payload["artifacts"] = _write_audio_maps(args, items, comparison, maps)
    return payload


def _whole_file_events(args: Any, media: dict[str, Any], analyzer: Any, times: list[float]) -> dict[str, Any]:
    """Frame changes and brightness from --video-start to the end of the file, decoded small.

    The motion window holds a few seconds; an offset that grows only shows over a longer stretch.
    """
    import numpy as np

    from via.analyzers.media_probe import frame_timestamps_ms
    from via.analyzers.motion import STEP
    from via.core import to_luma
    from via.pipeline.video import SCAN_LIMIT, _target_size, exclusion_boxes, hold_areas, video_frames

    window = {"changes": analyzer.transitions, "luma": analyzer.luma_means, "times": times, "whole_file": False}
    base = (media["container_start_time_s"] or 0.0) * 1000.0
    stamps = [t for t in (frame_timestamps_ms(args.video, []) or []) if t >= base - 0.5]
    stamps = [t for t in stamps if t >= base + args.video_start * 1000.0 - 0.5][:SCAN_LIMIT]
    if len(stamps) <= analyzer.count:
        return window
    changes: list[dict[str, float]] = []
    luma_means: list[float] = []
    previous = None
    size = _target_size(media["width"], media["height"], 160)
    for rgb in hold_areas(video_frames(args.video, media, size, args.video_start, len(stamps)), exclusion_boxes(args)):
        luma = to_luma(rgb)
        luma_means.append(float(luma.mean(dtype=np.float64)) * 255.0)
        if previous is not None:
            changes.append({"changed_pct": float(np.mean(np.abs(luma - previous) > STEP)) * 100.0})
        previous = luma
    if len(luma_means) <= analyzer.count:
        return window
    return {
        "changes": changes, "luma": luma_means, "times": [(t - base) / 1000.0 for t in stamps[: len(luma_means)]],
        "whole_file": True,
    }


def run_av(args: Any, payload: dict[str, Any], analyzer: Any, stamps_ms: list[float] | None, maps: set[str]) -> None:
    """Add ``audio`` and ``av_sync`` to a video payload. Times are seconds from the start of the file."""
    from via.analyzers.av_sync import match_events, visual_events
    from via.analyzers.media_probe import audio_gaps_ms

    media = payload["media"]
    external = bool(args.audio)
    source = args.audio[0] if external else args.video
    sync: dict[str, Any] = {
        "status": "inconclusive",
        "audio_source": "separate file, assumed to start together with the video" if external else "track of the video",
        "streams": None,
        "events": None,
        "limitations": [
            "A consistent offset is a time relation, not proof that one event caused the other.",
            "The offset includes any delay authored into the content.",
            "Onsets are resolved to 10 ms and video events to one frame.",
        ],
    }
    payload["av_sync"] = sync
    if not external:
        if media["audio"] is None:
            sync["reason"] = "the video has no audio stream"
            return
        starts = (media["audio"]["start_time_s"], media["start_time_s"])
        audio_start = None if None in starts else starts[0] - starts[1]
        if audio_start is None:
            sync["limitations"].append("The file does not declare both stream start times: the start offset is unknown.")
        audio_duration = media["audio"]["duration_s"]
        sync["streams"] = {
            "audio_start_minus_video_start_ms": None if audio_start is None else round(audio_start * 1000.0, 1),
            "audio_minus_video_duration_ms": (
                None if audio_duration is None or media["duration_s"] is None
                else round((audio_duration - media["duration_s"]) * 1000.0, 1)
            ),
            "audio_packets": audio_gaps_ms(args.video),
        }
    if stamps_ms is None or analyzer.count < 3:
        sync["reason"] = "needs video timestamps and at least 3 frames"
        return

    base = (media["container_start_time_s"] or 0.0) * 1000.0
    times = [(t - base) / 1000.0 for t in stamps_ms]
    frame_s = float(sorted(b - a for a, b in zip(times, times[1:]))[(len(times) - 1) // 2])
    seen = _whole_file_events(args, media, analyzer, times)
    times = seen["times"]
    total = (payload.get("coverage") or {}).get("total_frames")
    sync["coverage"] = {
        "frames_read": len(times), "total_frames": total, "from_s": round(times[0], 3), "to_s": round(times[-1], 3),
    }
    if total and len(times) < total and not args.video_start:
        payload["warnings"].append(f"Sync was read from {len(times)} of {total} frames.")
    # One extra second on each side, so a shifted sound is still inside the window.
    start = max(0.0, times[0] - 1.0)
    length = times[-1] + frame_s + 1.0 - start
    info, acc = accumulate(source, start, length, force_ffmpeg=not external)
    result = acc.result()
    payload["audio"] = result
    payload["audio_media"] = info
    payload["warnings"] += _input_warnings(info["file"], info)
    payload["audio_window_s"] = [round(start, 3), round(start + result["duration_analyzed_s"], 3)]
    if result["status"] != "ok":
        sync["reason"] = "no audio samples in the video window"
        return
    visual = visual_events(seen["changes"], seen["luma"], times)
    audio = [start + onset["t_s"] for onset in acc.onsets()]
    events = match_events(visual, audio, frame_s, result["duration_analyzed_s"])
    sync["events"] = events
    sync["status"] = events["status"]
    sync["reason"] = events["reason"]

    if "av_timeline" in maps and args.out_dir is not None:
        from via.visualization.audio_maps import render_av_timeline

        artifacts = payload.setdefault("artifacts", {})
        render_av_timeline(
            times, [row["changed_pct"] for row in seen["changes"]], acc.envelope_db(), start,
            events, visual, audio, _targets(args, args.video.stem or "video", artifacts)("av_timeline"),
        )
    if maps and args.out_dir is not None:
        artifacts = payload.setdefault("artifacts", {})
        artifacts.update(_write_audio_maps(args, [(source, acc, result)], None, maps - {"audio_diff"}))
