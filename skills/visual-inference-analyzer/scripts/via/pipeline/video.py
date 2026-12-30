"""Read a window of frames from a video or a folder, one at a time, and run the sequence analysis."""

from __future__ import annotations

import os
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from PIL import Image

from via.core import DEFAULT_MAX_MEGAPIXELS, ValidationError, resolve_output_path

TEMPORAL_MAPS = ("timeline", "temporal_outliers", "flow", "evidence_frames", "ghost_map")
MAX_FRAMES_LIMIT = 3600
_DECODE_TIMEOUT_S = 900
_FRAME_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _target_size(width: int, height: int, limit: int) -> tuple[int, int]:
    target = min(limit, width)
    return target, max(1, round(height * target / width))


def video_frames(path: Path, info: dict[str, Any], size: tuple[int, int], start_s: float, count: int) -> Iterator[np.ndarray]:
    """RGB frames decoded by ffmpeg through a pipe, without duplicating or dropping any."""
    from via.analyzers.media_probe import INPUT_GUARD, binary, input_url, seek_options

    width, height = size
    before, after = seek_options(path, start_s)
    command = [
        binary("ffmpeg"), "-v", "error", "-nostdin", *INPUT_GUARD, *before,
        "-i", input_url(path), *after, "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", str(count),
        "-fps_mode", "passthrough", "-vf", f"scale={width}:{height}:flags=area", "-pix_fmt", "rgb24",
        "-f", "rawvideo", "pipe:1",
    ]
    length = width * height * 3
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        watchdog = threading.Timer(_DECODE_TIMEOUT_S, process.kill)
        watchdog.start()
        produced = 0
        try:
            assert process.stdout is not None
            while True:
                data = process.stdout.read(length)
                if len(data) < length:
                    break
                produced += 1
                yield np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3).copy()
            process.wait()
            if process.returncode != 0:
                errors.seek(0)
                lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                raise ValidationError(
                    "video_decode_error",
                    f"ffmpeg stopped after {produced} frame(s): {lines[-1] if lines else 'unknown error'}",
                )
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()


SCAN_LIMIT = 36000


def exclusion_boxes(args: Any, warnings: list[str] | None = None) -> list[tuple[float, float, float, float]]:
    """The --exclude-rect areas of a video run, saying once how they are treated."""
    from via.core import parse_exclude_rects

    rects = parse_exclude_rects(args.exclude_rect)
    if rects and warnings is not None:
        warnings.append(
            f"{len(rects)} area(s) left out with --exclude-rect: each is held as in the first frame, so nothing that "
            "changes there is counted. Percentages still refer to the whole picture."
        )
    return rects


def hold_areas(frames: Iterator[np.ndarray], rects: list[tuple[float, float, float, float]]) -> Iterator[np.ndarray]:
    """Every frame with the left-out areas copied from the first one (a HUD, a counter, particles)."""
    patches: list[tuple[slice, slice, np.ndarray]] | None = None
    for rgb in frames:
        if rects and patches is None:
            height, width = rgb.shape[:2]
            patches = []
            for x, y, w, h in rects:
                area = (
                    slice(int(y * height / 100.0), int(np.ceil((y + h) * height / 100.0))),
                    slice(int(x * width / 100.0), int(np.ceil((x + w) * width / 100.0))),
                )
                patches.append((*area, rgb[area].copy()))
        elif patches:
            rgb = rgb.copy()
            for rows, cols, first in patches:
                rgb[rows, cols] = first
        yield rgb


def scan_repeats(path: Path, info: dict[str, Any], width: int, start_s: float, end_s: float) -> dict[str, Any] | None:
    """Repeated frames only, over a long stretch: far cheaper than the full analysis, by the same rule."""
    from via.analyzers.media_probe import frame_timestamps_ms
    from via.analyzers.motion import is_duplicate
    from via.core import to_luma

    origin = (info["container_start_time_s"] or 0.0) * 1000.0
    stamps = [(t - origin) / 1000.0 for t in frame_timestamps_ms(path)]
    stamps = [t for t in stamps if start_s - 0.0005 <= t <= end_s][:SCAN_LIMIT]
    if len(stamps) < 3:
        return None
    duplicate, previous = [], None
    size = _target_size(info["width"], info["height"], width)
    for rgb in video_frames(path, info, size, start_s, len(stamps)):
        luma = to_luma(rgb)
        if previous is not None:
            duplicate.append(is_duplicate(luma - previous))
        previous = luma
    if len(duplicate) != len(stamps) - 1:
        return None
    return {"times_s": stamps, "duplicate": duplicate}


def folder_frames(paths: list[Path], limit: int) -> Iterator[tuple[str, np.ndarray]]:
    size: tuple[int, int] | None = None
    for path in paths:
        try:
            with Image.open(path) as image:
                if image.width * image.height > DEFAULT_MAX_MEGAPIXELS * 1e6:
                    raise ValidationError("image_too_large", f"Frame above {DEFAULT_MAX_MEGAPIXELS:g} MP: {path.name}")
                rgb = image.convert("RGB")
                if size is None:
                    size = _target_size(rgb.width, rgb.height, limit)
                elif abs((rgb.width / rgb.height) / (size[0] / size[1]) - 1.0) > 0.02:
                    raise ValidationError(
                        "frame_size_mismatch", f"Frame aspect ratio differs from the first frame: {path.name}"
                    )
                yield path.name, np.asarray(rgb.resize(size, Image.Resampling.BOX), dtype=np.uint8)
        except (OSError, ValueError, SyntaxError) as exc:
            raise ValidationError("frame_decode_error", f"Cannot read frame {path.name}: {exc}") from exc


def run_video(args: Any, *, grid: tuple[int, int], maps: set[str]) -> dict[str, Any]:
    """Payload for ``--video`` or ``--frames --motion``; writes the requested maps."""
    from via.analyzers.motion import SequenceAnalyzer

    analyzer = SequenceAnalyzer(grid=grid)
    count, width = args.video_max_frames, args.video_width
    payload: dict[str, Any] = {}
    warnings: list[str] = []
    stamps: list[float] | None = None
    zero_ms = 0.0  # the stamp that counts as second 0 of the file

    if args.video is not None:
        from via.analyzers.media_probe import frame_timestamps_ms, incomplete_warning, probe_video

        info = probe_video(args.video)
        payload["media"] = info
        size = _target_size(info["width"], info["height"], width)
        cut: list[str] = []
        all_stamps = frame_timestamps_ms(args.video, cut)
        rects = exclusion_boxes(args, warnings)
        for index, rgb in enumerate(hold_areas(video_frames(args.video, info, size, args.video_start, count), rects)):
            analyzer.add(f"frame_{index:05d}", rgb)
        if all_stamps and analyzer.count:
            # ffmpeg counts --video-start from the start of the file, which may be before the picture starts.
            origin = zero_ms = (info["container_start_time_s"] or 0.0) * 1000.0
            # Frames before the start are hidden by the file itself, as when an MP4 was cut without re-encoding.
            all_stamps = [t for t in all_stamps if t >= origin - 0.5]
            first = origin + args.video_start * 1000.0
            window = [t for t in all_stamps if t >= first - 0.5][: analyzer.count]
            if len(window) == analyzer.count:
                stamps = window
                payload["window"] = {"start_ms": round(window[0] - origin, 3), "end_ms": round(window[-1] - origin, 3)}
            else:
                warnings.append("Timestamps do not match the decoded frames one to one; timing is not reported.")
        elif analyzer.count:
            warnings.append(
                "Some frames of this file carry no time stamp, so no time is reported. Convert it to MP4 or MKV first."
            )
        if info["color_transfer"] in ("smpte2084", "arib-std-b67"):
            warnings.append("HDR transfer: luma values are encoded code values, not nits, and no tone mapping is applied."
                            + ("" if getattr(args, "hdr_video", False) else " Add --check-hdr to measure nits."))
        if getattr(args, "hdr_video", False):
            from via.analyzers.hdr_video import measure_hdr_video

            payload["hdr"] = measure_hdr_video(args.video, info, args.hdr_samples)
            warnings.extend(payload["hdr"]["warnings"])
            if rects:
                warnings.append("--exclude-rect is not applied to the HDR measurements: nits are read on the whole picture.")
            if payload["hdr"]["hdr_status"] != "verified_hdr":
                warnings.append(payload["hdr"]["status_message"])
        payload["source"] = {"video": args.video.name, "start_s": args.video_start, "max_frames": count}
        total = len(all_stamps) if all_stamps else None
        payload["coverage"] = {"analyzed_frames": analyzer.count, "total_frames": total}
        if cut:
            payload["coverage"]["file_incomplete"] = True
            warnings.insert(0, incomplete_warning(cut[0], info, total or analyzer.count))
        if cut and analyzer.count < count:
            pass  # the advice about widening the window would be wrong: the frames are not in the file
        elif total is None and analyzer.count == count:
            warnings.append(f"Stopped at --video-max-frames ({count}); the video may go on after that.")
        elif total is not None and total > analyzer.count:
            warnings.append(
                f"Only {analyzer.count} of {total} frames were analyzed. Move the window with --video-start or widen it with --video-max-frames."
            )
    else:
        from via.analyzers.temporal import _timestamps

        if not args.frames.is_dir():
            raise ValidationError("frames_not_found", f"--frames must be a directory: {args.frames}")
        paths = sorted(p for p in args.frames.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES)
        all_stamps = _timestamps(args.timestamps, len(paths)) if len(paths) >= 3 else None
        rects = exclusion_boxes(args, warnings)
        names: list[str] = []
        held = hold_areas((names.append(name) or rgb for name, rgb in folder_frames(paths[:count], width)), rects)
        for index, rgb in enumerate(held):
            analyzer.add(names[index], rgb)
        stamps = None if all_stamps is None else all_stamps[: analyzer.count]
        payload["source"] = {"frames": args.frames.name, "max_frames": count}
        if len(paths) > count:
            warnings.append(f"Only the first {count} of {len(paths)} frames were analyzed (--video-max-frames).")
        payload["coverage"] = {"analyzed_frames": analyzer.count, "total_frames": len(paths)}

    if analyzer.count == 0:
        warnings.append("No frame was read in this window; check --video-start and the file.")
    result = analyzer.result(stamps)
    payload["sequence"] = result
    payload["warnings"] = warnings
    repeats = (result.get("duplicates") or {}).get("count") or 0
    if args.video is not None and analyzer.count >= 30 and repeats >= 0.9 * (analyzer.count - 1):
        warnings.append(
            f"Almost nothing moves in the analyzed window ({repeats} of {analyzer.count - 1} frames repeat): a title, a black opening "
            "or a frozen picture. It says nothing about the rest: choose a moving part with --video-start."
        )
    flashes = result.get("flashes") or {}
    if flashes.get("intervals_s"):
        offset = zero_ms / 1000.0
        flashes["intervals_s"] = [[round(a - offset, 3), round(b - offset, 3)] for a, b in flashes["intervals_s"]]
        where = ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in flashes["intervals_s"][:5])
        warnings.append(_FLASH_WARNING.format(where=where))
    if stamps is not None and len(stamps) == analyzer.count and result["status"] == "ok":
        clock = "video" if args.video is not None else "frames"
        seconds = [(t - zero_ms) / 1000.0 for t in stamps]
        payload["timeline"] = _timeline(result, seconds, clock)
        if getattr(args, "sync_mark", None):
            payload["_frame_times_s"] = seconds  # for the alignment with the log; removed before output
    if maps and args.out_dir is not None and result["status"] == "ok":
        payload["artifacts"] = _write_maps(args, analyzer, result, maps)
    if args.video is not None and (args.audio or args.av_sync):
        from via.pipeline.audio import run_av

        run_av(args, payload, analyzer, stamps, maps)
    return payload


_LISTED_MOMENTS = 20
_FLASH_WARNING = (
    "Flash screening: more than three flashes in one second at {where}. Warn the person before showing it; this is a "
    "screening after WCAG 2.3.1, not a certified test or medical advice. Hard cuts counted there may be the flashes."
)


def _timeline(result: dict[str, Any], seconds: list[float], clock: str) -> dict[str, Any]:
    """The analyzed window and the moments behind the figures that count particular frames."""
    transitions = result["transitions"]
    names = [transitions[0]["from"], *(row["to"] for row in transitions)]
    at = dict(zip(names, (round(t, 3) for t in seconds)))
    median = (result.get("timing") or {}).get("median_ms")
    found = {
        "duplicates.count": [row["to"] for row in transitions if row["duplicate"]],
        "cuts.count": [row["to"] for row in transitions if row["probable_cut"]],
        "instability.max_outlier_pct": [result["instability"].get("peak_frame")],
        "ghosting.frames_with_candidate": [(result.get("ghosting") or {}).get("peak_frame")],
        "luminance.step_count": [step["frame"] for step in (result.get("luminance") or {}).get("steps", [])],
        "timing.long_gaps": [
            row["to"] for row in transitions if median and row.get("interval_ms", 0.0) > 1.5 * median
        ],
    }
    moments = {key: [at[name] for name in rows if name in at] for key, rows in found.items()}
    return {
        "clock": clock,
        "start_s": round(seconds[0], 3),
        "end_s": round(seconds[-1], 3),
        "moments": {key: rows[:_LISTED_MOMENTS] for key, rows in moments.items() if rows},
        # the ghosting peak is one frame out of the candidates, not all of them
        "partial": sorted(
            {key for key, rows in moments.items() if len(rows) > _LISTED_MOMENTS}
            | ({"ghosting.frames_with_candidate"} if moments["ghosting.frames_with_candidate"] else set())
        ),
    }


def _write_maps(args: Any, analyzer: Any, result: dict[str, Any], maps: set[str]) -> dict[str, str]:
    from via.visualization import video_maps as draw

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = (args.video or args.frames).stem or "sequence"
    artifacts: dict[str, str] = {}

    def target(suffix: str) -> Path:
        artifacts[suffix] = str(resolve_output_path(args.out_dir, f"{stem}_{suffix}.png", args.overwrite))
        return Path(artifacts[suffix])

    if "timeline" in maps:
        draw.render_timeline(result, analyzer.luma_means, target("timeline"))
    if "temporal_outliers" in maps and analyzer.peak is not None:
        draw.render_outlier_frequency(
            analyzer.outlier_frequency(), analyzer.peak["frames"][1], target("temporal_outliers"),
            colormap=args.colormap,
        )
    if "flow" in maps and analyzer.fastest is not None:
        draw.render_flow(analyzer.fastest, target("flow"))
    if "evidence_frames" in maps and analyzer.peak is not None:
        draw.render_evidence_frames(analyzer.peak, target("evidence_frames"))
    if "ghost_map" in maps and analyzer.effects.peak is not None:
        draw.render_ghost(analyzer.effects.peak, target("ghost_map"))
    return artifacts


_SHEET_FRAMES = 4


def _panel_views(text: str) -> list[str]:
    from via.visualization.video_maps import PANEL_VIEWS

    names = list(PANEL_VIEWS) if text.strip() == "all" else [n.strip() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in PANEL_VIEWS]
    if unknown or not names:
        raise ValidationError("bad_panel", f"--panel takes 'all' or some of: {', '.join(PANEL_VIEWS)}.")
    return list(dict.fromkeys(names))


def _panel_region_specs(path: Path, window: int = 0) -> list[dict[str, Any]]:
    """The regions file of --regions, where each entry may also say from when to when it counts.

    ``window`` 0 is the single panel; 1 and 2 are the two sides of a comparison, where ``rect_2`` moves a
    rectangle on the second side (a character that stands elsewhere there).
    """
    import json

    from via.analyzers.semantic_roi import load_regions

    specs = load_regions(path)
    if len(specs) > 6:
        raise ValidationError("invalid_regions", "The panel graph takes up to 6 regions.")
    items = json.loads(path.read_text(encoding="utf-8"))["regions"]
    for letter, spec, item in zip("ABCDEF", specs, items):
        if spec["role"] != "measure":
            raise ValidationError("invalid_regions", f"Region {spec['name']!r}: the panel only measures; role 'exclude' is not used.")
        first, last = item.get("from_s", 0.0), item.get("to_s")
        numbers = [first] if last is None else [first, last]
        if not all(isinstance(n, (int, float)) and not isinstance(n, bool) and 0 <= n < float("inf") for n in numbers) or (
            last is not None and last <= first
        ):
            raise ValidationError("invalid_regions", f"Region {spec['name']!r}: from_s and to_s are video seconds, to_s after from_s.")
        spec.update(letter=letter, from_s=float(first), to_s=None if last is None else float(last))
        if "rect_2" in item:
            if not window:
                raise ValidationError("invalid_regions", f"Region {spec['name']!r}: rect_2 is for a comparison (--compare-start).")
            try:
                x, y, w, h = (float(v) for v in item["rect_2"])
            except (TypeError, ValueError):
                raise ValidationError("invalid_regions", f"Region {spec['name']!r}: rect_2 is [x, y, width, height] in percent.") from None
            if not (0 <= x and 0 <= y and w > 0 and h > 0 and x + w <= 100.001 and y + h <= 100.001):
                raise ValidationError("invalid_regions", f"Region {spec['name']!r}: rect_2 must stay inside 0..100 percent.")
            if window == 2:
                spec.pop("mask_path", None)
                spec.update(polygon=[(x, y), (x + w, y), (x + w, y + h), (x, y + h)], rect=(x, y, w, h))
    return specs


def _measure_regions(specs: list[dict[str, Any]], frames: Iterator[np.ndarray], seconds: list[float], size: tuple[int, int]) -> list[str]:
    """Fill each spec with one mean per frame (None outside its time) and say when a fixed region stops meaning one place."""
    from via.analyzers.motion import _CUT_CHANGED_PCT, _CUT_MAX_CORRELATION, STEP, _global_shift, _overlap_ncc
    from via.analyzers.semantic_roi import rasterize
    from via.core import to_luma

    masks = []
    for spec in specs:
        mask = rasterize(spec, size)
        if not mask.any():
            raise ValidationError("invalid_regions", f"Region {spec['name']!r} is smaller than one pixel at this width.")
        masks.append(mask)
        ys, xs = np.nonzero(mask)
        spec["points"] = (
            [(x / 100 * (size[0] - 1), y / 100 * (size[1] - 1)) for x, y in spec["polygon"]] if "polygon" in spec
            else [(xs.min(), ys.min()), (xs.max(), ys.min()), (xs.max(), ys.max()), (xs.min(), ys.max())]
        )
        spec["values"] = []
    cuts: list[list[float]] = [[] for _ in specs]
    moved = [0 for _ in specs]
    counted = [0 for _ in specs]
    previous = None
    for seconds_now, rgb in zip(seconds, frames):
        luma = to_luma(rgb)
        cut = shifted = False
        changed = 0.0 if previous is None else float(np.mean(np.abs(luma - previous) > STEP)) * 100.0
        if changed > 0.5:
            dx, dy = _global_shift(previous, luma)
            cut = changed > _CUT_CHANGED_PCT and _overlap_ncc(previous, luma, dx, dy)[0] < _CUT_MAX_CORRELATION
            shifted = not cut and (dx, dy) != (0, 0)
        for i, (spec, mask) in enumerate(zip(specs, masks)):
            inside = seconds_now >= spec["from_s"] - 1e-3 and (spec["to_s"] is None or seconds_now <= spec["to_s"] + 1e-3)
            spec["values"].append(round(float(luma[mask].mean()) * 255.0, 2) if inside else None)
            if inside:
                spec["rgb_sum"] = spec.get("rgb_sum", 0.0) + rgb[mask].mean(axis=0)
            if inside and counted[i]:
                if cut:
                    cuts[i].append(seconds_now)
                moved[i] += shifted
            counted[i] += inside
        previous = luma
    said: dict[str, list[dict[str, Any]]] = {}  # the same sentence about several regions is written once
    for spec, times, shifts, count in zip(specs, cuts, moved, counted):
        if not count:
            said.setdefault("nenhum quadro da janela cai no tempo dela.", []).append(spec)
        if times:
            shown = ", ".join(f"{t:.2f} s" for t in times[:4])
            said.setdefault(f"corte provável ou mudança brusca em {shown}; antes e depois são cenas diferentes.", []).append(spec)
        if shifts:
            said.setdefault(
                f"a imagem se desloca em {shifts} de {count} quadros; o retângulo fica parado e pode medir outro lugar.", []
            ).append(spec)
    return [
        (f"Região {who[0]['letter']} ({who[0]['name']})" if len(who) == 1 else "Regiões " + ", ".join(w["letter"] for w in who))
        + f": {sentence}"
        for sentence, who in said.items()
    ]


def _clip_cut(frames: Iterator[np.ndarray]) -> tuple[int, bool]:
    """One black-and-white cut for the whole window, from the histogram of every frame."""
    from via.analyzers.photometric import _otsu_from_hist
    from via.core import to_luma

    hist = np.zeros(256, dtype=np.int64)
    for rgb in frames:
        hist += np.bincount(np.rint(to_luma(rgb) * 255.0).astype(np.uint8).ravel(), minlength=256)
    cut, uniform, _eta = _otsu_from_hist(hist)
    return int(cut), bool(uniform)


def _write_clip(images: Iterator[Image.Image], size: tuple[int, int], fps: float, encoder: list[str], out: Path) -> None:
    """Pipe RGB frames into ffmpeg; the file appears only when it is whole."""
    from via.analyzers.media_probe import binary

    partial = out.with_name(f".{out.stem}.partial.mp4")
    command = [
        binary("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
        "-r", f"{fps:.6f}", "-i", "pipe:0", "-an",
        # Convert with BT.709 and say so in the file: an untagged clip is read differently by each player,
        # and the colours of a map are its values.
        "-vf", "scale=out_color_matrix=bt709:out_range=tv", *encoder, "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        f"file:{partial.resolve()}",
    ]
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        watchdog = threading.Timer(_DECODE_TIMEOUT_S, process.kill)
        watchdog.start()
        try:
            assert process.stdin is not None
            try:
                for image in images:
                    process.stdin.write(image.tobytes())
                process.stdin.close()
            except BrokenPipeError:
                pass  # ffmpeg said why on its error stream
            if process.wait() != 0:
                errors.seek(0)
                lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                raise ValidationError("panel_encode_error", f"ffmpeg failed: {lines[-1] if lines else 'unknown error'}")
            os.replace(partial, out)
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()
            partial.unlink(missing_ok=True)


def _window(path: Path, start: float, count: int, width: int) -> dict[str, Any]:
    """Size, rate and frame times of one window of one file."""
    from via.analyzers.media_probe import frame_timestamps_ms, incomplete_warning, probe_video

    info = probe_video(path)
    notes: list[str] = []
    origin = (info["container_start_time_s"] or 0.0) * 1000.0
    every = [t for t in frame_timestamps_ms(path, notes) if t >= origin - 0.5]
    times = [(t - origin) / 1000.0 for t in every if t >= origin + start * 1000.0 - 0.5][:count]
    size = _target_size(info["width"], info["height"], width)
    total = sum(1 for _ in video_frames(path, info, size, start, count))
    if total < 2:
        raise ValidationError("no_frames", f"Fewer than 2 frames at {start:g} s of {path.name}; check the start.")
    warnings = [incomplete_warning(notes[0], info, len(every) or total)] if notes else []
    if len(times) != total or times[-1] <= times[0]:
        rate = float(info.get("average_fps") or info.get("nominal_fps") or 30.0)
        times = [start + i / rate for i in range(total)]
        warnings.append(f"{path.name}: no usable time stamps, times counted at the average frame rate.")
    return {"path": path, "info": info, "size": size, "start": start, "times": times, "warnings": warnings}


def _nearest(offsets: list[float], targets: list[float]) -> list[int]:
    """For each target time the index of the closest frame; indices never go back."""
    picks, j = [], 0
    for target in targets:
        while j + 1 < len(offsets) and abs(offsets[j + 1] - target) <= abs(offsets[j] - target):
            j += 1
        picks.append(j)
    return picks


def _run_compare(args: Any, views: list[str], grid: tuple[int, int]) -> dict[str, Any]:
    """Two windows, paired by the time since each one started, with the same rectangles on both."""
    from via.core import atomic_save_png, dumps_strict_json, to_luma
    from via.ves.render import _encoder
    from via.visualization.video_maps import PANEL_VIEWS, CompareCanvas, panel_view

    other_path = args.compare_video or args.video
    other_start = args.video_start if args.compare_start is None else args.compare_start
    if not 0 <= other_start < float("inf"):
        raise ValidationError("bad_video_start", "--compare-start is a number of seconds, 0 or more.")
    one = _window(args.video, args.video_start, args.video_max_frames, args.video_width)
    two = _window(other_path, other_start, args.video_max_frames, args.video_width)
    ratio = (two["info"]["width"] / two["info"]["height"]) / (one["info"]["width"] / one["info"]["height"])
    if abs(ratio - 1.0) > 0.02:
        raise ValidationError("compare_aspect_mismatch", "The two videos have different shapes: the same rectangle would not "
                              "mean the same place. Crop them to one shape first.")
    size = one["size"]

    offsets_one = [t - one["times"][0] for t in one["times"]]
    offsets_two = [t - two["times"][0] for t in two["times"]]
    length = min(offsets_one[-1], offsets_two[-1])
    total = sum(1 for t in offsets_one if t <= length + 0.02)
    offsets = offsets_one[:total]
    picks_two = _nearest(offsets_two, offsets)
    fps = (total - 1) / offsets[-1]

    def side_one() -> Iterator[np.ndarray]:
        source = video_frames(one["path"], one["info"], size, one["start"], args.video_max_frames)
        for _ in range(total):
            yield next(source)
        source.close()

    def side_two() -> Iterator[np.ndarray]:
        source = video_frames(two["path"], two["info"], size, two["start"], args.video_max_frames)
        frame, at = next(source), 0
        for wanted in picks_two:
            while at < wanted:
                frame, at = next(source), at + 1
            yield frame
        source.close()

    warnings: list[str] = [*one["warnings"], *two["warnings"]]
    if abs(offsets_one[-1] - offsets_two[-1]) > 0.25:
        warnings.append(f"Os trechos têm durações diferentes: comparados os primeiros {length:.1f} s de cada.")
    if args.compare_video is not None:
        warnings.append("Arquivos diferentes: compressão e brilho da captura também mudam os números.")
    signatures = []
    for frames in (side_one(), side_two()):
        for index, rgb in enumerate(frames):
            if index == total // 2:
                small = Image.fromarray(rgb).resize(_target_size(size[0], size[1], _SCAN_WIDTH), Image.Resampling.BOX)
                signatures.append(_edge_signature(to_luma(np.asarray(small))))
    framing = round(float(np.sum(signatures[0] * signatures[1])), 2)
    if framing < _SAME_FRAMING:
        warnings.append(f"Os dois trechos não parecem o mesmo enquadramento (bordas {framing:.2f}): o mesmo retângulo "
                        "pode apontar lugares diferentes.")

    regions: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    if args.regions is not None:
        regions, others = _panel_region_specs(args.regions, 1), _panel_region_specs(args.regions, 2)
        if any(spec["from_s"] or spec["to_s"] is not None for spec in regions):
            raise ValidationError("invalid_regions", "In a comparison the rectangles count in the whole window: drop from_s and to_s.")
        for number, specs, frames in ((1, regions, side_one()), (2, others, side_two())):
            warnings += [f"Trecho {number}. {note}" for note in _measure_regions(specs, frames, offsets, size)]

    threshold = 0
    if "binary_entropy" in views:  # one cut for both sides, or white would not mean the same
        threshold, uniform = _clip_cut(rgb for frames in (side_one(), side_two()) for rgb in frames)
        if uniform:
            warnings.append("The windows have a single brightness level: the black-and-white view says nothing.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    encoder = _encoder()
    picks = sorted({round(i * (total - 1) / (_SHEET_FRAMES - 1)) for i in range(_SHEET_FRAMES)})
    stem = args.video.stem or "video"
    labels = tuple(
        f"trecho {n}: {window['path'].name[:40] + ', ' if args.compare_video is not None else ''}a partir de "
        f"{_clock(window['times'][0])}" for n, window in ((1, one), (2, two))
    )
    result: dict[str, Any] = {"mode": "video_compare", "files": [], "warnings": warnings, "views": {}, "summary_pt": []}
    for name in views:
        canvas = CompareCanvas(name, size, labels, regions or None, others or None, offsets)
        values: list[tuple[list[float], list[float]]] = []
        kept: list[Image.Image] = []

        def images() -> Iterator[Image.Image]:
            for index, pair in enumerate(zip(side_one(), side_two())):
                drawn = [panel_view(name, rgb, cut=threshold, grid=grid) for rgb in pair]
                numbers = tuple([round(v, 2) for v in item[1]] for item in drawn)
                values.append(numbers)
                image = canvas.frame(pair, (drawn[0][0], drawn[1][0]), offsets[index], index, numbers)
                if index in picks:
                    kept.append(image)
                yield image

        video = resolve_output_path(args.out_dir, f"{stem}_comparacao_{name}.mp4", args.overwrite)
        _write_clip(images(), canvas.size, fps, encoder["options"], video)
        sheet = Image.new("RGB", (canvas.size[0], canvas.size[1] * len(kept)))
        for row, image in enumerate(kept):
            sheet.paste(image, (0, row * canvas.size[1]))
        still = atomic_save_png(sheet, resolve_output_path(args.out_dir, f"{stem}_comparacao_{name}_quadros.png", args.overwrite))
        result["files"] += [str(video), str(still)]
        means = [[round(float(np.mean(column)), 2) for column in zip(*(v[side] for v in values))] for side in (0, 1)]
        result["views"][name] = {
            "title_pt": PANEL_VIEWS[name][0], "unit_pt": PANEL_VIEWS[name][2], "video": video.name, "sheet": still.name,
            "mean_window_1": means[0], "mean_window_2": means[1],
            "values_window_1": [v[0] for v in values], "values_window_2": [v[1] for v in values],
        }
        shown = [" | ".join(f"{v:.1f}" for v in side) for side in means]
        result["summary_pt"].append(
            f"{PANEL_VIEWS[name][0]}: {PANEL_VIEWS[name][2]}, trecho 1 = {shown[0]}, trecho 2 = {shown[1]} -> {video.name}"
        )

    if regions:
        result["regions"] = []
        for first, second in zip(regions, others):
            entry: dict[str, Any] = {"letter": first["letter"], "name": first["name"]}
            for key, spec in (("window_1", first), ("window_2", second)):
                red, green, blue = (spec["rgb_sum"] / total).tolist()
                entry[key] = {
                    "values": spec["values"], "mean_luma_0_255": round(float(np.mean(spec["values"])), 2),
                    "mean_rgb": [round(red, 1), round(green, 1), round(blue, 1)],
                    "red_over_blue": round(red / blue, 2) if blue >= 1.0 else None,
                }
            a, b = entry["window_1"], entry["window_2"]
            entry["luma_change"] = round(b["mean_luma_0_255"] - a["mean_luma_0_255"], 2)
            result["regions"].append(entry)
            colour = ""
            if a["red_over_blue"] is not None and b["red_over_blue"] is not None:
                colour = f"; vermelho ÷ azul {a['red_over_blue']:.2f} e {b['red_over_blue']:.2f}"
            result["summary_pt"].append(
                f"Região {entry['letter']} ({entry['name']}): brilho {a['mean_luma_0_255']:.1f} e {b['mean_luma_0_255']:.1f} "
                f"(diferença {entry['luma_change']:+.1f}){colour}"
            )
    result.update(
        source={
            "window_1": {"video": one["path"].name, "start_s": one["start"]},
            "window_2": {"video": two["path"].name, "start_s": two["start"]},
            "frames": total, "seconds": round(length, 3), "fps": round(fps, 4), "width": size[0], "height": size[1],
        },
        framing_edge_correlation=framing,
        frames_in_sheet=picks,
        black_white_cut=threshold if "binary_entropy" in views else None,
        encoder={"name": encoder["video"], "license_note": encoder["license_note"]},
        limits_pt=[
            "Os trechos são pareados pelo tempo desde o início de cada um, não pelo que acontece neles.",
            "Sem rect_2, o mesmo retângulo vale nos dois lados: confira nos quadros se apontam o mesmo lugar.",
            "A diferença mostra o que mudou na imagem; não diz por que mudou nem qual lado está certo.",
        ],
    )
    record = resolve_output_path(args.out_dir, f"{stem}_comparacao.json", args.overwrite)
    record.write_text(dumps_strict_json(result) + "\n", encoding="utf-8")
    result["files"].append(str(record))
    return result


def run_panel(args: Any) -> dict[str, Any]:
    """``--video X --panel VIEWS``: one side-by-side video per view, a sheet of frames and the numbers."""
    from via.analyzers.media_probe import frame_timestamps_ms, incomplete_warning, probe_video
    from via.core import atomic_save_png, dumps_strict_json, parse_grid
    from via.ves.render import _encoder
    from via.visualization.video_maps import PANEL_VIEWS, PanelCanvas, panel_view

    views = _panel_views(args.panel)
    if args.video is None:
        raise ValidationError("unsupported_option", "--panel needs --video.")
    if args.out_dir is None:
        raise ValidationError("missing_out_dir", "--panel writes videos: give --out-dir DIR.")
    if args.out_dir.exists() and not args.out_dir.is_dir():
        raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {args.out_dir}")
    if args.video_start < 0 or not args.video_start < float("inf"):
        raise ValidationError("bad_video_start", "--video-start is a number of seconds, 0 or more.")
    if not 3 <= args.video_max_frames <= MAX_FRAMES_LIMIT:
        raise ValidationError("bad_video_max_frames", f"--video-max-frames goes from 3 to {MAX_FRAMES_LIMIT}.")
    if not 64 <= args.video_width <= 1920:
        raise ValidationError("bad_video_width", "--video-width goes from 64 to 1920.")
    grid = parse_grid(args.grid)
    if args.compare_start is not None or args.compare_video is not None:
        return _run_compare(args, views, grid)

    info = probe_video(args.video)
    size = _target_size(info["width"], info["height"], args.video_width)
    start, count = args.video_start, args.video_max_frames
    cut_off: list[str] = []
    origin = (info["container_start_time_s"] or 0.0) * 1000.0
    every = [t for t in frame_timestamps_ms(args.video, cut_off) if t >= origin - 0.5]
    window = [(t - origin) / 1000.0 for t in every if t >= origin + start * 1000.0 - 0.5][:count]

    def frames() -> Iterator[np.ndarray]:
        return video_frames(args.video, info, size, start, count)

    warnings: list[str] = []
    total = sum(1 for _ in frames())
    if total == 0:
        raise ValidationError("no_frames", "No frame was read in this window; check --video-start and the file.")
    timed = len(window) == total
    if timed and total > 1 and window[-1] > window[0]:
        fps = (total - 1) / (window[-1] - window[0])
    else:
        fps = float(info.get("average_fps") or info.get("nominal_fps") or 30.0)
        warnings.append("The frames carry no usable time stamps: times are counted at the average frame rate.")
    seconds = window if timed else [start + i / fps for i in range(total)]
    if cut_off:
        warnings.insert(0, incomplete_warning(cut_off[0], info, len(every) or total))
    if len([t for t in every if t >= origin + start * 1000.0 - 0.5]) > total:
        warnings.append("The video goes on after this window: move it with --video-start or widen it with --video-max-frames.")
    if info["color_transfer"] in ("smpte2084", "arib-std-b67"):
        warnings.append("HDR transfer: the maps use encoded values without tone mapping, not nits.")

    threshold, uniform = _clip_cut(frames()) if "binary_entropy" in views else (0, False)
    if uniform:
        warnings.append("The window has a single brightness level: the black-and-white view says nothing.")

    regions = _panel_region_specs(args.regions) if args.regions is not None else []
    if regions:
        warnings += _measure_regions(regions, frames(), seconds, size)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    encoder = _encoder()
    picks = sorted({round(i * (total - 1) / (_SHEET_FRAMES - 1)) for i in range(_SHEET_FRAMES)})
    stem = args.video.stem or "video"
    result: dict[str, Any] = {"mode": "video_panel", "files": [], "warnings": warnings, "views": {}, "summary_pt": []}
    for name in views:
        canvas = PanelCanvas(name, size, regions, seconds)
        values: list[list[float]] = []
        kept: list[Image.Image] = []

        def images() -> Iterator[Image.Image]:
            for index, rgb in enumerate(frames()):
                view, numbers = panel_view(name, rgb, cut=threshold, grid=grid)
                values.append([round(v, 2) for v in numbers])
                image = canvas.frame(rgb, view, seconds[index], index, numbers)
                if index in picks:
                    kept.append(image)
                yield image

        video = resolve_output_path(args.out_dir, f"{stem}_painel_{name}.mp4", args.overwrite)
        _write_clip(images(), canvas.size, fps, encoder["options"], video)
        sheet = Image.new("RGB", (canvas.size[0], canvas.size[1] * len(kept)))
        for row, image in enumerate(kept):
            sheet.paste(image, (0, row * canvas.size[1]))
        still = atomic_save_png(sheet, resolve_output_path(args.out_dir, f"{stem}_painel_{name}_quadros.png", args.overwrite))
        result["files"] += [str(video), str(still)]
        columns = list(zip(*values))
        result["views"][name] = {
            "title_pt": PANEL_VIEWS[name][0], "unit_pt": PANEL_VIEWS[name][2], "video": video.name, "sheet": still.name,
            "min": [min(c) for c in columns], "max": [max(c) for c in columns],
            "mean": [round(float(np.mean(c)), 2) for c in columns], "values": values,
        }
        low, high = " | ".join(f"{min(c):.1f}" for c in columns), " | ".join(f"{max(c):.1f}" for c in columns)
        result["summary_pt"].append(f"{PANEL_VIEWS[name][0]}: {PANEL_VIEWS[name][2]} de {low} a {high} -> {video.name}")

    if regions:
        result["regions"] = []
        for region in regions:
            inside = [v for v in region["values"] if v is not None]
            entry = {key: region[key] for key in ("letter", "name", "from_s", "to_s", "values")}
            entry.update(frames=len(inside), min=min(inside, default=None), max=max(inside, default=None),
                         mean=round(float(np.mean(inside)), 2) if inside else None)
            result["regions"].append(entry)
            if inside:
                result["summary_pt"].append(
                    f"Região {region['letter']} ({region['name']}): brilho médio {entry['mean']:.1f}, de {entry['min']:.1f} a {entry['max']:.1f}"
                )
    result.update(
        source={"video": args.video.name, "start_s": start, "frames": total, "fps": round(fps, 4), "width": size[0], "height": size[1]},
        times_s=[round(t, 4) for t in seconds], frames_in_sheet=picks,
        black_white_cut=threshold if "binary_entropy" in views else None,
        encoder={"name": encoder["video"], "license_note": encoder["license_note"]},
        limits_pt=[
            "O painel mostra onde cada medida muda; não diz a causa nem se é defeito.",
            "Sem som, em cadência constante: travadas de um vídeo de taxa variável não aparecem no tempo do painel.",
            f"Os mapas são calculados na largura de análise ({size[0]} px), não na resolução original.",
        ],
    )
    record = resolve_output_path(args.out_dir, f"{stem}_painel.json", args.overwrite)
    record.write_text(dumps_strict_json(result) + "\n", encoding="utf-8")
    result["files"].append(str(record))
    return result


# -- quick scan of a whole video --------------------------------------------------------------------

_SCAN_WIDTH = 240
_STILL_MIN_S = 2.0
_ANCHOR_EVERY = 5  # frames between checks against the first frame of a still stretch (catches slow pans)
_ANCHOR_CHANGED_PCT = 35.0
_ANCHOR_CORRELATION = 0.8  # a flash or a change of light keeps the layout; a screen opening over the scene does not
_DARK_LEVEL, _DARK_MIN_S = 16.0, 0.5
_FROZEN_MIN_S = 0.5
_SPIKE_LEVELS, _PULSE_LEVELS, _PULSE_JUMPS = 8.0, 4.0, 6  # three up-and-down cycles; a menu opening has fewer
_SAME_FRAMING = 0.55
_LISTED = 8


def _clock(seconds: float) -> str:
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _edge_signature(luma: np.ndarray) -> np.ndarray:
    """Edge strength with zero mean and unit length: the layout of a picture, little affected by the colour of its light."""
    gy, gx = np.gradient(luma)
    edges = np.hypot(gx, gy)
    edges = edges - edges.mean()
    norm = float(np.linalg.norm(edges))
    return edges / norm if norm > 1e-9 else np.zeros_like(edges)


def _runs(flags: list[bool], seconds: list[float], frame_s: float, min_s: float) -> list[list[float]]:
    out, first = [], None
    for i, flag in enumerate([*flags, False]):
        if flag and first is None:
            first = i
        elif not flag and first is not None:
            if seconds[i - 1] - seconds[first] + frame_s >= min_s:
                out.append([round(seconds[first], 3), round(seconds[i - 1], 3)])
            first = None
    return out


def _brightness_events(means: list[float], cut: list[bool], seconds: list[float]) -> tuple[list[float], list[list[float]]]:
    """One-frame flashes, and stretches where the whole picture's brightness keeps jumping up and down."""
    delta = [0.0] + [0.0 if cut[i] else means[i] - means[i - 1] for i in range(1, len(means))]
    spikes = [
        round(seconds[i], 3) for i in range(1, len(means) - 1)
        if abs(delta[i]) > _SPIKE_LEVELS and abs(delta[i + 1]) > _SPIKE_LEVELS and delta[i] * delta[i + 1] < 0
    ]
    jumps = [(seconds[i], delta[i] > 0) for i in range(1, len(means)) if abs(delta[i]) >= _PULSE_LEVELS]
    pulsing: list[list[float]] = []
    for k in range(len(jumps) - _PULSE_JUMPS + 1):
        group = jumps[k:k + _PULSE_JUMPS]
        if group[-1][0] - group[0][0] > 1.0 or any(a[1] == b[1] for a, b in zip(group, group[1:])):
            continue
        if pulsing and group[0][0] <= pulsing[-1][1]:
            pulsing[-1][1] = round(group[-1][0], 3)
        else:
            pulsing.append([round(group[0][0], 3), round(group[-1][0], 3)])
    return spikes, pulsing


def run_scan(args: Any) -> dict[str, Any]:
    """``--video X --scan``: read the whole file small and say where to look, without judging what is there."""
    from via.analyzers.media_probe import frame_timestamps_ms, incomplete_warning, probe_video
    from via.analyzers.motion import _CUT_CHANGED_PCT, _CUT_MAX_CORRELATION, STEP, _global_shift, _overlap_ncc, is_duplicate
    from via.analyzers.temporal_effects import FlashMeter
    from via.core import atomic_save_png, dumps_strict_json, to_luma
    from via.visualization.video_maps import scan_sheet, scan_timeline_svg

    if args.video is None:
        raise ValidationError("unsupported_option", "--scan needs --video.")
    if args.out_dir is not None and args.out_dir.exists() and not args.out_dir.is_dir():
        raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {args.out_dir}")
    if not 0 <= args.video_start < float("inf"):
        raise ValidationError("bad_video_start", "--video-start is a number of seconds, 0 or more.")

    info = probe_video(args.video)
    size = _target_size(info["width"], info["height"], _SCAN_WIDTH)
    cut_off: list[str] = []
    origin = (info["container_start_time_s"] or 0.0) * 1000.0
    every = [t for t in frame_timestamps_ms(args.video, cut_off) if t >= origin - 0.5]
    window = [(t - origin) / 1000.0 for t in every if t >= origin + args.video_start * 1000.0 - 0.5]
    rate = float(info.get("average_fps") or info.get("nominal_fps") or 30.0)

    means: list[float] = []
    cut: list[bool] = []
    changed_pct: list[float] = []
    duplicate: list[bool] = []
    stretches: list[dict[str, Any]] = []
    previous = anchor = None
    current: dict[str, Any] = {}
    meter = FlashMeter()
    left_out: list[str] = []
    rects = exclusion_boxes(args, left_out)
    wanted: set[int] = set()
    if args.thumbnails and window:
        wanted = {int(i) for i in np.linspace(0, min(len(window), SCAN_LIMIT) - 1, min(24, len(window)))}
    spread: list[tuple[int, np.ndarray]] = []
    for index, rgb in enumerate(hold_areas(video_frames(args.video, info, size, args.video_start, SCAN_LIMIT), rects)):
        if index in wanted:
            spread.append((index, rgb.copy()))
        meter.add(rgb)
        luma = to_luma(rgb)
        is_cut = broke = False
        changed, repeated = 0.0, False
        if previous is not None:
            diff = luma - previous
            changed = float(np.mean(np.abs(diff) > STEP)) * 100.0
            repeated = is_duplicate(diff)
            if changed > 0.5:
                dx, dy = _global_shift(previous, luma)
                is_cut = changed > _CUT_CHANGED_PCT and _overlap_ncc(previous, luma, dx, dy)[0] < _CUT_MAX_CORRELATION
                broke = is_cut or (dx, dy) != (0, 0) or (
                    changed > _ANCHOR_CHANGED_PCT and _overlap_ncc(previous, luma, 0, 0)[0] < _ANCHOR_CORRELATION
                )
            if not broke and (index - current["first"]) % _ANCHOR_EVERY == 0:
                broke = _global_shift(anchor, luma) != [0, 0] or (
                    float(np.mean(np.abs(luma - anchor) > STEP)) * 100.0 > _ANCHOR_CHANGED_PCT
                    and _overlap_ncc(anchor, luma, 0, 0)[0] < _ANCHOR_CORRELATION
                )
        if previous is None or broke:
            current = {"first": index, "last": index, "thumb": rgb, "signature": None}
            stretches.append(current)
            anchor = luma
        current["last"] = index
        if index - current["first"] == int(round(rate)):  # one second in: past any transition
            current["thumb"], current["signature"] = rgb, _edge_signature(luma)
        means.append(float(luma.mean()) * 255.0)
        cut.append(is_cut)
        changed_pct.append(changed)
        duplicate.append(repeated)
        previous = luma

    total = len(means)
    if total < 3:
        raise ValidationError("no_frames", "Fewer than 3 frames were read; check --video-start and the file.")
    warnings: list[str] = list(left_out)
    timed = len(window) >= total and window[total - 1] > window[0]
    if timed:
        seconds = window[:total]
        fps = (total - 1) / (seconds[-1] - seconds[0])
    else:
        fps = rate
        seconds = [args.video_start + i / fps for i in range(total)]
        warnings.append("The frames carry no usable time stamps: times are counted at the average frame rate.")
    frame_s = 1.0 / fps
    if cut_off:
        warnings.insert(0, incomplete_warning(cut_off[0], info, len(every) or total))
    if total == SCAN_LIMIT and len(window) > total:
        warnings.append(f"Only the first {SCAN_LIMIT} frames were scanned: go on with --video-start {seconds[-1]:.0f}.")
    if info["color_transfer"] in ("smpte2084", "arib-std-b67"):
        warnings.append("HDR transfer: brightness is the encoded value without tone mapping, not nits.")

    still: list[dict[str, Any]] = []
    for item in stretches:
        first, last = item["first"], item["last"]
        length = seconds[last] - seconds[first] + frame_s
        level = float(np.mean(means[first:last + 1]))
        if length >= _STILL_MIN_S and item["signature"] is not None and level >= _DARK_LEVEL:
            still.append({
                "id": len(still) + 1, "start_s": round(seconds[first], 3), "end_s": round(seconds[last], 3),
                "seconds": round(length, 2), "frames": last - first + 1, "mean_luma_0_255": round(level, 1),
                "options": f"--video-start {seconds[first]:.2f} --video-max-frames {min(last - first + 1, MAX_FRAMES_LIMIT)}",
                "same_framing_as": [], "_signature": item["signature"], "_thumb": item["thumb"],
            })
    for i, one in enumerate(still):
        for other in still[i + 1:]:
            score = float(np.sum(one["_signature"] * other["_signature"]))
            if score >= _SAME_FRAMING:
                one["same_framing_as"].append({"id": other["id"], "edge_correlation": round(score, 2)})
                other["same_framing_as"].append({"id": one["id"], "edge_correlation": round(score, 2)})

    cuts = [round(seconds[i], 3) for i in range(total) if cut[i]]
    dark = _runs([m < _DARK_LEVEL for m in means], seconds, frame_s, _DARK_MIN_S)
    frozen = _runs(duplicate, seconds, frame_s, _FROZEN_MIN_S)
    spikes, pulsing = _brightness_events(means, cut, seconds)
    moving = sum(1 for c in changed_pct[1:] if c > 0.5)
    lone = [
        i for i in range(2, total - 1)
        if duplicate[i] and not duplicate[i - 1] and not duplicate[i + 1] and changed_pct[i - 1] > 0.5 and changed_pct[i + 1] > 0.5
    ]
    held = len(lone) > 0.2 * max(moving, 1)  # e.g. 30 fps content in a 60 fps recording
    isolated = [] if held else [round(seconds[i], 3) for i in lone]

    flashes = meter.result(seconds)
    if flashes.get("intervals_s"):
        warnings.insert(0, _FLASH_WARNING.format(where=", ".join(f"{_clock(a)} a {_clock(b)}" for a, b in flashes["intervals_s"][:5])))
    step = max(1, total // 1200)
    result: dict[str, Any] = {
        "mode": "video_scan",
        "source": {"video": args.video.name, "start_s": args.video_start, "frames": total, "fps": round(fps, 4),
                   "end_s": round(seconds[-1], 3), "width": size[0], "height": size[1]},
        "still_stretches": still, "cuts_s": cuts, "dark_s": dark, "frozen_s": frozen, "flashes_s": spikes,
        "pulsing_s": pulsing, "lone_repeats_s": isolated, "content_below_video_rate": held, "flash_screening": flashes,
        "timeline": {"times_s": [round(t, 3) for t in seconds[::step]],
                     "mean_luma_0_255": [round(float(np.mean(means[i:i + step])), 1) for i in range(0, total, step)]},
        "limits_pt": [
            "A varredura diz onde olhar; não diz se há defeito nem qual é a causa.",
            f"Lê os quadros com {size[0]} px de largura: movimento de câmera muito lento ou defeito pequeno pode passar.",
            "Mesmo enquadramento é um palpite pelas bordas; confira na folha antes de comparar dois trechos.",
            "Quadro repetido e piscada também vêm da gravação, da compressão ou do próprio jogo.",
        ],
        "warnings": warnings, "files": [],
    }

    def listed(items: list, show) -> str:
        more = f" e mais {len(items) - _LISTED}" if len(items) > _LISTED else ""
        return f"({len(items)}) " + ", ".join(show(i) for i in items[:_LISTED]) + more if items else ""

    def spans(items: list[list[float]]) -> str:
        return listed(items, lambda i: f"{_clock(i[0])} a {_clock(i[1])}")

    def moments(items: list[float]) -> str:
        return listed(items, _clock)

    summary = [f"Varredura: {total} quadros, de {_clock(seconds[0])} a {_clock(seconds[-1])}, {len(cuts)} corte(s) provável(is)."]
    if still:
        # One line per framing, the longest of each, so a menu seen ten times does not fill the list.
        chosen: list[dict[str, Any]] = []
        covered: set[int] = set()
        for s in sorted(still, key=lambda s: -s["seconds"]):
            if s["id"] not in covered and len(chosen) < _LISTED:
                chosen.append(s)
                covered.update([s["id"], *(m["id"] for m in s["same_framing_as"])])
        summary.append(
            f"Câmera parada: {len(still)} trecho(s) de {_STILL_MIN_S:g} s ou mais. O mais longo de cada enquadramento:"
        )
        for s in sorted(chosen, key=lambda s: s["start_s"]):
            alike = ", ".join(str(m["id"]) for m in s["same_framing_as"][:6])
            summary.append(
                f"  {s['id']}. {_clock(s['start_s'])} a {_clock(s['end_s'])}, brilho {s['mean_luma_0_255']:.0f}: {s['options']}"
                + (f" (parece o mesmo enquadramento de {alike})" if alike else "")
            )
    else:
        summary.append(f"Nenhum trecho de câmera parada com {_STILL_MIN_S:g} s ou mais.")
    for label, text in (
        ("Risco de clarões (mais de 3 por segundo; triagem, não certificação)", spans(flashes.get("intervals_s") or [])),
        ("Tela escura", spans(dark)), ("Imagem parada", spans(frozen)), ("Brilho pulsando", spans(pulsing)),
        ("Clarão de um quadro", moments(spikes)), ("Quadro repetido no meio do movimento", moments(isolated)),
    ):
        if text:
            summary.append(f"{label} {text}")
    if held:
        summary.append("O conteúdo se atualiza menos vezes que o vídeo (quadros repetidos a intervalos, como 30 em 60 fps).")
    pairs = [
        (abs(a["mean_luma_0_255"] - b["mean_luma_0_255"]), a, b)
        for i, a in enumerate(still) for b in still[i + 1:]
        if any(m["id"] == b["id"] for m in a["same_framing_as"])
    ]
    if pairs and max(p[0] for p in pairs) >= 10.0:
        _, a, b = max(pairs, key=lambda p: p[0])
        summary.append(
            f"Mesmo lugar com brilho diferente (trechos {a['id']} e {b['id']}): --video-start {a['start_s']:.2f} "
            f"--compare-start {b['start_s']:.2f} --video-max-frames {min(a['frames'], b['frames'], MAX_FRAMES_LIMIT)} "
            "--panel light_flow"
        )
    result["summary_pt"] = summary

    thumbs = [(s["id"], s["start_s"], s.pop("_thumb")) for s in still]
    for s in still:
        del s["_signature"]
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        stem = args.video.stem or "video"
        svg = resolve_output_path(args.out_dir, f"{stem}_varredura.svg", args.overwrite)
        svg.write_text(scan_timeline_svg(result, _clock), encoding="utf-8")
        result["files"].append(str(svg))
        if thumbs:
            sheet = atomic_save_png(
                scan_sheet(thumbs, _clock), resolve_output_path(args.out_dir, f"{stem}_varredura_trechos.png", args.overwrite)
            )
            result["files"].append(str(sheet))
        if spread:
            every_frame = scan_sheet([(n + 1, seconds[i], f) for n, (i, f) in enumerate(spread)], _clock,
                                     "Quadros ao longo do vídeo, com o tempo de cada um")
            result["files"].append(str(atomic_save_png(
                every_frame, resolve_output_path(args.out_dir, f"{stem}_varredura_miniaturas.png", args.overwrite))))
        record = resolve_output_path(args.out_dir, f"{stem}_varredura.json", args.overwrite)
        record.write_text(dumps_strict_json(result) + "\n", encoding="utf-8")
        result["files"].append(str(record))
    return result
