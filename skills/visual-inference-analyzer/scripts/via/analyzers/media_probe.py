"""Video container and stream facts, read with ffprobe (optional dependency). Nothing is decoded here."""

from __future__ import annotations

import json
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from via.core import ValidationError

_TIMEOUT_S = 120
_HDR_TRANSFERS = {"smpte2084": "PQ (ST 2084)", "arib-std-b67": "HLG"}
# Local files only, and only real containers: playlists (HLS, concat) could pull in other files.
INPUT_GUARD = [
    "-protocol_whitelist", "file,pipe",
    "-format_whitelist", "mov,matroska,avi,mpeg,mpegts,mpegvideo,flv,ogg,gif,asf,ivf,yuv4mpegpipe,h264,hevc,wav,mp3,flac,aac,aiff",
]


def binary(name: str) -> str:
    found = shutil.which(name)
    if found is None:
        raise ValidationError(
            "ffmpeg_missing", f"{name} was not found. Install FFmpeg, or export the frames and use --frames.",
        )
    return found


def input_url(path: Path) -> str:
    """``file:`` form, so a name such as ``http:x`` or ``-y`` is read as a file."""
    if not path.is_file():
        raise ValidationError("video_not_found", f"Media file not found: {path}")
    return f"file:{path.resolve()}"


# What ffprobe prints when the file ends before its own index or header says it should
_CUT_MARKS = ("partial file", "ended prematurely", "truncat")


def _ffprobe(args: list[str], url: str, notes: list[str] | None = None) -> str:
    command = [binary("ffprobe"), "-v", "error", *INPUT_GUARD, *args, url]
    try:
        done = subprocess.run(command, capture_output=True, timeout=_TIMEOUT_S, check=False)
    except subprocess.TimeoutExpired:
        raise ValidationError("video_probe_error", f"ffprobe took more than {_TIMEOUT_S} s.") from None
    if done.returncode != 0:
        message = done.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValidationError("video_probe_error", f"ffprobe could not read the video: {message[-1] if message else ''}")
    if notes is not None:
        for line in done.stderr.decode("utf-8", "replace").splitlines():
            if any(mark in line.lower() for mark in _CUT_MARKS):
                notes.append(line.split("] ", 1)[-1].strip())
                break
    return done.stdout.decode("utf-8", "replace")


def _number(value: Any, kind: type = float) -> Any:
    try:
        return kind(value)
    except (TypeError, ValueError):
        return None


def _rate(value: Any) -> float | None:
    try:
        rate = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return round(float(rate), 4) if rate > 0 else None


def incomplete_warning(message: str, info: dict[str, Any], readable: int) -> str:
    declared, duration = info.get("declared_frames"), info.get("duration_s")
    claims = f", although it declares {declared}" if declared and declared > readable else ""
    length = f" Its header says {duration:g} s." if duration else ""
    count = f" Only {readable} frames could be read{claims}." if readable else ""
    return (
        f"The video file is incomplete or damaged (ffprobe: {message}).{count}"
        f"{length} Get a complete copy: moving the window cannot recover what is missing."
    )


def frame_timestamps_ms(path: Path, notes: list[str] | None = None) -> list[float]:
    """Presentation times of the video packets, sorted (packets are stored in decode order).

    Empty when any frame carries no time: frames and times could not be matched one to one.
    """
    out = _ffprobe(["-select_streams", "v:0", "-show_entries", "packet=pts_time", "-of", "csv=p=0"], input_url(path), notes)
    stamps = [_number(line.split(",")[0]) for line in out.splitlines() if line.strip()]
    if any(value is None for value in stamps):
        return []
    return sorted(value * 1000.0 for value in stamps)


def packet_stamps(path: Path) -> tuple[str | None, list[tuple[float, int]]]:
    """(time base, (seconds, integer pts) of every video packet in presentation order); [] if any is missing."""
    url = input_url(path)
    base = _ffprobe(["-select_streams", "v:0", "-show_entries", "stream=time_base", "-of", "csv=p=0"], url)
    out = _ffprobe(["-select_streams", "v:0", "-show_entries", "packet=pts,pts_time", "-of", "csv=p=0"], url)
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        fields = line.split(",")
        pts, seconds = _number(fields[0], int), _number(fields[1]) if len(fields) > 1 else None
        if pts is None or seconds is None:
            return None, []
        rows.append((seconds, pts))
    name = next((part.strip().rstrip(",") for part in base.splitlines() if part.strip()), None)
    return name, sorted(rows)


# Streams without an index: a fast seek lands on a later key frame, up to a second after the time asked for.
_INEXACT_SEEK = {"mpegts", "mpeg", "mpegvideo"}


def seek_options(path: Path, start_s: float) -> tuple[list[str], list[str]]:
    """ffmpeg options for before and after ``-i`` so that decoding starts exactly at ``start_s``."""
    if start_s <= 0:
        return [], []
    option = ["-ss", f"{start_s:.6f}"]
    names = _ffprobe(["-show_entries", "format=format_name", "-of", "csv=p=0"], input_url(path)).strip().split(",")
    return ([], option) if _INEXACT_SEEK & set(names) else (option, [])


_LOSSLESS_AUDIO = ("flac", "alac", "wavpack", "tta", "mlp", "truehd", "ape")


def _audio_facts(stream: dict[str, Any], container: dict[str, Any]) -> dict[str, Any]:
    codec = stream.get("codec_name") or "unknown"
    return {
        "codec": codec,
        "sample_rate": _number(stream.get("sample_rate"), int) or 0,
        "channels": _number(stream.get("channels"), int) or 0,
        "channel_layout": stream.get("channel_layout"),
        "bit_rate": _number(stream.get("bit_rate"), int),
        "duration_s": _number(stream.get("duration") or container.get("duration")),
        "start_time_s": _number(stream.get("start_time")),
        "lossy_codec": None if codec == "unknown" else not (codec.startswith("pcm_") or codec in _LOSSLESS_AUDIO),
    }


def probe_audio(path: Path) -> dict[str, Any]:
    """Codec, rate, channels and timing of the first audio stream of any media file."""
    data = json.loads(_ffprobe(["-show_format", "-show_streams", "-of", "json"], input_url(path)))
    stream = next((s for s in data.get("streams") or [] if s.get("codec_type") == "audio"), None)
    if stream is None:
        raise ValidationError("no_audio_stream", f"The file has no audio stream: {path.name}")
    return _audio_facts(stream, data.get("format") or {})


def audio_gaps_ms(path: Path) -> dict[str, Any]:
    """Discontinuities between consecutive audio packets, as written in the file."""
    out = _ffprobe(
        ["-select_streams", "a:0", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0"],
        input_url(path),
    )
    packets, undated = [], 0
    for line in out.splitlines():
        if not line.strip():
            continue
        fields = line.split(",")
        stamp = _number(fields[0])
        length = _number(fields[1]) if len(fields) > 1 else None
        if stamp is not None and length is not None:
            packets.append((stamp, length))
        else:
            undated += 1
    packets.sort()
    jumps = [(b[0] - a[0] - a[1]) * 1000.0 for a, b in zip(packets, packets[1:])]
    return {
        "packets": len(packets),
        "packets_without_timing": undated,
        "gaps_over_5ms": sum(j > 5.0 for j in jumps) if jumps else None,
        "overlaps_over_5ms": sum(j < -5.0 for j in jumps) if jumps else None,
        "largest_ms": round(max(jumps, key=abs), 2) if jumps else None,
    }


def interval_stats(stamps_ms: list[float]) -> dict[str, Any] | None:
    """How regular the timestamps are. This describes the file, not what a display showed."""
    if len(stamps_ms) < 2:
        return None
    intervals = np.diff(np.asarray(stamps_ms, dtype=np.float64))
    median = float(np.median(intervals))
    if median <= 0:
        return None
    gaps = intervals[intervals > 1.5 * median]
    edges = np.array([0.0, 0.5, 0.9, 1.1, 1.5, 2.5, 4.5]) * median
    counts = np.histogram(intervals, bins=np.append(edges, max(float(intervals.max()), edges[-1]) + 1.0))[0]
    return {
        "count": int(intervals.size),
        "median_ms": round(median, 3),
        "histogram_vs_median": dict(zip(
            ("under 0.5x", "0.5-0.9x", "0.9-1.1x", "1.1-1.5x", "1.5-2.5x", "2.5-4.5x", "4.5x or more"),
            (int(n) for n in counts))),
        "missing_frames_estimated": int((np.rint(gaps / median) - 1).sum()),
        "p95_ms": round(float(np.percentile(intervals, 95)), 3),
        "max_ms": round(float(intervals.max()), 3),
        "long_gaps": int((intervals > 1.5 * median).sum()),
        "variable": bool(np.abs(intervals - median).max() > max(1.0, 0.1 * median)),
    }


def probe_video(path: Path) -> dict[str, Any]:
    """Format, size, codec, color tags, rate and duration of the first video stream."""
    data = json.loads(_ffprobe(["-show_format", "-show_streams", "-of", "json"], input_url(path)))
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise ValidationError("video_probe_error", "The file has no video stream.")
    container = data.get("format") or {}

    rotation = 0
    for side in video.get("side_data_list") or []:
        if "rotation" in side:
            rotation = int(_number(side["rotation"]) or 0)
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValidationError("video_probe_error", "The video stream has no size.")
    if abs(rotation) % 180 == 90:
        width, height = height, width

    pix_fmt = video.get("pix_fmt")
    depth = _number(video.get("bits_per_raw_sample"), int)
    if depth is None and pix_fmt:
        depth = 12 if "12" in pix_fmt.replace("yuv420", "") else 10 if "p10" in pix_fmt else 8
    transfer = video.get("color_transfer")
    if transfer in _HDR_TRANSFERS:
        hdr = f"HDR indicated by the transfer tag: {_HDR_TRANSFERS[transfer]}"
    elif transfer in ("bt709", "smpte170m", "iec61966-2-1"):
        hdr = "SDR indicated by the transfer tag"
    else:
        hdr = "unknown: no transfer tag"

    return {
        "container": container.get("format_name"),
        "codec": video.get("codec_name"),
        "profile": video.get("profile"),
        "width": width,
        "height": height,
        "rotation_applied_deg": rotation,
        "pixel_format": pix_fmt,
        "bit_depth": depth,
        "color_space": video.get("color_space"),
        "color_transfer": transfer,
        "color_primaries": video.get("color_primaries"),
        "color_range": video.get("color_range"),
        "hdr": hdr,
        "bit_rate": _number(video.get("bit_rate") or container.get("bit_rate"), int),
        "average_fps": _rate(video.get("avg_frame_rate")),
        "nominal_fps": _rate(video.get("r_frame_rate")),
        "duration_s": _number(video.get("duration") or container.get("duration")),
        "declared_frames": _number(video.get("nb_frames"), int),
        "audio_streams": sum(1 for s in streams if s.get("codec_type") == "audio"),
        "start_time_s": _number(video.get("start_time")),
        "container_start_time_s": _number(container.get("start_time")),
        "audio": next((_audio_facts(s, container) for s in streams if s.get("codec_type") == "audio"), None),
        "origin": "unknown: the file does not say how it was captured or re-encoded",
    }
