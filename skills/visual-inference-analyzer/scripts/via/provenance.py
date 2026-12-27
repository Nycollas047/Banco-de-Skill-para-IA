"""Name and SHA-256 of the video, audio, frame and log files behind a report."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

from via.input_quality import file_sha256

_FRAME_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def _entry(path: Path) -> dict[str, str] | None:
    try:
        return {"name": path.name, "sha256": file_sha256(path)}
    except OSError:
        return None


def _folder_entry(folder: Path, limit: int) -> dict[str, str] | None:
    """One digest for a frame folder: the digests of the analyzed frames, in order."""
    try:
        frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in _FRAME_SUFFIXES)[:limit]
        joined = "".join(file_sha256(p) for p in frames)
    except OSError:
        return None
    return {"name": folder.name, "sha256": hashlib.sha256(joined.encode("ascii")).hexdigest()} if frames else None


def source_files(args: argparse.Namespace) -> dict[str, dict[str, Any]]:
    """Report input id -> file facts. Images are hashed with their own input checks."""
    found: dict[str, dict[str, str] | None] = {}
    audio = list(args.audio or [])
    if args.video is not None:
        found["video"] = _entry(args.video)
        found["audio"] = _entry(audio[0]) if audio else found["video"]
    elif len(audio) == 1:
        found["audio"] = _entry(audio[0])
    else:
        found.update({f"audio{i}": _entry(p) for i, p in enumerate(audio, start=1)})
    if args.frames is not None:
        found["frames"] = _folder_entry(args.frames, args.video_max_frames)
    if args.fps_csv is not None:
        found["fps"] = _entry(args.fps_csv)
    return {key: value for key, value in found.items() if value}
