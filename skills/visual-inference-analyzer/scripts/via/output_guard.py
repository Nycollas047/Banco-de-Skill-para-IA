"""Which files a command reads, and which existing files its outputs may replace."""

from __future__ import annotations

import argparse
from pathlib import Path

from via.core import ValidationError, ensure_not_input

_FILE_INPUTS = ("compare_video", 
    "fps_csv", "radiograph", "video", "timestamps", "regions", "goals", "from_report", "gpu_passes",
    "multiscene_targets", "multiscene_baseline", "replay_info", "replay_render",
    "scenelang", "boxes", "previous_round", "texture_request",
)
_LIST_INPUTS = ("images", "audio", "capture_meta", "diff_reports")
_MEDIA = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".exr", ".dng",
    ".csv", ".mp4", ".mkv", ".webm", ".mov", ".avi", ".wav", ".mp3", ".flac", ".ogg", ".m4a",
}


def input_paths(args: argparse.Namespace) -> list[Path]:
    """Every file named as an input, plus the media inside input folders."""
    paths = [getattr(args, name) for name in _FILE_INPUTS if getattr(args, name, None) is not None]
    for name in _LIST_INPUTS:
        paths += getattr(args, name, None) or []
    scene = getattr(args, "scene", None)
    if scene is not None and Path(scene).is_file():
        paths.append(Path(scene))
    folders = list(getattr(args, "compare_dirs", None) or [])
    folders += [getattr(args, name) for name in ("noise_dir", "target_dir", "frames") if getattr(args, name, None) is not None]
    for folder in folders:
        if Path(folder).is_dir():
            paths += [p for p in Path(folder).iterdir() if p.suffix.lower() in _MEDIA]
    return [Path(p) for p in paths]


def _is_earlier_result(path: Path) -> bool:
    """An empty file, or a .json that starts like one: what a previous run leaves behind."""
    if path.suffix.lower() != ".json" and path.stat().st_size:
        return False
    with path.open("rb") as handle:
        head = handle.read(256).lstrip()
    return not head or head[:1] in (b"{", b"[")


def check_outputs(args: argparse.Namespace) -> None:
    """Run before any analysis, so a bad output name costs nothing and writes nothing."""
    for name in ("report", "json_out", "export_lut", "multiscene_history"):
        value = getattr(args, name, None)
        if value is None:
            continue
        if str(value) == "-":
            flag = "--" + name.replace("_", "-")
            raise ValidationError(
                "bad_output_path",
                f"{flag} takes a file name; '-' does not mean the screen. Leave {flag} out to read the result on screen "
                "(--json prints an image report as JSON).",
            )
        ensure_not_input(value)
    for name in ("report", "json_out"):
        path = getattr(args, name, None)
        if path is None or args.overwrite or not path.is_file():
            continue
        if not _is_earlier_result(path):
            flag = "--" + name.replace("_", "-")
            raise ValidationError(
                "output_exists",
                f"{flag} would replace {path}, which is not an earlier JSON result. "
                "Give a new .json name, or add --overwrite if you do want to replace it.",
                {"path": str(path)},
            )
