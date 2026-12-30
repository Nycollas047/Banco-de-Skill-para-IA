"""Capture environment sidecars for game visual regression testing.

One JSON file per image, in image order. The goal is to stop a visual difference from being
attributed to one variable when several changed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from via.core import ValidationError

FIELDS = (
    "game", "game_version", "build", "os", "kernel", "proton", "wine", "gpu", "cpu", "driver", "mesa",
    "time_of_day", "weather", "ground_wetness", "hud", "game_vignette", "exposure_settled", "camera_position",
    "graphics_api", "resolution", "graphics_preset", "upscaler", "frame_generation", "shader", "shader_preset", "world_seed", "captured_at", "capture_id",
)
_IDENTITY = {"captured_at", "capture_id"}


def load_environment(paths: Sequence[Path], image_count: int) -> dict[str, Any]:
    if len(paths) != image_count:
        raise ValidationError(
            "capture_meta_count", f"Give one --capture-meta per image: {image_count} images, {len(paths)} files."
        )
    captures: list[dict[str, Any]] = []
    unknown: set[str] = set()
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValidationError("bad_capture_meta", f"Cannot read {path.name}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValidationError("bad_capture_meta", f"{path.name} must contain a JSON object.")
        unknown.update(k for k in data if k not in FIELDS)
        captures.append({k: data[k] for k in FIELDS if k in data})

    comparisons: list[dict[str, Any]] = []
    for index, other in enumerate(captures[1:], start=2):
        base = captures[0]
        changed = {
            k: [base.get(k), other.get(k)]
            for k in FIELDS
            if k not in _IDENTITY and k in base and k in other and base[k] != other[k]
        }
        unverified = [k for k in FIELDS if k not in _IDENTITY and (k in base) != (k in other)]
        if len(changed) > 1:
            verdict = "several_variables_changed"
        elif unverified:
            verdict = "incomplete_metadata"
        elif changed:
            verdict = "one_variable_changed"
        else:
            verdict = "no_recorded_change"
        comparisons.append({"candidate": f"img{index}", "changed": changed, "recorded_on_one_side_only": unverified, "verdict": verdict})
    return {
        "captures": captures,
        "comparisons": comparisons,
        "ignored_fields": sorted(unknown),
        "note": "A visual match does not show compatibility: audio, input, startup, stability and network are not tested.",
    }
