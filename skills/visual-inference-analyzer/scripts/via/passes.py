"""GPU pass timings declared by the caller, shown next to a visual comparison.

This is telemetry passed through, not something measured from the images.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from via.core import ValidationError

NOTE = (
    "Pass times were declared in --gpu-passes, not measured by VIA. A visual change can only be put down "
    "to one pass when that effect alone was changed between the two captures."
)


def _times(value: Any, where: str) -> dict[str, float]:
    if not isinstance(value, dict) or not value:
        raise ValidationError("bad_gpu_passes", f"{where} must be a non-empty object of pass name to milliseconds.")
    for name, ms in value.items():
        if isinstance(ms, bool) or not isinstance(ms, (int, float)) or not math.isfinite(ms) or ms < 0:
            raise ValidationError("bad_gpu_passes", f"{where}: '{name}' is not a time in milliseconds.")
    return {str(k): float(v) for k, v in value.items()}


def _table(entry: Any, where: str) -> dict[str, Any]:
    if not isinstance(entry, dict) or "reference" not in entry or "candidate" not in entry:
        raise ValidationError("bad_gpu_passes", f"{where} needs 'reference' and 'candidate'.")
    a, b = _times(entry["reference"], f"{where}.reference"), _times(entry["candidate"], f"{where}.candidate")
    rows = [
        {
            "pass": name, "reference_ms": a.get(name), "candidate_ms": b.get(name),
            "delta_ms": round(b[name] - a[name], 3) if name in a and name in b else None,
        }
        for name in dict.fromkeys([*a, *b])
    ]
    common = [r for r in rows if r["delta_ms"] is not None]
    return {
        "passes": rows,
        "common_total_delta_ms": round(sum(r["delta_ms"] for r in common), 3) if common else None,
        "only_on_one_side": [r["pass"] for r in rows if r["delta_ms"] is None],
    }


def load_passes(path: Path) -> dict[str, Any]:
    """``{"reference": {...}, "candidate": {...}, "scenes": {name: {...}}}``; ``scenes`` is optional."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValidationError("bad_gpu_passes", f"Cannot read {path.name}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValidationError("bad_gpu_passes", f"{path.name} must contain a JSON object.")
    out: dict[str, Any] = {"source": "declared_telemetry", "note": NOTE}
    if "reference" in data or "candidate" in data:
        out["overall"] = _table(data, path.name)
    scenes = data.get("scenes")
    if scenes is not None:
        if not isinstance(scenes, dict):
            raise ValidationError("bad_gpu_passes", "'scenes' must be an object.")
        out["scenes"] = {str(k): _table(v, f"scenes.{k}") for k, v in scenes.items()}
    if "overall" not in out and "scenes" not in out:
        raise ValidationError("bad_gpu_passes", f"{path.name} has neither 'reference'/'candidate' nor 'scenes'.")
    return out
