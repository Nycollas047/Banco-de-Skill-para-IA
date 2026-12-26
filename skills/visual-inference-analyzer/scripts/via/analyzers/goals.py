"""Declared scene goals (SceneLang or hand written) checked against measured regions.

A goal that parses is only *declared*. It is met or not met solely when a measurement of an annotated
region answers it; everything else is ``not_verifiable``. No SceneLang package is needed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from via.core import ValidationError

_MAX_BYTES = 1_000_000
_MAX_GOALS = 200
_PROVENANCE = ("hash", "compiler_version", "backend", "compiled_prompt")
# metric name: where the number lives in a region result
_METRICS = {
    "local_luminance_difference": lambda r: None if not r.get("surround") else abs(r["surround"]["luma_delta"]),
    "local_color_difference": lambda r: None if not r.get("surround") else r["surround"]["color_delta_e76"],
    "saturation_mean": lambda r: r.get("saturation_mean"),
    "luma_mean": lambda r: r.get("luma_mean"),
    "contrast_p95_p05": lambda r: r.get("contrast_p95_p05"),
}


def _invalid(message: str) -> ValidationError:
    return ValidationError("invalid_goals", message)


def _parse(path: Path, raw: bytes) -> Any:
    try:
        text = raw.decode("utf-8")
        if path.suffix.lower() not in (".yaml", ".yml"):
            return json.loads(text)
    except (UnicodeDecodeError, ValueError) as exc:
        raise _invalid(f"Cannot read goals file: {exc}") from None
    try:
        import yaml
    except ImportError:
        raise _invalid("A YAML goals file needs PyYAML; install it or give the same content as JSON.") from None
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise _invalid(f"Cannot read goals file: {exc}") from None


def load_goals(path: Path) -> dict[str, Any]:
    """``{"entities": [{"entity": ..., "goals": {...}}]}``, or one such entity, plus optional provenance."""
    try:
        if path.stat().st_size > _MAX_BYTES:
            raise _invalid("Goals file is larger than 1 MB.")
        raw = path.read_bytes()
    except OSError as exc:
        raise _invalid(f"Cannot read goals file: {exc}") from None
    data = _parse(path, raw)
    entries = data.get("entities", [data]) if isinstance(data, dict) else None
    if not isinstance(entries, list) or not entries:
        raise _invalid('Expected {"entities": [{"entity": "player", "goals": {...}}]}.')

    goals: list[dict[str, Any]] = []
    for entry in entries:
        entity = entry.get("entity") if isinstance(entry, dict) else None
        declared = entry.get("goals") if isinstance(entry, dict) else None
        if not isinstance(entity, str) or not 0 < len(entity) <= 64 or not isinstance(declared, dict):
            raise _invalid("Each entry needs an 'entity' name and a 'goals' object.")
        for name, spec in declared.items():
            if not isinstance(spec, dict):
                raise _invalid(f"Goal {name!r} of {entity!r} must be an object.")
            for bound in ("minimum", "maximum", "maximum_mae_0_255", "maximum_change_e76"):
                value = spec.get(bound)
                if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    raise _invalid(f"Goal {name!r} of {entity!r}: {bound} must be a number.")
            goals.append({"entity": entity, "goal": str(name)[:64], "spec": spec})
    if not 0 < len(goals) <= _MAX_GOALS:
        raise _invalid(f"Expected 1 to {_MAX_GOALS} goals.")

    source = data.get("provenance") if isinstance(data.get("provenance"), dict) else {}
    return {
        "goals": goals,
        "file_sha256": hashlib.sha256(raw).hexdigest(),
        "provenance": {key: str(source[key])[:2000] for key in _PROVENANCE if key in source},
    }


def _check(goal: dict[str, Any], region: dict[str, Any]) -> tuple[str, Any, str | None]:
    """``(status, measured value, why)`` for one goal on one region."""
    name, spec = goal["goal"], goal["spec"]
    if not region.get("measurable"):
        return "not_verifiable", None, "the region has too few usable pixels"
    if name == "preservation" or "maximum_mae_0_255" in spec or "maximum_change_e76" in spec:
        # Keeping a region is about its pixels: a blur leaves the mean color where it was.
        key, limit_name = (
            ("color_delta_e76", "maximum_change_e76")
            if name != "preservation" and "maximum_change_e76" in spec else ("mae_0_255", "maximum_mae_0_255")
        )
        limit = spec.get(limit_name)
        change = region.get("change_vs_ref")
        if limit is None:
            return "not_verifiable", None, f"declare {limit_name}; this goal has no measurable limit without it"
        if not change or not change.get("measurable") or change.get(key) is None:
            return "not_verifiable", None, "needs a reference image comparable with this one"
        value = change[key]
        return ("measured_pass" if value <= limit else "measured_fail"), value, None
    metric = spec.get("metric") or {"saturation": "saturation_mean", "silhouette_contrast": "local_luminance_difference"}.get(name, name)
    if metric not in _METRICS:
        return "not_verifiable", None, f"no instrument for metric {metric!r}"
    value = _METRICS[metric](region)
    if value is None:
        return "not_verifiable", None, "the metric could not be measured on this region"
    low, high = spec.get("minimum"), spec.get("maximum")
    if low is None and high is None:
        return "not_verifiable", round(value, 4), "no numeric minimum or maximum; a word such as 'moderate' is not a limit"
    met = (low is None or value >= low) and (high is None or value <= high)
    return ("measured_pass" if met else "measured_fail"), round(value, 4), None


def evaluate_goals(declared: dict[str, Any], regions: list[dict[str, Any]]) -> dict[str, Any]:
    items = []
    for goal in declared["goals"]:
        matched = [r for r in regions if goal["entity"] in (r.get("entity"), r.get("name"))]
        base = {"entity": goal["entity"], "goal": goal["goal"]}
        if not matched:
            items.append({**base, "region": None, "status": "not_verifiable", "measured": None,
                          "reason": "no annotated region carries this entity"})
        for region in matched:
            status, value, reason = _check(goal, region)
            items.append({**base, "region": region["name"], "status": status, "measured": value, "reason": reason,
                          "declared": goal["spec"]})
    counts = {s: sum(i["status"] == s for i in items) for s in ("measured_pass", "measured_fail", "not_verifiable")}
    return {
        "note": "A goals file that parses is not a goal that is met. Regions are annotations VIA does not verify.",
        "file_sha256": declared["file_sha256"],
        "provenance_as_declared": declared["provenance"],
        "counts": counts,
        "items": items,
    }
