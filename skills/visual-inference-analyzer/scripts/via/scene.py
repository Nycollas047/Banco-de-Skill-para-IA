"""What the scene is meant to be, as declared by the caller.

It only changes how alerts are read: severities that are expected for that kind of scene are lowered,
never removed. The thresholds are rules of thumb that nobody has calibrated.
"""

from __future__ import annotations

from typing import Any

SCENES = ("day", "sunset", "night", "cave", "underwater", "rain")

_EXPECTED_FLAT = {
    "night": "low contrast is expected at night",
    "cave": "low contrast is expected in a cave",
    "underwater": "low contrast is expected under water",
    "rain": "low contrast is expected in rain",
}
_SUNSET_MIN_WARMTH = 0.0
_SUNSET_MIN_SATURATION = 0.25
_SUNSET_WARM_SHARE = 15.0  # percent of the color weight in red to yellow


def warm_share(rgb: Any, exclude_mask: Any = None) -> float | None:
    """Percent of the color weight between red and yellow (OKLCH hue 345 to 100)."""
    import numpy as np

    from via.analyzers.harmony import measure_harmony

    measured = measure_harmony(rgb, exclude_mask=exclude_mask)
    if not measured["measurable"] or not measured["families"]:
        return None
    hist = np.asarray(measured["hue_histogram"])
    hue = (np.arange(hist.size) + 0.5) * 360.0 / hist.size
    return round(float(hist[(hue >= 345.0) | (hue <= 100.0)].sum()), 1)


_NEAR_REFERENCE = 0.03  # warmth and saturation this close to the reference count as matching it
_NEAR_REFERENCE_SHARE = 5.0


def sunset_look(metrics: dict[str, Any], warm: float | None) -> tuple[float, float, float | None] | None:
    light = metrics.get("tonal_and_light") or {}
    warmth, saturation = light.get("normalized_warmth_index"), light.get("mean_saturation")
    return None if warmth is None or saturation is None else (warmth, saturation, warm)


def apply_scene(
    metrics: dict[str, Any], scene: str, warm: float | None = None,
    reference: tuple[float, float, float | None] | None = None,
) -> None:
    """Adjust ``metrics['diagnostics']`` in place for the declared scene.

    ``warm`` is ``warm_share`` of the frame: a muted dusk that still holds warm light is not washed out.
    ``reference`` is ``sunset_look`` of the first image: a frame as warm and as saturated as it is not flagged.
    """
    metrics["scene"] = scene
    diagnostics = metrics.get("diagnostics") or {}
    found = diagnostics.get("probable_diagnoses", [])
    for entry in found:
        note = None
        if entry["id"] == "PHO-FLAT" and scene in _EXPECTED_FLAT:
            entry["severity"] = "P2"
            note = f"Declared scene '{scene}': {_EXPECTED_FLAT[scene]} (uncalibrated rule)."
        elif entry["id"] == "PHO-CRUSH" and scene in ("night", "cave"):
            note = (f"Declared scene '{scene}': darkness is expected, but pure black still holds no detail. "
                    "Judge it against another version of the same shot.")
        if note:
            entry.setdefault("alternative_explanations", []).insert(0, note)
            entry["scene_note"] = note

    light = metrics.get("tonal_and_light") or {}
    warmth, saturation = light.get("normalized_warmth_index"), light.get("mean_saturation")
    if scene == "sunset" and warmth is not None and saturation is not None:
        muted = saturation < _SUNSET_MIN_SATURATION and (warm is None or warm < _SUNSET_WARM_SHARE)
        matches = reference is not None and (
            warmth >= reference[0] - _NEAR_REFERENCE and saturation >= reference[1] - _NEAR_REFERENCE
            and (warm is None or reference[2] is None or warm >= reference[2] - _NEAR_REFERENCE_SHARE))
        if (warmth < _SUNSET_MIN_WARMTH or muted) and matches:
            metrics["scene_note"] = ("Reads cool or washed out for a sunset, but no more than the reference image: "
                                     "not flagged for this one.")
        elif warmth < _SUNSET_MIN_WARMTH or muted:
            text = (f"Declared as a sunset, but the frame reads cool or washed out (warmth {warmth:+.3f}, "
                    f"saturation {saturation:.3f}).")
            found.append({
                "id": "SCN-SUNSET-COOL", "severity": "P2", "category": "scene_intent", "hypothesis": text,
                "supporting_evidence": ["photometric.normalized_warmth_index", "photometric.mean_saturation"],
                "alternative_explanations": [
                    "Cloudy or late twilight sky, blue-dominated composition, or an intentional cool palette."
                ],
                "epistemic_status": "probable",
                "confidence": {"score": 0.4, "level": "low", "evidence": [], "limitations": [], "applied_caps": [
                    {"reason": "uncalibrated_scene_rule", "cap": 0.4}]},
            })
