"""Time relation between sharp visual changes and sharp audio level rises.

A consistent offset is a correspondence in time. It does not show that one thing caused the other, and
it includes whatever offset the content itself was authored with.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_MAX_LAG_S = 1.0
_MIN_MATCHES = 3
_MIN_FRACTION = 0.6
_MAX_CHANCE = 0.2
_LUMA_RISE = 8.0


def visual_events(transitions: list[dict[str, Any]], luma_means: list[float], times_s: list[float]) -> list[float]:
    """Times of sudden brightening, or of a large change that does not darken the frame."""
    changed = np.asarray([row["changed_pct"] for row in transitions])
    spike = max(25.0, 5.0 * float(np.median(changed))) if changed.size else 25.0
    events: list[float] = []
    for index, row in enumerate(transitions):
        rise = luma_means[index + 1] - luma_means[index]
        if rise > _LUMA_RISE or (row["changed_pct"] > spike and rise > -_LUMA_RISE):
            time = times_s[index + 1]
            if not events or time - events[-1] > 0.1:
                events.append(time)
    return events


def _match(visual: list[float], audio: np.ndarray, lag: float, tolerance: float) -> list[tuple[float, float]]:
    pairs, used = [], set()
    for v in visual:
        target = v + lag
        right = int(np.searchsorted(audio, target))
        left = right - 1
        while left >= 0 and left in used:
            left -= 1
        while right < audio.size and right in used:
            right += 1
        near = [j for j in (left, right) if 0 <= j < audio.size]
        if not near:
            continue
        j = min(near, key=lambda k: abs(audio[k] - target))
        if abs(audio[j] - target) <= tolerance:
            used.add(j)
            pairs.append((v, float(audio[j])))
    return pairs


def match_events(visual: list[float], audio: list[float], frame_s: float, span_s: float) -> dict[str, Any]:
    """The offset that pairs the most visual events with audio onsets (positive: audio is later)."""
    tolerance = max(0.040, 1.5 * frame_s)
    result: dict[str, Any] = {
        "status": "inconclusive",
        "reason": None,
        "visual_events": len(visual),
        "audio_onsets": len(audio),
        "tolerance_ms": round(tolerance * 1000.0, 1),
        "offset_ms": None,
        "matched": 0,
        "pairs": [],
    }
    if len(visual) < _MIN_MATCHES or len(audio) < _MIN_MATCHES:
        result["reason"] = f"needs at least {_MIN_MATCHES} visual events and {_MIN_MATCHES} audio onsets"
        return result
    onsets = np.asarray(sorted(audio))
    # Chance that an unrelated moment falls within tolerance of some onset.
    chance = len(audio) * 2.0 * tolerance / max(span_s, 2.0 * tolerance)
    if chance > _MAX_CHANCE:
        result["reason"] = "audio onsets are too dense: matches would happen by chance"
        return result

    scored: list[tuple[int, float, float, list]] = []
    for lag in sorted({round(float(a - v), 3) for v in visual for a in onsets if abs(a - v) <= _MAX_LAG_S}):
        pairs = _match(visual, onsets, lag, tolerance)
        if not pairs:
            continue
        refined = float(np.median([a - v for v, a in pairs]))
        pairs = _match(visual, onsets, refined, tolerance)
        spread = float(np.mean([abs(a - v - refined) for v, a in pairs])) if pairs else 9.0
        scored.append((len(pairs), -spread, refined, pairs))
    if not scored:
        result["reason"] = f"no onset within {_MAX_LAG_S:g} s of any visual event"
        return result
    count, negative_spread, lag, pairs = max(scored, key=lambda item: item[:2])
    result["matched"] = count
    if count < _MIN_MATCHES or count < _MIN_FRACTION * len(visual):
        result["reason"] = "no single offset pairs enough of the visual events"
        return result
    rivals = [other for n, _, other, _ in scored if n >= max(_MIN_MATCHES, count - 1) and abs(other - lag) > 2 * tolerance]
    if rivals:
        result["reason"] = "more than one offset fits about equally well (repetitive events)"
        result["candidate_offsets_ms"] = sorted({round(lag * 1000.0), round(rivals[0] * 1000.0)})
        return result
    result.update(
        status="ok",
        offset_ms=round(lag * 1000.0, 1),
        spread_ms=round(-negative_spread * 1000.0, 1),
        pairs=[{"visual_s": round(v, 3), "audio_s": round(a, 3)} for v, a in pairs[:20]],
    )
    return result
