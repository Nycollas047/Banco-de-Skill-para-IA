"""Which moments of a recording go into the replay. A fixed rule, so the choice can be explained.

Priority: the person's marks, then long frames of the log, then cuts and brightness steps of the picture.
Inside one source the larger event comes first, and ties are broken by time. Ghosting is left out because
it raises false alarms.
"""

from __future__ import annotations

from typing import Any

_SAME_S = 1.0  # events closer than this are one moment
_PRIORITY = {"mark": 0, "log": 1, "image": 2}
_IMAGE_EVENTS = {"seq:cuts.count": "cut", "seq:luminance.step_count": "brightness_step"}


def candidates(report: dict[str, Any], marks: list[tuple[float, str]]) -> list[dict[str, Any]]:
    """Every moment that could be shown, on the clock of the video."""
    found: list[dict[str, Any]] = [
        {"source": "mark", "kind": "mark", "from_s": t, "to_s": t, "size": 0.0, "evidence": [], "comment": text}
        for t, text in marks
    ]
    if (report.get("log_sync") or {}).get("status") == "synchronized":
        for event in (report.get("correlations") or {}).get("events", []):
            found.append(
                {"source": "log", "kind": event["verdict"], "from_s": event["video_from_s"],
                 "to_s": event["video_to_s"], "size": event["frametime_ms"], "evidence": [event["id"]]}
            )
    for row in report.get("measurements", []):
        kind = _IMAGE_EVENTS.get(row["id"])
        for t in ((row.get("time") or {}).get("at_s") or []) if kind else []:
            found.append({"source": "image", "kind": kind, "from_s": t, "to_s": t, "size": 0.0, "evidence": [row["id"]]})
    return found


def select(
    found: list[dict[str, Any]], *, duration_s: float, before_s: float, after_s: float, limit: int
) -> tuple[list[dict[str, Any]], int]:
    """(segments in time order, how many candidates were left out).

    A candidate within one second of a chosen one joins it. Where the windows of two chosen moments touch,
    the recording plays on without repeating anything and the explanation changes halfway between them.
    """
    chosen: list[dict[str, Any]] = []
    left_out = 0
    for event in sorted(found, key=lambda e: (_PRIORITY[e["source"]], -e["size"], e["from_s"])):
        near = next(
            (c for c in chosen if event["from_s"] <= c["to_s"] + _SAME_S and event["to_s"] >= c["from_s"] - _SAME_S),
            None,
        )
        if near is not None:
            near["events"].append(event)
            near["from_s"], near["to_s"] = min(near["from_s"], event["from_s"]), max(near["to_s"], event["to_s"])
        elif len(chosen) < limit and event["from_s"] < duration_s:
            chosen.append({"from_s": event["from_s"], "to_s": event["to_s"], "events": [event]})
        else:
            left_out += 1
    chosen.sort(key=lambda c: c["from_s"])
    segments = [
        {"start_s": max(0.0, c["from_s"] - before_s), "end_s": min(duration_s, c["to_s"] + after_s), "events": c["events"]}
        for c in chosen
    ]
    for (first, left), (second, right) in zip(zip(segments, chosen), zip(segments[1:], chosen[1:])):
        if second["start_s"] < first["end_s"]:
            middle = max(second["start_s"], min(first["end_s"], (left["to_s"] + right["from_s"]) / 2))
            first["end_s"] = second["start_s"] = middle
    return segments, left_out
