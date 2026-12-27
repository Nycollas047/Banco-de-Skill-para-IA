"""Put a video and a frametime log on one clock, and check each long frame of the log against the picture.

The alignment comes from marks the person gives (``video second : log second``); it is never guessed from
nothing. The verdicts say that two things happened together, or did not, within a declared margin. They
never say that one caused the other. See ``references/video_and_temporal.md``.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from via.core import ValidationError

_MAX_RATE_ERROR = 0.02  # two clocks that differ by more than this mean a wrong mark
_MAX_RATE_DOUBT = 0.01  # marks closer than this allows cannot measure the rate
_MAX_CHANCE = 0.2  # above this, finding a hold inside the window says little
_STILL_S = 1.0  # a picture held longer than this is a still scene or a pause, not a hitch
_LISTED = 20
_MIN_REPEATS = 5
_MIN_SCORE = 0.5
_MIN_LEAD = 0.15
STATEMENT = "Happening at the same time is not cause: change one thing and capture again to test a cause."


def parse_marks(values: list[str]) -> list[tuple[float, float]]:
    """``["12.5:0", "72.5:60"]`` as (video second, log second) pairs, in log order."""
    marks = []
    for text in values:
        parts = text.split(":")
        try:
            video, log = (float(p) for p in parts)
        except ValueError:
            video = log = math.nan
        if len(parts) != 2 or not (math.isfinite(video) and math.isfinite(log)) or video < 0 or log < 0:
            raise ValidationError(
                "bad_sync_mark", f"--sync-mark is VIDEO_SECOND:LOG_SECOND, such as 12.5:0; got {text!r}."
            )
        marks.append((video, log))
    if len(marks) > 2:
        raise ValidationError("bad_sync_mark", "Give at most two --sync-mark: one near the start, one near the end.")
    return sorted(marks, key=lambda mark: mark[1])


def _align(marks: list[tuple[float, float]], uncertainty_ms: float) -> dict[str, Any]:
    sync: dict[str, Any] = {
        "status": "synchronized",
        "method": "one_mark" if len(marks) == 1 else "two_marks",
        "marks": [{"video_s": v, "log_s": t} for v, t in marks],
        "rate": 1.0,
        "uncertainty_ms": round(uncertainty_ms, 1),
    }
    if len(marks) == 2:
        (v1, l1), (v2, l2) = marks
        apart = l2 - l1
        if apart <= 0 or 2 * uncertainty_ms / 1000.0 / apart > _MAX_RATE_DOUBT:
            need = 2 * uncertainty_ms / 1000.0 / _MAX_RATE_DOUBT
            return {
                **sync, "status": "not_synchronized",
                "reason": f"The two marks are too close to measure the clock rate (need about {need:.1f} s apart). "
                          "Give one mark, or two that are farther apart.",
            }
        rate = (v2 - v1) / apart
        if abs(rate - 1.0) > _MAX_RATE_ERROR:
            return {
                **sync, "status": "not_synchronized",
                "reason": f"The two marks give a clock rate of {rate:.3f}; clocks do not differ that much, so one "
                          "mark is wrong.",
            }
        sync["rate"] = round(rate, 6)
    video, log = marks[0]
    sync["offset_s"] = round(video - sync["rate"] * log, 4)
    return sync


def _runs(duplicate: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) transition of each stretch of repeated frames."""
    edges = np.diff(np.concatenate(([0], duplicate.astype(np.int8), [0])))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


def _repeats_needed(held_s: float, frame_s: float) -> int:
    """Fewest repeated frames a recording must hold when the game shows one picture for ``held_s``."""
    return int(math.floor(held_s / frame_s - 0.05)) - 1


def _refine(
    sync: dict[str, Any], times: np.ndarray, duplicate: np.ndarray, cut: np.ndarray,
    log: dict[str, np.ndarray], long_frame: np.ndarray, hold_like: int, frame_s: float,
) -> dict[str, Any]:
    """Search around the marked offset for the place where the ordinary uneven pacing fits best.

    Long frames of the log and hitch-like holds of the video do not vote: otherwise the alignment would be
    fitted to the very events it is later used to check.
    """
    voting = ~cut
    for first, last in _runs(duplicate):
        if last - first + 1 >= hold_like:
            voting[first : last + 1] = False

    def refused(reason: str) -> dict[str, Any]:
        return {**sync, "refine": {"status": "refused", "reason": reason}}

    observed = duplicate & voting
    if observed.sum() < _MIN_REPEATS or observed.sum() > 0.9 * voting.sum():
        return refused("Outside the hitches the recording has too few repeated or new frames to hold a position.")
    margin = sync["uncertainty_ms"] / 1000.0
    step = frame_s / 8
    offsets = sync["offset_s"] + np.arange(-margin, margin + step / 2, step)
    scores = np.full(offsets.size, -1.0)
    for i, offset in enumerate(offsets):
        at = (times - offset) / sync["rate"]
        index = np.searchsorted(log["end_s"], at, side="right")
        inside = (at[:-1] >= 0) & (at[1:] < log["end_s"][-1])
        use = voting & inside & ~long_frame[np.minimum(index[1:], long_frame.size - 1)]
        predicted, seen = (index[1:] == index[:-1])[use], duplicate[use]
        if seen.sum() >= _MIN_REPEATS and 0 < predicted.sum() < predicted.size and seen.sum() < seen.size:
            scores[i] = float(np.corrcoef(predicted, seen)[0, 1])
    best = float(scores.max())
    if best < _MIN_SCORE:
        return refused(f"No offset in the margin fits the recording well (best agreement {max(best, 0):.2f}).")
    plateau = offsets[scores >= best - 0.02]
    elsewhere = scores[(offsets < plateau.min() - 2 * frame_s) | (offsets > plateau.max() + 2 * frame_s)]
    second = float(elsewhere.max()) if elsewhere.size else -1.0
    if best - second < _MIN_LEAD or plateau.max() - plateau.min() > 3 * frame_s:
        return refused("Several offsets fit about equally well, as with a steady frame rate.")
    found = float((plateau.max() + plateau.min()) / 2)
    doubt = max(frame_s, (plateau.max() - plateau.min()) / 2 + frame_s / 2)
    return {
        **sync,
        "method": sync["method"] + "+repeated_frames",
        "offset_s": round(found, 4),
        "uncertainty_ms": round(1000.0 * doubt, 1),
        "refine": {
            "status": "used", "agreement": round(best, 3), "next_best": round(max(second, 0.0), 3),
            "marked_offset_s": sync["offset_s"],
        },
    }


def _chance(runs: list[tuple[int, int]], times: np.ndarray, width: float) -> float:
    """Share of window positions of this width that would touch one of these holds."""
    low, high = float(times[0]), float(times[-1]) - width
    if high <= low:
        return 1.0
    covered, reached = 0.0, low
    for first, last in runs:
        start, stop = max(float(times[first]) - width, reached), min(float(times[last + 1]), high)
        if stop > start:
            covered, reached = covered + stop - start, stop
    return covered / (high - low)


def correlate_log_video(
    *,
    marks: list[tuple[float, float]],
    uncertainty_ms: float | None,
    refine: bool,
    video: dict[str, np.ndarray],
    log: dict[str, np.ndarray],
    stutter_threshold_ms: float,
    generated: bool,
    frame_type_column: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """(alignment, verdicts). ``video`` holds the frame times and, per transition, repeats and cuts;
    ``log`` holds, per frame, when the previous picture started to be held and when the new one came."""
    times = np.asarray(video["times_s"], dtype=np.float64)
    duplicate = np.asarray(video["duplicate"], dtype=bool)
    cut = np.asarray(video["cut"], dtype=bool)
    if times.size < 3:
        return {"status": "not_synchronized", "reason": "Fewer than three video frames were analyzed."}, None
    frame_s = float(np.median(np.diff(times)))
    frametimes = np.asarray(log["frametimes_ms"], dtype=np.float64)
    median_s = float(np.median(frametimes)) / 1000.0
    if uncertainty_ms is None:
        uncertainty_ms = 1000.0 * (frame_s + median_s)  # a mark read to one recorded and one game frame
    sync = _align(marks, uncertainty_ms)
    if sync["status"] != "synchronized":
        return sync, None

    long_frame = frametimes > stutter_threshold_ms
    hold_like = max(1, _repeats_needed(stutter_threshold_ms / 1000.0, frame_s), math.ceil(median_s / frame_s - 0.05) + 1)
    if refine:
        sync = _refine(sync, times, duplicate, cut, log, long_frame, hold_like, frame_s)

    offset, rate, margin = sync["offset_s"], sync["rate"], sync["uncertainty_ms"] / 1000.0
    normal_max = max(0, math.ceil(median_s / frame_s - 0.05) - 1)
    runs = _runs(duplicate)
    events: list[dict[str, Any]] = []
    explained: list[tuple[float, float]] = []
    outside = 0
    for i in np.flatnonzero(long_frame):
        begin, end = offset + rate * float(log["begin_s"][i]), offset + rate * float(log["end_s"][i])
        doubt = margin
        if len(marks) == 2:  # past the marks the measured rate is extrapolated
            span = marks[1][1] - marks[0][1]
            beyond = max(0.0, marks[0][1] - float(log["begin_s"][i]), float(log["end_s"][i]) - marks[1][1])
            doubt = margin * (1 + 2 * beyond / span)
        window = (begin - doubt, end + doubt)
        explained.append(window)
        if begin < times[0] - frame_s or end > times[-1] + frame_s:
            outside += 1
            continue
        held = end - begin
        need = _repeats_needed(held, frame_s)
        touching = [b - a + 1 for a, b in runs if times[a] <= window[1] and times[b + 1] >= window[0]]
        limit = (2 * held + 3 * frame_s) / frame_s  # longer than this is not the picture of this frame
        fitting = [n for n in touching if max(need, 1) <= n <= limit]
        still = any(n > limit for n in touching)
        longest = int(max(fitting or touching, default=0))
        similar = [(a, b) for a, b in runs if max(need, 1) <= b - a + 1 <= limit]
        chance = _chance(similar, times, window[1] - window[0])
        inside = (times[1:] >= window[0]) & (times[1:] <= window[1])
        if need <= normal_max:
            verdict, reason = "missing", "The long frame is too short for this recording to show apart from normal frames."
        elif fitting and chance > _MAX_CHANCE:
            verdict, reason = "missing", (
                f"A hold this long falls in a window this wide by chance {100 * chance:.0f}% of the time, "
                "so finding one says little."
            )
        elif fitting:
            verdict, reason = "supports", "The recording held one picture at the same time, within the margin."
        elif still:
            verdict, reason = "missing", (
                "The picture stayed still far longer than the long frame: a still scene, a menu or a capture pause."
            )
        elif longest >= max(1, need // 2) and longest > normal_max:
            verdict, reason = "missing", (
                "A shorter hold than expected was found: one frame misread by compression or capture would do this."
            )
        elif generated:
            verdict, reason = "missing", (
                "Frames were generated: the screen may have shown generated frames while the program's frame was late."
            )
        else:
            verdict, reason = "contradicts", "The recording shows no picture held long enough at that time."
        said = {
            "supports": "the recording supports it", "contradicts": "the recording contradicts it",
            "missing": "the recording cannot confirm it either way",
        }[verdict]
        events.append(
            {
                "id": f"corr:hitch{len(events) + 1}",
                "level": "L3",
                "verdict": verdict,
                "reason": reason,
                "statement": f"A {float(frametimes[i]):.1f} ms frame in the log, at video {begin:.2f}-{end:.2f} s "
                             f"(+/-{1000 * doubt:.0f} ms): {said}.",
                "frametime_ms": round(float(frametimes[i]), 3),
                "log_at_s": round(float(log["end_s"][i]), 3),
                "video_from_s": round(begin, 3),
                "video_to_s": round(end, 3),
                "margin_ms": round(1000.0 * doubt, 1),
                "longest_repeat_run": longest,
                "needed_repeat_run": need,
                "chance_pct": round(100.0 * chance, 1),
                "also_in_window": ["cut"] if bool((cut & inside).any()) else [],
                "evidence": ["fps:stutter_count", "seq:duplicates.count"],
            }
        )

    log_from, log_to = offset, offset + rate * float(log["end_s"][-1])
    unexplained = []
    for first, last in runs:
        start, stop, count = float(times[first]), float(times[last + 1]), int(last - first + 1)
        if count < max(hold_like, normal_max + 2) or count * frame_s > _STILL_S or start < log_from or stop > log_to:
            continue
        if not any(start <= high and stop >= low for low, high in explained):
            unexplained.append({"from_s": round(start, 3), "to_s": round(stop, 3), "repeated_frames": count})

    counts = {kind: sum(e["verdict"] == kind for e in events) for kind in ("supports", "contradicts", "missing")}
    counts["outside_window"] = outside
    warnings = []
    if counts["contradicts"] >= 2 and counts["contradicts"] > counts["supports"]:
        warnings.append("Most long frames find no held picture: check the sync marks before concluding anything.")
    if outside:
        warnings.append(
            f"{outside} long frame(s) fall outside the analyzed frames: the recording does not cover them."
        )
    if unexplained:
        warnings.append(
            f"The recording held the picture {len(unexplained)} time(s) where the log has no long frame: the capture "
            "may have repeated frames, the scene may be still, or the alignment is off."
        )
    if not generated:
        which = "NVIDIA DLSS frame generation" if frame_type_column else "frame generation (DLSS, FSR, XeSS, AFMF, lsfg-vk)"
        warnings.append(
            f"The log does not show {which}: with it on, the screen can keep moving during a long frame."
        )
    shown = sorted(events, key=lambda e: -e["frametime_ms"])[:_LISTED]
    return sync, {
        "statement": STATEMENT,
        "counts": counts,
        "events": sorted(shown, key=lambda e: e["video_from_s"]),
        "holds_without_long_frame": unexplained[:_LISTED],
        "warnings": warnings,
    }
