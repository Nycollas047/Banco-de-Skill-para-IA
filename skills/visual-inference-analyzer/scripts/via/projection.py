"""Which kind of projection a picture was drawn with, from three families of parallel edges.

One, two or three families meeting at a finite point give 1-, 2- or 3-point perspective. When none does, the
picture is a parallel projection, and the angles of the three axes separate isometric, dimetric, trimetric and
oblique drawing. Lines that bend (fisheye, 4-, 5- and 6-point curvilinear drawing) are outside this model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from via.core import ValidationError

PARALLEL_FLOOR_DEG = 0.25  # snapping error of a single clear edge, seen on drawn test pictures
_EQUAL_SCALE = 0.02
_LEVEL_DEG = 2.0


def parallel_fit(segments: np.ndarray) -> tuple[np.ndarray, float]:
    """Common direction of the segments and how far, in degrees, they are from it."""
    d = segments[:, 2:] - segments[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    angle = 2.0 * np.arctan2(d[:, 1], d[:, 0])  # doubled, so that both senses of a line agree
    mean = 0.5 * math.atan2(float((length * np.sin(angle)).sum()), float((length * np.cos(angle)).sum()))
    away = (0.5 * angle - mean + math.pi / 2) % math.pi - math.pi / 2
    return np.array([math.cos(mean), math.sin(mean)]), math.degrees(math.sqrt(float(np.mean(away**2))))


def axis_scales(axes: dict[str, np.ndarray]) -> dict[str, float] | None:
    """How much each axis is shortened, if three square axes seen straight on can give these directions."""
    names = ("x", "z", "up")
    u = np.array([axes[n] / np.linalg.norm(axes[n]) for n in names])
    # Rows of a rotation are square to each other: sum s^2 ux^2 = sum s^2 uy^2 = 1 and sum s^2 ux uy = 0.
    system = np.array([u[:, 0] ** 2, u[:, 1] ** 2, u[:, 0] * u[:, 1]])
    if abs(np.linalg.det(system)) < 1e-6:
        return None
    squares = np.linalg.solve(system, np.array([1.0, 1.0, 0.0]))
    if (squares < 0.01).any() or (squares > 1.0 + 1e-6).any():
        return None
    return {n: float(math.sqrt(s)) for n, s in zip(names, squares)}


def _slope(axis: np.ndarray) -> float:
    angle = abs(math.degrees(math.atan2(axis[1], axis[0])))
    return min(angle, 180.0 - angle)


def classify(states: dict[str, str], axes: dict[str, np.ndarray]) -> dict[str, Any]:
    """``states`` holds ``finite`` or ``parallel`` for each readable direction."""
    if set(states) != {"x", "z", "up"}:
        missing = ", ".join(n for n in ("x", "z", "up") if n not in states)
        return {"type": "unknown", "reason": f"needs three readable directions; missing or too loose: {missing}"}
    finite = [n for n, s in states.items() if s == "finite"]
    if finite:
        kind = {1: "one_point", 2: "two_point", 3: "three_point"}[len(finite)]
        out: dict[str, Any] = {"type": kind, "vanishing_directions": finite}
        if kind == "two_point" and "up" in finite:
            out["note"] = "The vertical converges and a ground direction does not: camera tilted, facing one side of the scene."
        return out
    slopes = {n: round(_slope(axes[n]), 1) for n in ("x", "z", "up")}
    out = {"axis_slopes_deg": slopes}
    scales = axis_scales(axes)
    if scales is None:
        level = [n for n in ("x", "z") if slopes[n] <= _LEVEL_DEG]
        if level and slopes["up"] >= 90.0 - _LEVEL_DEG:
            return {"type": "oblique", **out, "note": "One face is seen straight on and the depth axis is slanted (cavalier or cabinet). "
                    "The length used for depth is a choice of the drawing: these lines do not reveal it."}
        return {"type": "parallel_inconsistent", **out, "note": "No single straight-on view of a square corner gives these three directions."}
    values = sorted(scales.values())
    even = [values[1] - values[0] <= _EQUAL_SCALE, values[2] - values[1] <= _EQUAL_SCALE]
    kind = "isometric" if all(even) else "dimetric" if any(even) else "trimetric"
    out.update(axis_scale={k: round(v, 3) for k, v in scales.items()}, looks_down_deg=round(math.degrees(math.acos(min(1.0, scales["up"]))), 1))
    if kind == "dimetric" and all(abs(slopes[n] - 26.57) <= 1.0 for n in ("x", "z")):
        out["note"] = "The 2:1 pixel grid of many isometric games (26.6 degrees, not 30)."
    return {"type": kind, **out}


GUIDE = {
    "one_point": "Grid: lines to the single point plus level lines. Even spacing in depth needs one floor square ('floor_square').",
    "two_point": "Grid: two points on one horizon, verticals upright. Figures shrink with distance; their verticals stay parallel.",
    "three_point": "Grid: two points on the horizon and one for the vertical. Figures shrink and also lean towards the third point.",
    "isometric": "Grid: three fixed directions. The same figure must keep the SAME size everywhere; shrinking it is the mistake here.",
    "dimetric": "Grid: three fixed directions. The same figure must keep the SAME size everywhere; shrinking it is the mistake here.",
    "trimetric": "Grid: three fixed directions with three scales. The same figure must keep the SAME size everywhere.",
    "oblique": "Grid: front face at true shape, depth along the slanted axis. The same figure keeps the same size everywhere.",
    "parallel_inconsistent": "Check the marks first. If they hold, pieces of the scene were drawn with different axes.",
    "unknown": "Mark three clear edges for each missing direction before judging figures.",
}


# -- camera tilt without straight edges: round things lying flat, a walking figure, and what the scrolling does --
# A disc, a ring or a barrel top lying level looks like an ellipse. How flat it looks gives the angle at which the camera looks
# down on THAT spot, almost whatever the lens. The same figure at two heights of the map gives the horizon, and both
# together give the lens. In games with a painted backdrop the picture slides and the camera does not turn: the optical
# centre moves with the picture, so the middle of the frame must not be taken for it. ``scroll`` tells that case apart.
#
# Nothing here knows whether a thing is round or level. An oval table or a tilted plate gives a wrong angle with a good fit:
# measure two or more things in the same map and see whether they agree.

LENSES = (1.0, 1.5, 2.5, 5.0, 20.0)  # focal length in picture widths: 53 degrees wide to almost parallel


def _sample(a: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = np.clip(x, 0, a.shape[1] - 1.001), np.clip(y, 0, a.shape[0] - 1.001)
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    return a[j, i] * (1 - u) * (1 - v) + a[j, i + 1] * u * (1 - v) + a[j + 1, i] * (1 - u) * v + a[j + 1, i + 1] * u * v


def _outline(e: np.ndarray, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points and outward normals of the ellipse (cx, cy, half width, half height, turn in radians)."""
    cx, cy, a, b, t = e
    c, s, u, v = math.cos(t), math.sin(t), np.cos(turn), np.sin(turn)
    nx, ny = u / a, v / b
    n = np.hypot(nx, ny)
    nx, ny = nx / n, ny / n
    return cx + a * u * c - b * v * s, cy + a * u * s + b * v * c, nx * c - ny * s, nx * s + ny * c


def fit_ellipse(luma: np.ndarray, mark: np.ndarray, reach: float) -> dict[str, Any] | None:
    """Slide the marked ellipse (px: cx, cy, half width, half height, turn) onto the strongest edge of one polarity."""
    turn = np.linspace(0, 2 * math.pi, 180, endpoint=False)

    def strength(e: np.ndarray, sign: float, keep: np.ndarray | None = None) -> np.ndarray:
        x, y, nx, ny = _outline(e, turn if keep is None else turn[keep])
        step = sum(_sample(luma, x + d * nx, y + d * ny) - _sample(luma, x - d * nx, y - d * ny) for d in (1.0, 2.0)) / 2
        return np.clip(step * sign, -0.05, 0.2)

    def climb(start: np.ndarray, sign: float, keep: np.ndarray | None = None, first: float = 1.0) -> tuple[float, np.ndarray]:
        best, e = float(strength(start, sign, keep).mean()), start.copy()
        for size in (reach * first / 2, reach * first / 4, 1.0, 0.5, 0.25, 0.1):
            for _ in range(8):
                before = best
                for i in range(5):
                    for s in (size, -size):
                        other = e.copy()
                        other[i] += s if i < 4 else s / max(e[2], 1)
                        if np.abs(other[:4] - mark[:4]).max() > reach or min(other[2:4]) < 3:
                            continue
                        value = float(strength(other, sign, keep).mean())
                        if value > best + 1e-6:
                            best, e = value, other
                if best - before < 1e-6:
                    break
        return best, e

    best, e, sign = max(((*climb(mark + np.array([0, 0, g, g * mark[3] / mark[2], 0]), s), s)
                         for s in (1.0, -1.0) for g in (0.0, -reach / 2, reach / 2)), key=lambda r: r[0])
    seen = float((strength(e, sign) > 0.02).mean())
    if best < 0.012 or seen < 0.5:
        return None
    # Leave one sixth of the outline out at a time: what stands in front of the disc, or its thickness, must not decide.
    others = [climb(e, sign, (turn < k * math.pi / 3) | (turn >= (k + 1) * math.pi / 3), 0.35)[1] for k in range(6)]
    return {"ellipse": e, "seen": seen, "others": others}


def _conic(e: np.ndarray) -> np.ndarray:
    cx, cy, a, b, t = e
    c, s = math.cos(t), math.sin(t)
    move = np.array([[c / a, s / a, -(c * cx + s * cy) / a], [-s / b, c / b, (s * cx - c * cy) / b], [0, 0, 1]])
    return move.T @ np.diag([1.0, 1.0, -1.0]) @ move


def level_plane(e: np.ndarray, focal: float, optical: np.ndarray) -> dict[str, float] | None:
    """Upward normal of the plane where this ellipse is a circle, for one lens. Of the two answers, the one that leans least."""
    k = np.array([[focal, 0, optical[0]], [0, focal, optical[1]], [0, 0, 1]])
    values, vectors = np.linalg.eigh(k.T @ _conic(e) @ k)
    if (values > 0).sum() == 1:
        values, vectors = -values[::-1], vectors[:, ::-1]
    low, mid, high = values
    if not low < 0 < mid <= high:
        return None
    p, q = math.sqrt(max(high - mid, 0) / (high - low)), math.sqrt((mid - low) / (high - low))
    ray = np.array([e[0] - optical[0], e[1] - optical[1], focal])
    ray /= np.linalg.norm(ray)
    answers = []
    for s in (1, -1):
        n = vectors[:, 2] * p + s * vectors[:, 0] * q
        n = -n if n[1] > 0 else n  # picture y grows downwards: up is negative
        answers.append({"here": math.degrees(math.asin(min(1.0, abs(float(n @ ray))))), "axis": math.degrees(math.asin(np.clip(-n[2], -1, 1))),
                        "roll": math.degrees(math.atan2(n[0], -n[1]))})
    # seen from above, a level floor shows its upper side: its normal points against the ray
    return min(answers, key=lambda r: (r["axis"] < -1, abs(r["roll"])))


def circles(luma: np.ndarray, marks: Any, reach: float) -> tuple[list[dict[str, Any]], list[np.ndarray | None]]:
    height, width = luma.shape
    if not isinstance(marks, list):
        raise ValidationError("bad_marks", "'circles' is a list of {\"name\", \"ellipse\": [cx, cy, width, height]} in percent.")
    rows, drawn = [], []
    for n, m in enumerate(marks):
        try:
            v = np.array(m["ellipse"], float)
            if v.shape not in ((4,), (5,)) or not np.isfinite(v).all() or min(v[2:4]) <= 0:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError("bad_marks", "Each circle needs 'ellipse': [centre x, centre y, width, height] in percent, and may add the turn in degrees.") from exc
        px = np.array([v[0] * width / 100, v[1] * height / 100, v[2] * width / 200, v[3] * height / 200, math.radians(v[4]) if len(v) == 5 else 0.0])
        row: dict[str, Any] = {"name": str(m.get("name", f"circle {n + 1}"))}
        found = fit_ellipse(luma, px, reach) if min(px[2:4]) >= 4 else None
        rows.append(row)
        drawn.append(found["ellipse"] if found else None)
        if not found:
            row.update(state="unknown", reason="no clear outline near the mark, or less than half of it visible")
            continue
        e = found["ellipse"]
        middle = np.array([width / 2, height / 2])
        # The lens and the optical centre are not known: try lenses, and a centre up to a third of a picture away.
        per_lens = {f: level_plane(e, f * width, middle) for f in LENSES}
        here = [r["here"] for f in LENSES for d in (-1 / 3, 0, 1 / 3) if (r := level_plane(e, f * width, middle + np.array([0, d * height])))]
        marks_say = [r["here"] for o in found["others"] if (r := level_plane(o, 2.5 * width, middle))]
        if not here or not marks_say or not per_lens[2.5]:
            row.update(state="unknown", reason="the outline is not the picture of a circle")
            continue
        typical, low, high = per_lens[2.5]["here"], min(here + marks_say), max(here + marks_say)
        row.update(
            state="measured" if high - low <= 8 and found["seen"] >= 0.75 else "weak", looks_down_here_deg=round(typical, 1), range_deg=[round(low, 1), round(high, 1)],
            range_from_the_outline_deg=[round(min(marks_say), 1), round(max(marks_say), 1)], outline_seen=round(found["seen"], 2),
            ellipse_pct=[round(float(x), 2) for x in (100 * e[0] / width, 100 * e[1] / height, 200 * e[2] / width, 200 * e[3] / height)],
            leans_deg=round(per_lens[2.5]["roll"], 1),
        )
        if found["seen"] < 0.75:
            row["reads_as"] = "a quarter or more of the outline was not found: the mark may sit on something else; look at the drawing"
        if abs(row["leans_deg"]) > 8:
            row["state"] = "weak"
            row["reads_as"] = "the circle leans sideways: it may not be level, or not round"
    return rows, drawn


def horizon_from_walk(marks: Any, size: tuple[int, int]) -> dict[str, Any]:
    """Same figure, same pose, at different places of the map: where its height would reach zero is the horizon,
    given as a distance from the middle of the walk.

    A run changes the height by 10% or more from step to step. A round head keeps its size: give ``at`` and ``size`` (px) of it.
    Each mark may carry ``map_shift`` [x, y], what ``scroll`` measured between the first picture and its own."""
    width, height = size
    try:
        rows = []
        for m in marks:
            at = np.array(m["at"] if "size" in m else m["feet"], float)
            if at.shape != (2,):
                raise ValueError
            at = at * (width / 100, height / 100)
            tall = float(m["size"]) if "size" in m else float(np.hypot(*(np.array(m["top"], float) * (width / 100, height / 100) - at)))
            shift = np.array(m.get("map_shift", (0, 0)), float)
            if shift.shape != (2,) or not np.isfinite([*at, *shift, tall]).all() or tall <= 0:
                raise ValueError
            rows.append((at[1] - float(shift[1]), tall))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError("bad_marks", "Each step of 'walk' needs 'feet' and 'top' as [x, y] in percent, or 'at' and a 'size' above zero in px; 'map_shift' is [x, y].") from exc
    if len(rows) < 4:
        return {"state": "unknown", "reason": "at least 4 steps are needed"}
    y, tall = np.array(rows).T
    if np.ptp(y) < 0.1 * height:
        return {"state": "unknown", "reason": "the figure hardly changes height on the map: nothing to compare"}
    # Medians first, so that one bad reading cannot pull the line; what stays far from it is left out and counted.
    i, j = np.triu_indices(len(y), 1)
    far = np.abs(y[i] - y[j]) > 0.15 * np.ptp(y)
    rough = float(np.median((tall[i] - tall[j])[far] / (y[i] - y[j])[far]))
    off = tall - rough * y
    off = np.abs(off - np.median(off))
    good = off <= max(4 * 1.4826 * float(np.median(off)), 0.03 * float(np.median(tall)))
    left_out = int((~good).sum())
    y, tall = y[good], tall[good]
    slope, base = np.polyfit(y, tall, 1)
    error = float(np.sqrt(((tall - slope * y - base) ** 2).sum() / max(len(y) - 2, 1)) / max(np.sqrt(((y - y.mean()) ** 2).sum()), 1e-9))
    grows = slope / tall.mean() * height
    out = {"steps": len(rows), "steps_left_out": left_out, "feet_range_pct": round(float(np.ptp(y) / height * 100), 1), "grows_over_one_picture_height": round(float(grows), 3),
           "grows_range": [round(float((slope + k * error) / tall.mean() * height), 3) for k in (-2, 2)]}
    if slope - 2 * error <= 0:
        # no growth seen: the nearest the horizon can be still says something about the lens
        least = float(tall.mean() / (slope + 2 * error)) if slope + 2 * error > 0 else math.inf
        out.update(state="no_growth_seen", horizon_at_least_picture_heights_above=round(least / height, 1) if least < 1000 * height else None)
        return out
    out.update(state="measured" if error < 0.35 * slope else "weak", horizon_above_picture_heights=round(float(tall.mean() / slope / height), 2),
               horizon_range=[round(float(tall.mean() / (slope + k * error) / height), 2) for k in (2, -2)])
    return out


def scroll(pictures: list[np.ndarray], ignore: float = 0.2) -> dict[str, Any]:
    """Shift of 5 x 4 blocks between each picture and the next. All equal = a flat picture sliding; otherwise a camera that moves."""
    height, width = pictures[0].shape
    side = min(height // 3, width // 4)
    window = np.outer(np.hanning(side), np.hanning(side))
    total, pairs = np.zeros(2), []
    for a, b in zip(pictures, pictures[1:]):
        shifts = []
        for y in np.linspace(0, height - side, 4).astype(int):
            for x in np.linspace(0, width - side, 5).astype(int):
                p, q = a[y:y + side, x:x + side], b[y:y + side, x:x + side]
                if min(p.std(), q.std()) < 0.01:
                    continue
                fa, fb = np.fft.rfft2((p - p.mean()) * window), np.fft.rfft2((q - q.mean()) * window)
                cross = fb * np.conj(fa)
                peak = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), (side, side))
                j, i = np.unravel_index(int(peak.argmax()), peak.shape)
                if peak[j, i] < 6 * peak.std():
                    continue
                def fine(line: np.ndarray, k: int) -> float:
                    l, c, r = line[k - 1], line[k], line[(k + 1) % side]
                    return 0.5 * (l - r) / min(l - 2 * c + r, -1e-9)
                dx, dy = i + fine(peak[j], i), j + fine(peak[:, i], j)
                shifts.append((x + side / 2, y + side / 2, dx - side * (dx > side / 2), dy - side * (dy > side / 2)))
        if len(shifts) < 6:
            return {"state": "unknown", "reason": "too few blocks could be followed; use pictures closer in time"}
        s = np.array(shifts)
        middle = np.median(s[:, 2:], axis=0)
        same = np.hypot(*(s[:, 2:] - middle).T) < 1.5            # characters and the HUD move on their own
        # Of the backdrop blocks, does the shift change across the picture (zoom, parallax)?
        near = s[np.hypot(*(s[:, 2:] - middle).T) < max(6.0, 0.25 * float(np.hypot(*middle)))]
        spread = [float(np.polyfit(near[:, c], near[:, 2 + c], 1)[0] * (width, height)[c]) if len(near) > 5 and np.ptp(near[:, c]) > side else 0.0 for c in (0, 1)]
        total = total + middle
        pairs.append({"shift_px": [round(float(v), 2) for v in middle], "blocks_that_agree": round(float(same.mean()), 2), "changes_across_picture_px": [round(v, 2) for v in spread],
                      "map_shift": [round(float(v), 2) for v in total]})
    moved = max(float(np.hypot(*p["shift_px"])) for p in pairs)
    agree = float(np.median([p["blocks_that_agree"] for p in pairs]))
    change = float(np.median([max(map(abs, p["changes_across_picture_px"])) for p in pairs]))
    state = "still" if moved < 1 and change < 1.5 else "slides_flat" if agree >= 1 - 2 * ignore and change < max(1.5, 0.1 * moved) else "camera_moves" if change >= max(1.5, 0.1 * moved) else "unclear"
    return {"state": state, "pairs": pairs, "reads_as": {
        "still": "The picture does not move here: this says nothing about how it scrolls.",
        "slides_flat": "Every part moves by the same amount: a flat backdrop sliding. The tilt does not change along the way, and the optical centre moves with the picture.",
        "camera_moves": "Near and far move by different amounts: the camera itself moves, or zooms.",
        "unclear": "The parts disagree without a pattern: characters or effects cover too much."}[state]}


def lens(here_deg: float, above: float, height_over_width: float) -> dict[str, Any]:
    """Focal length (picture widths) from the tilt at a spot and the horizon distance from that spot, in picture heights.

    The spot may lie up to 12 degrees away from the optical axis, which nobody measured: that is the range."""
    values = [above * height_over_width / (math.tan(math.radians(here_deg - a)) + math.tan(math.radians(a))) for a in (0, -12, 12)]
    wide = lambda f: 2 * math.degrees(math.atan(0.5 / f))
    return {"focal_in_picture_widths": round(values[0], 2), "range": [round(min(values), 2), round(max(values), 2)], "field_of_view_deg": round(wide(values[0]), 1)}
