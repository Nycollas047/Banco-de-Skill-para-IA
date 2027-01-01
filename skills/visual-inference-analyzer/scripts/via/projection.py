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


# -- parallax ---------------------------------------------------------------------------------------

LAYER_KEY = ((230, 60, 60), (240, 160, 40), (235, 225, 60), (80, 200, 90), (60, 190, 220), (70, 100, 235), (170, 90, 220), (240, 130, 190))


def _candidates(a: np.ndarray, b: np.ndarray, side: int) -> np.ndarray:
    """Shifts that blocks of the picture propose, whole pixels: several per block, since two layers may share it."""
    height, width = a.shape
    window, found = np.outer(np.hanning(side), np.hanning(side)), [(0, 0)]
    for y in np.linspace(0, height - side, max(2, 2 * height // side)).astype(int):
        for x in np.linspace(0, width - side, max(2, 2 * width // side)).astype(int):
            p, q = a[y:y + side, x:x + side], b[y:y + side, x:x + side]
            if min(p.std(), q.std()) < 0.01:
                continue
            cross = np.fft.rfft2((q - q.mean()) * window) * np.conj(np.fft.rfft2((p - p.mean()) * window))
            peak = np.fft.irfft2(cross / np.maximum(np.abs(cross), 1e-9), (side, side))
            floor = 6 * peak.std()
            for _ in range(3):
                j, i = np.unravel_index(int(peak.argmax()), peak.shape)
                if peak[j, i] < floor:
                    break
                found.append((i - side * (i > side / 2), j - side * (j > side / 2)))
                peak[np.ix_(np.arange(j - 2, j + 3) % side, np.arange(i - 2, i + 3) % side)] = 0
    unique, votes = np.unique(np.array(found), axis=0, return_counts=True)
    return unique[np.argsort(-votes, kind="stable")][:40]


def _follow(a: np.ndarray, b: np.ndarray, points: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    """Shift of every point, tried from each proposed shift. A point that two different shifts explain equally well (repeated pattern) is refused."""
    from via.analyzers import optical_flow
    from via.analyzers.registration import _sample

    pa, pb = optical_flow.pyramid(a)[:1], optical_flow.pyramid(b)[:1]
    offsets = np.arange(-5, 6, dtype=np.float32)
    ox, oy = (o.ravel() for o in np.meshgrid(offsets, offsets))
    here = _sample(a, points[:, :1] + ox, points[:, 1:] + oy)[0]
    here = here - here.mean(1, keepdims=True)
    tries = []
    for shift in _candidates(a, b, side):
        flow, ok = optical_flow.track(pa, pb, points, tuple(shift))
        there = _sample(b, points[:, :1] + flow[:, :1] + ox, points[:, 1:] + flow[:, 1:] + oy)[0]
        error = np.sqrt((((there - there.mean(1, keepdims=True)) - here) ** 2).mean(1)) / np.maximum(here.std(1), 1e-6)
        tries.append((flow, np.where(ok, error, np.inf)))
    flows, errors = np.stack([t[0] for t in tries]), np.stack([t[1] for t in tries])
    best, every = errors.argmin(0), np.arange(len(points))
    flow, error = flows[best, every], errors[best, every]
    other = np.where(np.linalg.norm(flows - flow, axis=2) > 1.5, errors, np.inf).min(0)
    return flow, (error < 0.35) & (other > np.maximum(1.5 * error, 0.1))


def layers(pictures: list[np.ndarray], step: int = 12) -> dict[str, Any]:
    """Speed of every part of the backdrop between frames, and what it says about depth.

    When a camera slides sideways, a thing twice as far moves half as much. 2D games fake this with flat pictures at a few speeds; a
    3D floor moves by an amount that grows in a straight line down to the camera, and reaches zero at the horizon."""
    from via.analyzers import optical_flow

    height, width = pictures[0].shape
    side = max(32, min(height // 3, width // 4))
    points = optical_flow.grid_points(width, height, step)[0]
    moved, trusted = zip(*(_follow(a, b, points, side) for a, b in zip(pictures, pictures[1:])))
    rows, seen = [], []
    for flow, ok in zip(moved, trusted):
        big = ok & (np.hypot(*flow.T) > 0.75)
        rows.append(flow[big])
        seen.append(ok.mean())
    if sum(len(r) for r in rows) < 30:
        if np.mean(seen) > 0.1:
            return {"state": "still", "reads_as": "Nothing moves between these pictures: choose frames in which the scene scrolls."}
        return {"state": "unknown", "reason": "too few points could be followed: pictures too far apart in time, too flat, or a pattern that repeats"}
    axes = []
    for r in rows:
        value, vector = np.linalg.eigh(r.T @ r)
        axes.append(vector[:, 1] * (1 if np.median(r @ vector[:, 1]) >= 0 else -1))
    # Every pair on its own scale: the camera may speed up. The unit is the shift of the fastest 10%.
    unit = [float(np.percentile(r @ u, 90)) if len(r) > 5 else 0.0 for r, u in zip(rows, axes)]
    use = [n for n in range(len(rows)) if unit[n] > 1.5]
    if not use:
        return {"state": "unknown", "reason": "the scroll between pictures is under 2 px: use pictures further apart"}
    at, speed, across, pair = [], [], [], []
    for n in use:
        ok, u = trusted[n], axes[n]
        at.append(points[ok]); speed.append(moved[n][ok] @ u / unit[n]); across.append(moved[n][ok] @ np.array([-u[1], u[0]]) / unit[n]); pair.append(np.full(int(ok.sum()), n))
    at, speed, across, pair = np.vstack(at), np.concatenate(speed), np.concatenate(across), np.concatenate(pair)
    pixel = 1 / float(np.median([unit[n] for n in use]))                     # one pixel, in the same unit
    place = (at - (width / 2, height / 2)) / height
    design = np.column_stack((place, np.ones(len(place))))

    out: dict[str, Any] = {"followed_pct": round(float(100 * np.mean([trusted[n].mean() for n in use])), 1), "pairs_used": len(use),
                           "scroll_direction": [round(float(v), 2) for v in np.mean([axes[n] for n in use], axis=0)], "fastest_px_per_pair": [round(unit[n], 2) for n in use],
                           "_points": at, "_pair": pair, "_height": height}
    # Zoom, or a camera going forward, opens the picture in both directions; sliding sideways does not.
    u = np.mean([axes[n] for n in use], axis=0)
    off_axis = place @ np.array([-u[1], u[0]])
    if len(speed) < 30:
        return {"state": "unknown", "reason": "too few points could be followed"}
    good = np.abs(across - np.median(across)) < 4 * max(1.4826 * float(np.median(np.abs(across - np.median(across)))), pixel)
    opens = float(np.polyfit(off_axis[good], across[good], 1)[0]) if good.sum() > 20 and np.ptp(off_axis[good]) > 0.2 else 0.0
    if abs(opens) > max(0.25, 3 * pixel):
        return {**{k: v for k, v in out.items() if not k.startswith("_")}, "state": "zoom_or_forward",
                "reads_as": "The picture opens from a point: a zoom, or a camera going forward or back. The speeds here are not layers; use a stretch in which the camera slides sideways."}
    belongs = np.abs(across) < max(0.12, 2 * pixel)                           # characters and effects go their own way
    stuck = float(np.mean((np.abs(speed) < max(0.03, 0.75 * pixel)) & belongs))
    if stuck > 0.6:
        return {**{k: v for k, v in out.items() if not k.startswith("_")}, "state": "mostly_still", "still_pct_of_followed": round(100 * stuck, 1),
                "reads_as": "Most of the picture does not move; what moves is probably characters, effects or a menu, not parallax. Choose a stretch in which the scene scrolls."}

    # Flat layers: peaks in the list of speeds.
    tight = max(0.03, 0.4 * pixel)
    left, groups = belongs.copy(), []
    while left.sum() > max(20, 0.015 * len(speed)) and len(groups) < len(LAYER_KEY):
        line = np.sort(speed[left])
        count = np.searchsorted(line, line + 2 * tight, "right") - np.arange(len(line))
        k = int(count.argmax())
        if count[k] < max(20, 0.02 * len(speed)):
            break
        value = float(np.median(line[k:k + count[k]]))
        mine = left & (np.abs(speed - value) <= 1.5 * tight)
        if not any(abs(value - g[0]) < 3 * tight for g in groups):
            groups.append((value, mine))
        left &= ~mine
    flat = float(sum(g[1].sum() for g in groups) / max(belongs.sum(), 1))

    # A floor: the speed is a plane over the picture.
    # A camera that slides along a floor moves it along its horizon, and no part of it may go backwards: anything else is a turn or a zoom.
    rng, best = np.random.default_rng(0), (0, None)
    where = np.flatnonzero(belongs)
    for _ in range(300 if len(where) >= 30 else 0):
        pick = rng.choice(where, 3, replace=False)
        try:
            plane = np.linalg.solve(design[pick], speed[pick])
        except np.linalg.LinAlgError:
            continue
        inside = belongs & (np.abs(design @ plane - speed) < 1.5 * tight)
        steep = float(np.hypot(*plane[:2]))
        if inside.sum() > best[0] and steep > 0.25 and abs(plane[:2] @ u) < 0.26 * steep and np.ptp(speed[inside]) > 0.25 and np.percentile(speed[inside], 2) > -tight:
            best = (int(inside.sum()), inside)
    floor = None
    if best[1] is not None:
        inside = best[1]
        plane = np.linalg.lstsq(design[inside], speed[inside], rcond=None)[0]
        # Few speeds stacked from top to bottom also rise down the picture: a real floor fills the values in between.
        levels = np.histogram(speed[inside], np.linspace(speed[inside].min(), speed[inside].max() + 1e-6, 9))[0]
        share = float(inside.sum() / belongs.sum())
        if share > 0.25 and out["followed_pct"] >= 10 and (levels > 0.25 * levels.mean()).sum() >= 7:
            slope = float(np.hypot(*plane[:2]))
            line = [float((-(plane[2] + plane[0] * x) / plane[1] + 0.5) * 100) for x in (-width / 2 / height, width / 2 / height)] if abs(plane[1]) > 1e-6 else None
            tilt = math.degrees(math.atan(-plane[0] / plane[1])) if abs(plane[1]) > 1e-6 else 90.0
            error = float(np.sqrt(np.mean((design[inside] @ plane - speed[inside]) ** 2))) / slope * 100
            floor = {"covers_pct_of_followed": round(100 * share, 1), "horizon_y_pct_left_right": [round(v, 1) for v in line] if line else None, "horizon_tilt_deg": round(tilt, 1),
                     "fit_error_pct_of_height": round(error, 1)}
            # How far the horizon is from the middle of the picture, across the horizon line; each lens turns it into a tilt.
            away = float(plane[2] / slope) * height
            floor["looks_down_deg_by_field_of_view"] = {str(v): round(math.degrees(math.atan(away / (width / 2 / math.tan(math.radians(v / 2))))), 1) for v in (30, 45, 60, 90)}
            out["_floor"] = inside
    order = sorted(groups, key=lambda g: -g[0])
    moving = [g for g in order if g[0] > max(0.02, 0.5 * pixel)]
    if floor and floor["covers_pct_of_followed"] / 100 > 0.6 * flat:
        state = "floor_in_depth"
        keep = [g for g in order if (g[1] & ~out["_floor"]).sum() > 0.6 * g[1].sum() and (g[1] & ~out["_floor"]).sum() > 0.04 * belongs.sum()]
    elif flat >= 0.75 and len(moving) >= 2:
        state, keep = "flat_layers", order
    elif flat >= 0.75 and len(moving) == 1:
        state, keep = "one_layer", order
    else:
        state, keep = "mixed_depth", order
    if state != "floor_in_depth":
        out.pop("_floor", None)
        floor = None
    table = []
    for n, (value, mine) in enumerate(keep):
        y = at[mine, 1] / height * 100
        shift = [np.median([moved[m][trusted[m]][mine[pair == m]], ], axis=1)[0] if mine[pair == m].any() else np.full(2, np.nan) for m in use]
        table.append({"layer": n + 1, "speed": round(value, 3), "distance_vs_nearest": round(keep[0][0] / value, 2) if value > max(0.02, 0.5 * pixel) else None,
                      "covers_pct_of_followed": round(float(100 * mine.sum() / len(speed)), 1), "from_y_pct_to_y_pct": [round(float(np.percentile(y, q)), 1) for q in (5, 95)],
                      "shift_px_per_pair": [[round(float(v), 2) for v in s] if np.isfinite(s).all() else None for s in shift],
                      **({"note": "does not move on the screen: far sky, a menu, or the character the camera follows. The speed cannot tell which."} if abs(value) <= max(0.02, 0.5 * pixel) else
                         {"note": "goes against the scroll: not backdrop"} if value < 0 else {})})
    out.update(state=state, layers=table, _groups=[g[1] for g in keep])
    if floor:
        out["floor"] = floor
    if out["followed_pct"] < 10:
        out["weak"] = "less than 10% of the picture could be followed: try frames closer in time, or a cleaner video"
    out["speed_error"] = round(0.5 * tight, 3)
    out["reads_as"] = {
        "flat_layers": "Flat pictures sliding at different speeds (2D parallax). To rebuild it: one picture per layer, and move each by its 'speed' divided by the speed of the layer the character walks on.",
        "one_layer": "All the backdrop that moves does so together: a flat picture sliding, without parallax between these pictures.",
        "floor_in_depth": "The speed grows evenly down the picture: a floor in real perspective, seen by a camera that slides. Where it would be zero is the horizon. 'layers' lists what moves apart from it.",
        "mixed_depth": "Many speeds without flat steps or a single floor: a 3D scene with things at many depths, or a camera that also turns. Trust the map, not the list."}[state]
    out["distance_read_as"] = "distance_vs_nearest holds if the camera only slides. In a 2D game it is the distance the artist imitated, not a real one. Nothing here is in metres."
    return out


def draw_layers(image: Any, result: dict[str, Any], path: str, step: int = 12) -> None:
    """The first picture with each followed point painted in the colour of its layer; white = floor, grey = follows nothing listed."""
    from PIL import Image, ImageDraw

    canvas = Image.blend(image.convert("RGB"), Image.new("RGB", image.size, (20, 20, 24)), 0.55)
    pen, r = ImageDraw.Draw(canvas), step * 0.36
    first = result["_pair"] == result["_pair"].min()
    colour = np.full((len(first), 3), 120)
    for n, mine in enumerate(result["_groups"]):
        colour[mine] = LAYER_KEY[n]
    if "_floor" in result:
        colour[result["_floor"]] = 255
    for (x, y), c in zip(result["_points"][first], colour[first]):
        pen.ellipse((x - r, y - r, x + r, y + r), fill=tuple(int(v) for v in c))
    for n, row in enumerate(result["layers"]):
        pen.rectangle((8, 8 + 20 * n, 22, 22 + 20 * n), fill=LAYER_KEY[n])
        pen.text((28, 9 + 20 * n), f"{row['layer']}: speed {row['speed']}", fill=(255, 255, 255))
    if "floor" in result and result["floor"]["horizon_y_pct_left_right"]:
        a, b = (v / 100 * image.height for v in result["floor"]["horizon_y_pct_left_right"])
        pen.line((0, a, image.width, b), fill=(255, 230, 0), width=2)
    canvas.save(path)
