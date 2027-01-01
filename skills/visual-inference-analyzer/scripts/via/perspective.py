"""Technical drawing over a picture: vanishing points, horizon, ground grid and boxes.

The caller marks straight edges that are parallel in the scene, grouped by direction (``x`` and ``z`` lie on
the ground, ``up`` is vertical). Each mark is snapped to the real edge nearby, so the figures come from
pixels and not from the hand that drew them. From them: where each family meets, how well its lines agree,
the horizon, the camera, and whether figures drawn at different places have the size that horizon demands.

Nothing here decides what an edge is. A wrong mark, a curved object or art that bends perspective on purpose
gives a wrong or loose result, which shows as a large spread.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import sys
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image, ImageDraw

from via import projection
from via.core import ImageLoadError, ValidationError, ensure_not_input, protected_inputs, to_luma

COLOURS = {"x": "#ff5a4f", "z": "#35b6ff", "up": "#5fdc6b"}
_FAR = 30.0  # in picture diagonals: beyond this the lines count as parallel on the picture


def _cross(a, b) -> np.ndarray:
    return np.cross(np.asarray(a, float), np.asarray(b, float))


def _h(p) -> np.ndarray:
    return np.array([p[0], p[1], 1.0])


def snap(luma: np.ndarray, seg: np.ndarray, reach: float) -> tuple[np.ndarray, float] | None:
    """Move a rough segment onto the strongest straight edge within ``reach`` px. Returns it and the fit error."""
    a, b = seg[:2], seg[2:]
    length = float(np.hypot(*(b - a)))
    if length < 12:
        return None
    d = (b - a) / length
    n = np.array([-d[1], d[0]])
    offsets = np.arange(-reach, reach + 0.01, 0.5)
    count = int(np.clip(length / 3, 10, 160))
    along = np.linspace(0.04, 0.96, count)
    centres = a + along[:, None] * (b - a)
    points = centres[:, None, :] + offsets[None, :, None] * n
    x, y = np.clip(points[..., 0], 0, luma.shape[1] - 1.001), np.clip(points[..., 1], 0, luma.shape[0] - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = x - x0, y - y0
    values = (luma[y0, x0] * (1 - fx) * (1 - fy) + luma[y0, x0 + 1] * fx * (1 - fy) + luma[y0 + 1, x0] * (1 - fx) * fy + luma[y0 + 1, x0 + 1] * fx * fy)
    signed = np.zeros_like(values)
    signed[:, 2:-2] = values[:, 4:] - values[:, :-4]
    # One line has one polarity: try dark-to-light and light-to-dark, over shifts and small turns.
    best = None
    turns = np.linspace(-reach, reach, 41)
    for sign in (1, -1):
        strength = np.clip(signed * sign, 0, 0.25)
        for left in turns:
            for right in turns:
                index = np.rint((left + (right - left) * along + reach) / 0.5).astype(int)
                score = float(strength[np.arange(count), index].mean()) * (1 - 0.15 * (abs(left) + abs(right)) / (2 * reach))
                if best is None or score > best[0]:
                    best = (score, left, right, sign)
    if best is None or best[0] < 0.012:
        return None
    _, left, right, sign = best
    line = left + (right - left) * along
    near = np.abs(offsets[None, :] - line[:, None]) <= 1.6
    weight = np.clip(signed * sign, 0, None) * near
    total = weight.sum(axis=1)
    good = total > 0.02
    if good.sum() < max(6, 0.35 * count):
        return None
    centre = (weight * offsets).sum(axis=1)[good] / total[good]
    slope, base = np.polyfit(along[good], centre, 1)
    error = float(np.sqrt(np.mean((centre - (slope * along[good] + base)) ** 2)))
    return np.concatenate([a + n * base, b + n * (base + slope)]), error


def vanishing_point(segments: np.ndarray, scale: float) -> dict[str, Any]:
    """Point that best lies on every segment's line, minimising angles at the midpoints."""
    middle = (segments[:, :2] + segments[:, 2:]) / 2
    direction = segments[:, 2:] - segments[:, :2]
    length = np.hypot(direction[:, 0], direction[:, 1])
    centre = middle.mean(axis=0)
    lines = np.array([_cross(_h((s[:2] - centre) / scale), _h((s[2:] - centre) / scale)) for s in segments])
    lines /= np.linalg.norm(lines[:, :2], axis=1)[:, None]
    weight = np.sqrt(length / length.max())
    point = None
    for _ in range(12):
        _, _, vt = np.linalg.svd(lines * weight[:, None])
        point = vt[-1]
        if abs(point[2]) < 1e-12:
            break
        position = point[:2] / point[2]
        weight = np.sqrt(length / length.max()) / np.maximum(np.hypot(*((middle - centre) / scale - position).T), 1e-3)
    homogeneous = np.array([[scale, 0, centre[0]], [0, scale, centre[1]], [0, 0, 1]]) @ point
    toward = homogeneous[:2] - middle * homogeneous[2]
    cosine = np.abs((toward * direction).sum(axis=1)) / np.maximum(np.hypot(*toward.T) * length, 1e-12)
    angles = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    return {"h": homogeneous / np.linalg.norm(homogeneous), "angles": angles}


def _xy(h: np.ndarray, centre: np.ndarray, diagonal: float) -> list[float] | None:
    if abs(h[2]) < 1e-12:
        return None
    p = h[:2] / h[2]
    return [float(p[0]), float(p[1])] if np.hypot(*(p - centre)) < _FAR * diagonal else None


def figure_size(base, top, horizon: np.ndarray, up: np.ndarray) -> float:
    """Height above the ground plane, up to one factor shared by the whole picture (single view metrology)."""
    b, t = _h(base), _h(top)
    return float(np.linalg.norm(_cross(b, t)) / max(abs(horizon @ b) * np.linalg.norm(_cross(up, t)), 1e-18))


def solve(luma: np.ndarray, spec: dict[str, Any], reach: float) -> dict[str, Any]:
    height, width = luma.shape
    centre, diagonal = np.array([width / 2, height / 2]), math.hypot(width, height)
    to_px = np.array([width / 100, height / 100])
    round_things = {k: spec[k] for k in ("circles", "walk") if spec.get(k)}
    lines = spec.get("lines", {} if round_things else None)
    if not isinstance(lines, dict) or not set(lines) <= set(COLOURS) or not (lines or round_things):
        raise ValidationError("bad_marks", "'lines' must be an object with the directions x, z and up. Without straight edges, give 'circles' or 'walk'.")
    out: dict[str, Any] = {"directions": {}, "_h": {}, "_segments": {}}
    if round_things:
        _without_edges(out, luma, round_things, reach)
    for name, marks in lines.items():
        kept, errors, refused = [], [], 0
        for mark in marks:
            seg = np.array(mark, dtype=float)
            if seg.shape != (4,) or not np.isfinite(seg).all():
                raise ValidationError("bad_marks", "Each line is [x1, y1, x2, y2] in percent of the picture.")
            result = snap(luma, seg * np.tile(to_px, 2), reach)
            if result is None:
                refused += 1
            else:
                kept.append(result[0])
                errors.append(result[1])
        entry: dict[str, Any] = {"lines_used": len(kept), "lines_without_a_clear_edge": refused}
        out["directions"][name] = entry
        out["_segments"][name] = kept
        if len(kept) < 3:
            entry["state"] = "unknown"
            entry["reason"] = "at least 3 clear edges are needed: 2 lines always meet somewhere, so they prove nothing"
            continue
        segments = np.array(kept)
        fit = vanishing_point(segments, diagonal)
        # Leave one line out: how far the answer depends on any single mark, as a direction seen from the centre.
        spread = []
        for skip in range(len(segments)):
            if len(segments) < 4:
                break
            other = vanishing_point(np.delete(segments, skip, axis=0), diagonal)["h"]
            a, b = fit["h"][:2] - centre * fit["h"][2], other[:2] - centre * other[2]
            spread.append(math.degrees(math.acos(min(1.0, abs(float(a @ b)) / max(np.hypot(*a) * np.hypot(*b), 1e-12)))))
        rms = float(np.sqrt(np.mean(fit["angles"] ** 2)))
        entry.update(
            state="converges" if rms <= 1.0 else "loose" if rms <= 3.0 else "does_not_converge",
            disagreement_deg=round(rms, 2), worst_line_deg=round(float(fit["angles"].max()), 2),
            edge_fit_px=round(float(np.median(errors)), 2),
        )
        if spread:
            entry["direction_changes_without_one_line_deg"] = round(max(spread), 2)
        place = _xy(fit["h"], centre, diagonal)
        entry["vanishing_point_pct"] = [round(place[0] / to_px[0], 1), round(place[1] / to_px[1], 1)] if place else "parallel_on_the_picture"
        out["_h"][name] = fit["h"]
        # Parallel explains the lines as well as any point does: say parallel. A far point fitted to noise is not a point.
        shared, off = projection.parallel_fit(segments)
        entry["disagreement_if_parallel_deg"] = round(off, 2)
        same = off <= max(projection.PARALLEL_FLOOR_DEG, 1.3 * rms)
        if same and rms > 1.0:
            entry["point_or_parallel"] = "cannot tell: these lines disagree too much among themselves"
        elif same:
            out["_h"][name] = np.array([shared[0], shared[1], 0.0])
            entry["vanishing_point_pct"] = "parallel_on_the_picture"
            entry["state"] = "parallel"

    points = out["_h"]
    kinds = {n: "parallel" if out["directions"][n]["state"] == "parallel" else "finite" for n in points
             if out["directions"][n]["state"] in ("parallel", "converges", "loose") and "point_or_parallel" not in out["directions"][n]}
    out["projection"] = projection.classify(kinds, {n: points[n][:2] for n in kinds})
    out["projection"]["use"] = projection.GUIDE[out["projection"]["type"]]
    loose = [n for n in kinds if out["directions"][n]["state"] == "loose"]
    if loose and out["projection"]["type"] != "unknown":
        out["projection"]["tentative"] = "loose lines in: " + ", ".join(loose)
    if "x" in points and "z" in points:
        horizon = _cross(points["x"], points["z"])
        horizon /= max(np.hypot(horizon[0], horizon[1]), 1e-18)
        out["_horizon"] = horizon
        if abs(horizon[1]) > 1e-9:
            at = [-(horizon[2] + horizon[0] * x) / horizon[1] / to_px[1] for x in (0, width)]
            out["horizon_y_pct_left_right"] = [round(at[0], 1), round(at[1], 1)]
            out["horizon_tilt_deg"] = round(math.degrees(math.atan2(-horizon[0], horizon[1])) if horizon[1] > 0 else math.degrees(math.atan2(horizon[0], -horizon[1])), 2)
    camera = _camera(points, centre, diagonal) or _level_camera(points, kinds, centre, spec.get("floor_square"), to_px)
    if camera and camera["state"] == "found" and "assumes" not in camera:
        _doubt(camera, out["_segments"], points, centre, diagonal)
    if camera and camera["state"] == "found":
        camera.update(_how_it_is_held(camera))
    if camera:
        out["camera"] = {k: v for k, v in camera.items() if not k.startswith("_")}
        out["_camera"] = camera

    figures = spec.get("figures") or []
    if figures and "_horizon" in out and "up" in points:
        rows = []
        for f in figures:
            try:
                base, top = np.array(f["feet"], float) * to_px, np.array(f["top"], float) * to_px
                who = str(f.get("who", "figure"))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValidationError("bad_marks", "Each figure needs 'feet' and 'top' as [x, y] in percent, and 'who'.") from exc
            up = points["up"][:2] - base * points["up"][2]
            lean = top - base
            angle = math.degrees(math.atan2(lean[0] * up[1] - lean[1] * up[0], lean @ up))
            angle = (angle + 90) % 180 - 90
            row = {"who": who, "at": str(f.get("at", "")), "size": figure_size(base, top, out["_horizon"], points["up"]),
                         "height_px": round(float(np.hypot(*lean)), 1), "leans_from_vertical_deg": round(angle, 1), "_base": base, "_top": top, "_as": str(f.get("draw", "box"))}
            if f.get("chin") is not None:
                chin = np.array(f["chin"], float) * to_px
                below = figure_size(base, chin, out["_horizon"], points["up"])
                if below < row["size"]:
                    row["heads_tall"] = round(row["size"] / (row["size"] - below), 2)
            rows.append(row)
        groups: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(r["who"], []).append(r)
        for same in groups.values():
            typical = float(np.median([r["size"] for r in same]))
            for r in same:
                r["size_vs_same_figure"] = round(r["size"] / typical, 3) if len(same) > 1 else None
        out["figures"] = [{k: v for k, v in r.items() if not k.startswith("_") and k != "size"} for r in rows]
        out["_figures"] = rows
    elif figures:
        out["figures"] = "unknown: needs converging x, z and up"
    return out


def _without_edges(out: dict[str, Any], luma: np.ndarray, marks: dict[str, Any], reach: float) -> None:
    """Tilt from round things on the floor, horizon from a walking figure, and the lens when both are there."""
    height, width = luma.shape
    if "circles" in marks:
        out["circles"], out["_ellipses"] = projection.circles(luma, marks["circles"], reach)
    if "walk" in marks:
        out["walk"] = projection.horizon_from_walk(marks["walk"], (width, height))
    _rolled(out)
    sure = [c for c in out.get("circles", []) if c["state"] == "measured"]
    if len(sure) > 1:
        tilts = [c["looks_down_here_deg"] for c in sure]
        out["circles_agree"] = {"spread_deg": round(max(tilts) - min(tilts), 1), "reads_as": (
            "same camera" if max(tilts) - min(tilts) <= 4 else "they disagree: one is not round or not level, or they are far apart in a wide view")}
    if sure and out.get("walk", {}).get("state") == "measured":
        out["lens_from_circle_and_walk"] = projection.lens(float(np.median([c["looks_down_here_deg"] for c in sure])), out["walk"]["horizon_above_picture_heights"], height / width)


def _rolled(out: dict[str, Any]) -> None:
    """One circle that leans may be a crooked object. Two or more that lean alike mean the camera is rolled, and then each is good again."""
    lean = [c for c in out.get("circles", []) if c["state"] == "weak" and abs(c["leans_deg"]) > 8 and c["outline_seen"] >= 0.75 and np.ptp(c["range_deg"]) <= 8]
    sides = [c["leans_deg"] for c in lean]                # the lens makes each lean a little differently, by where it stands
    if len(lean) < 2 or np.ptp(sides) > 12 or min(sides) < 0 < max(sides):
        return
    for c in lean:
        c.update(state="measured", reads_as="it leans like the other circles: the camera is rolled, the object is level")
    out["camera_roll_from_circles"] = {"roll_deg": round(-float(np.mean(sides)), 1), "range_deg": [round(-max(sides), 1), round(-min(sides), 1)], "circles": len(lean),
                                       "reads_as": "Objects that stand on one sloping ground would look the same: check with something upright (a pole, a wall)."}


def _doubt(camera: dict[str, Any], segments: dict[str, list], points: dict[str, np.ndarray], centre: np.ndarray, diagonal: float) -> None:
    """Say how much the camera depends on single marks: leave each line out in turn and see where the tilt goes."""
    tilts = [camera["looks_down_deg"]]
    for name in ("x", "z", "up"):
        marks = np.array(segments[name])
        for skip in range(len(marks)):
            other = _camera({**points, name: vanishing_point(np.delete(marks, skip, axis=0), diagonal)["h"]}, centre, diagonal)
            tilts.append(other["looks_down_deg"] if other and other["state"] == "found" else math.nan)
    seen = [t for t in tilts if not math.isnan(t)]
    camera["looks_down_range_deg"] = [min(seen), max(seen)]
    away = max(abs(v - 50.0) for v in camera["optical_centre_pct"])
    if len(seen) < len(tilts) or max(seen) - min(seen) > 6.0 or away > 100.0:
        camera["state"] = "weak"
        camera["reads_as"] = (
            "Do not quote this camera. It changes a lot when one mark is left out, or its optical centre falls far outside the picture. "
            "Usual cause: edges of one leaning or turned object taken for vertical, or lines too close together. Mark more, on other objects."
        )


def _level_camera(points: dict[str, np.ndarray], kinds: dict[str, str], centre: np.ndarray, square: Any, to_px: np.ndarray) -> dict[str, Any] | None:
    """Camera held level (upright verticals). The optical centre cannot be found then: the middle of the frame is assumed."""
    if kinds.get("up") != "parallel" or set(kinds) != {"x", "z", "up"} or "finite" not in kinds.values():
        return None
    up = points["up"][:2] / np.linalg.norm(points["up"][:2])
    up = up if up[1] > 0 else -up
    finite = [n for n in ("x", "z") if kinds[n] == "finite"]
    first = points[finite[0]][:2] / points[finite[0]][2]
    if len(finite) == 2:
        second = points[finite[1]][:2] / points[finite[1]][2]
        along = (second - first) / np.linalg.norm(second - first)
        optical = first + along * float((centre - first) @ along)
        f2 = -float((first - optical) @ (second - optical))
        assumed = "optical centre in the middle of the frame"
    elif square is None:
        return {"state": "incomplete", "reads_as": "One-point view: lines alone do not give the lens. Add 'floor_square', the four corners, in order, "
                "of a square on the floor with sides along x and z, to get it."}
    else:
        corners = np.array(square, float)
        if corners.shape != (4, 2):
            raise ValidationError("bad_marks", "'floor_square' is four [x, y] corners in order, in percent.")
        corners = corners * to_px
        optical, side = first, points["x" if finite[0] == "z" else "z"][:2]
        level = _cross(_h(first), np.array([side[0], side[1], 0.0]))
        reach = []
        for a, b in ((corners[0], corners[2]), (corners[1], corners[3])):
            hit = _cross(_cross(_h(a), _h(b)), level)
            if abs(hit[2]) > 1e-12:
                reach.append(float(np.hypot(*(hit[:2] / hit[2] - first))))  # diagonals of a square run at 45 degrees
        if len(reach) != 2:
            return None
        f2, assumed = float(np.prod(reach)), "the marked floor shape is square"
    if f2 <= 0:
        return {"state": "impossible", "reads_as": "No single level camera sees these directions at right angles."}
    focal = math.sqrt(f2)

    def ray(n: str) -> np.ndarray:
        v = np.array([*(points[n][:2] / points[n][2] - optical), focal]) if kinds[n] == "finite" else np.array([*points[n][:2], 0.0])
        return v / np.linalg.norm(v)

    return {"state": "found", "assumes": assumed, "focal_in_picture_widths": round(float(focal / (2 * centre[0])), 3), "looks_down_deg": 0.0,
            "optical_centre_pct": [round(float(50 * optical[0] / centre[0]), 1), round(float(50 * optical[1] / centre[1]), 1)],
            "_focal": focal, "_optical": optical, "_axes": [ray("x"), np.array([up[0], up[1], 0.0]), ray("z")]}


def _camera(points: dict[str, np.ndarray], centre: np.ndarray, diagonal: float) -> dict[str, Any] | None:
    """Camera from three square directions. The optical centre is found, not assumed: scrolling games move it."""
    place = {k: _xy(v, centre, diagonal) for k, v in points.items()}
    if len(place) < 3 or any(v is None for v in place.values()):
        return None
    a, b, c = (np.array(place[k]) for k in ("x", "z", "up"))
    # Orthocentre of the triangle of vanishing points.
    m = np.array([c - b, c - a])
    try:
        optical = np.linalg.solve(m, np.array([(c - b) @ a, (c - a) @ b]))
    except np.linalg.LinAlgError:
        return None
    f2 = -float((a - optical) @ (b - optical))
    if f2 <= 0:
        return {"state": "impossible", "reads_as": "No single camera sees these three directions at right angles: a wrong mark, or a drawing that mixes viewpoints."}
    focal = math.sqrt(f2)
    axes = []
    for p in (a, c, b):
        v = np.array([*(p - optical), focal])
        axes.append(v / np.linalg.norm(v))
    down = axes[1] if axes[1][1] > 0 else -axes[1]
    pitch = math.degrees(math.asin(np.clip(down[2], -1, 1)))
    return {"state": "found", "focal_in_picture_widths": round(float(focal / (2 * centre[0])), 3),
            "looks_down_deg": round(pitch, 1), "optical_centre_pct": [round(float(50 * optical[0] / centre[0]), 1), round(float(50 * optical[1] / centre[1]), 1)],
            "_focal": focal, "_optical": optical, "_axes": axes}


def _how_it_is_held(camera: dict[str, Any]) -> dict[str, Any]:
    """Roll, field of view and the name people use for the shot. The roll is where 'up' points at the optical axis."""
    down = camera["_axes"][1] if camera["_axes"][1][1] > 0 else -camera["_axes"][1]
    pitch = camera["looks_down_deg"]
    steep = abs(pitch) > 80
    roll = None if steep else round(math.degrees(math.atan2(down[0], down[1])), 1)
    name = ("straight down" if pitch > 0 else "straight up") if steep else "high angle" if pitch > 10 else "low angle, looking up" if pitch < -10 else "about level"
    if roll is not None and abs(roll) > 5:
        name += ", tilted sideways (Dutch angle)"
    return {"roll_deg": roll, "field_of_view_deg": round(2 * math.degrees(math.atan(0.5 / max(camera["focal_in_picture_widths"], 1e-3))), 1), "shot": name}


# -- drawing ----------------------------------------------------------------------------------------


def _meet(p, toward_a, q, toward_b) -> np.ndarray:
    """Crossing of the line p->A with the line q->B (A and B homogeneous)."""
    r = _cross(_cross(_h(p), toward_a), _cross(_h(q), toward_b))
    return r[:2] / r[2]


def box_corners(base: np.ndarray, top: np.ndarray, half: float, points: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    """Eight corners of an upright box standing on the ground around ``base``, following the vanishing points."""
    def step(p, h, amount):
        d = h[:2] - p * h[2]
        n = float(np.hypot(*d))
        return p + d / n * amount if n > 1e-12 else p
    try:
        x1, x0 = step(base, points["x"], half), step(base, points["x"], -half)
        z1, z0 = step(base, points["z"], half), step(base, points["z"], -half)
        floor = [_meet(x0, points["z"], z0, points["x"]), _meet(x1, points["z"], z0, points["x"]),
                 _meet(x1, points["z"], z1, points["x"]), _meet(x0, points["z"], z1, points["x"])]
        # A point above b is b + m * up, and m / (horizon . b) is the same for equal heights anywhere on the floor.
        horizon, up = _cross(points["x"], points["z"]), points["up"]
        lean = _cross(_h(top), up)
        m = -float(_cross(_h(top), _h(base)) @ lean) / float(lean @ lean)
        roof = []
        for corner in floor:
            high = _h(corner) + m * float(horizon @ _h(corner)) / float(horizon @ _h(base)) * up
            roof.append(high[:2] / high[2])
        corners = {"floor": np.array(floor), "roof": np.array(roof)}
    except (ZeroDivisionError, FloatingPointError):
        return None
    size = float(np.hypot(*(top - base)))
    everything = np.concatenate([corners["floor"], corners["roof"]])
    return corners if np.isfinite(everything).all() and np.abs(everything - base).max() < 12 * max(size, half) else None


def ground_grid(base: np.ndarray, spacing: float, count: int, points: dict[str, np.ndarray], camera: dict[str, Any] | None, limit: float) -> list[np.ndarray]:
    """Square floor tiles as polylines. Even spacing in the scene needs the camera; without it no grid is drawn."""
    if not camera or camera.get("state") not in ("found", "weak"):
        return []
    focal, optical = camera["_focal"], camera["_optical"]
    ax, up, az = camera["_axes"]
    ray = np.array([*(base - optical), focal])
    normal = up
    origin = ray / (ray @ normal)  # ground at unit distance from the camera
    unit = spacing * float(np.linalg.norm(origin)) / focal
    lines = []
    for one, other in ((ax, az), (az, ax)):
        for i in range(-count, count + 1):
            pts = []
            for j in np.linspace(-count, count, 40):
                p = origin + one * i * unit + other * j * unit
                if p[2] * np.sign(origin[2]) > 0.05 * abs(origin[2]):
                    q = p[:2] / p[2] * focal + optical
                    if np.abs(q - base).max() < limit:
                        pts.append(q)
            if len(pts) > 1:
                lines.append(np.array(pts))
    return lines


def parallel_grid(base: np.ndarray, spacing: float, count: int, points: dict[str, np.ndarray], scale: dict[str, float]) -> list[np.ndarray]:
    """Floor squares of an axonometric drawing: the same everywhere, with each axis at its own scale."""
    x, z = (points[n][:2] / np.linalg.norm(points[n][:2]) * scale[n] * spacing for n in ("x", "z"))
    lines = []
    for one, other in ((x, z), (z, x)):
        lines += [np.array([base + one * i - other * count, base + one * i + other * count]) for i in range(-count, count + 1)]
    return lines


def rings(box: dict[str, np.ndarray]) -> list[np.ndarray]:
    """Circles at the feet, the middle and the top of a box: the cross-contours of a cylinder."""
    turn = np.linspace(0, 2 * math.pi, 49)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    circle = np.stack([0.5 + 0.5 * np.cos(turn), 0.5 + 0.5 * np.sin(turn), np.ones_like(turn)])
    out = []
    for share in (0.0, 0.5, 1.0):
        face = box["floor"] * (1 - share) + box["roof"] * share
        rows = []
        for (u, v), (px, py) in zip(unit, face):
            rows += [[u, v, 1, 0, 0, 0, -px * u, -px * v, -px], [0, 0, 0, u, v, 1, -py * u, -py * v, -py]]
        h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3) @ circle
        out.append((h[:2] / h[2]).T)
    return out


def draw(image: Image.Image, result: dict[str, Any], svg: str | None, png: str | None, margin: float) -> None:
    width, height = image.size
    points = result["_h"]
    thick, thin = max(3.0, width / 320), max(1.0, width / 1100)
    shapes: list[tuple[str, str, float, list, str | None]] = []  # kind, colour, width, points, dash
    pad_x, pad_y = margin * width, margin * height
    reach = 3 * math.hypot(width, height) * (1 + margin)
    seed = result.get("_figures") or []
    anchor = seed[0]["_base"] if seed else np.array([width / 2, height * 0.65])
    scale = result.get("projection", {}).get("axis_scale")
    floor = parallel_grid(anchor, width / 14, 12, points, scale) if scale else ground_grid(anchor, width / 16, 9, points, result.get("_camera"), reach)
    for line in floor:
        shapes.append(("line", "#ffffff", thin * 0.9, [tuple(p) for p in line], None))
    for name, segments in result["_segments"].items():
        for s in segments:
            if name in points:
                h = points[name]
                middle = (s[:2] + s[2:]) / 2
                d = h[:2] - middle * h[2]
                n = float(np.hypot(*d))
                if n > 1e-12:
                    d = d * np.sign(h[2] or 1) / n
                    place = _xy(h, np.array([width / 2, height / 2]), math.hypot(width, height))
                    far = float(np.hypot(*(np.array(place) - middle))) if place else reach
                    shapes.append(("line", COLOURS[name], thin, [tuple(middle), tuple(middle + d * min(far, reach))], None))
            shapes.append(("line", COLOURS[name], thick, [tuple(s[:2]), tuple(s[2:])], None))
    if "_horizon" in result and abs(result["_horizon"][1]) > 1e-9:
        a, b, c = result["_horizon"]
        shapes.append(("line", "#ffe14d", thick * 0.8, [(x, -(c + a * x) / b) for x in (-pad_x, width + pad_x)], f"{thick * 4} {thick * 3}"))
    for e in result.get("_ellipses", []):
        if e is not None:
            x, y, *_ = projection._outline(e, np.linspace(0, 2 * math.pi, 121))
            shapes.append(("line", "#ff4fd8", max(1.5, thin * 1.6), list(zip(x.tolist(), y.tolist())), None))
    for f in seed:
        box = box_corners(f["_base"], f["_top"], 0.28 * float(np.hypot(*(f["_top"] - f["_base"]))), points)
        if box and f["_as"] == "cylinder":
            for ring in rings(box):
                shapes.append(("line", "#ff4fd8", thin * 1.6, [tuple(p) for p in ring], None))
            shapes.append(("line", "#ff4fd8", thin * 1.6, [tuple(f["_base"]), tuple(f["_top"])], None))
        elif box:
            for face in (box["floor"], box["roof"]):
                shapes.append(("line", "#ff4fd8", thin * 1.6, [tuple(p) for p in face] + [tuple(face[0])], None))
            for p, q in zip(box["floor"], box["roof"]):
                shapes.append(("line", "#ff4fd8", thin * 1.6, [tuple(p), tuple(q)], None))
    if svg:
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=88)
        data = base64.b64encode(buffer.getvalue()).decode()
        body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad_x:.0f} {-pad_y:.0f} {width + 2 * pad_x:.0f} {height + 2 * pad_y:.0f}">',
                f'<rect x="{-pad_x:.0f}" y="{-pad_y:.0f}" width="100%" height="100%" fill="#10141c"/>',
                f'<image width="{width}" height="{height}" href="data:image/jpeg;base64,{data}"/>']
        for _, colour, w, pts, dash in shapes:
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            body.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{w:.1f}" stroke-linecap="round"{extra}/>')
        for f in seed:
            if f.get("size_vs_same_figure"):
                body.append(f'<text x="{f["_top"][0]:.0f}" y="{f["_top"][1] - 10:.0f}" fill="#fff" stroke="#000" stroke-width="3" paint-order="stroke" '
                            f'font-family="sans-serif" font-size="{width / 50:.0f}" text-anchor="middle">{escape(str(f["size_vs_same_figure"]))}x</text>')
        body.append("</svg>")
        ensure_not_input(Path(svg)).write_text("\n".join(body), encoding="utf-8")
    if png:
        canvas = Image.new("RGB", (int(width + 2 * pad_x), int(height + 2 * pad_y)), (16, 20, 28))
        canvas.paste(image, (int(pad_x), int(pad_y)))
        pen = ImageDraw.Draw(canvas)
        for _, colour, w, pts, dash in shapes:
            pts = [(x + pad_x, y + pad_y) for x, y in pts]
            if dash:
                (x0, y0), (x1, y1) = pts
                n = max(1, int(math.hypot(x1 - x0, y1 - y0) / (thick * 7)))
                for i in range(n):
                    t0, t1 = i / n, (i + 0.57) / n
                    pen.line((x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0, x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1), fill=colour, width=round(w))
            else:
                pen.line(pts, fill=colour, width=max(1, round(w)), joint="curve")
        for f in seed:
            if f.get("size_vs_same_figure"):
                pen.text((f["_top"][0] + pad_x, f["_top"][1] + pad_y - 8), f"{f['size_vs_same_figure']}x", fill="white", stroke_width=2,
                         stroke_fill="black", font_size=max(14, int(width / 50)), anchor="ms")
        canvas.save(ensure_not_input(Path(png)))


def plan(image: Image.Image, camera: dict[str, Any] | None, base: np.ndarray, target: str, span: float) -> str | None:
    """The ground seen from straight above. Upright things smear away from the camera; only the floor is true."""
    if not camera or camera.get("state") not in ("found", "weak"):
        return None
    focal, optical = camera["_focal"], camera["_optical"]
    ax, up, az = camera["_axes"]
    ray = np.array([*(base - optical), focal])
    origin = ray / (ray @ up)
    unit = float(np.linalg.norm(origin)) / focal * image.width * span

    def moves(axis: np.ndarray) -> np.ndarray:
        q = origin + axis * 1e-4 * np.linalg.norm(origin)
        return q[:2] / q[2] - origin[:2] / origin[2]

    # Right stays right and near stays at the bottom, so the plan is neither mirrored nor upside down.
    ax = ax if moves(ax)[0] >= 0 else -ax
    az = az if moves(az)[1] >= 0 else -az
    side = 900
    j, i = np.meshgrid(np.linspace(-0.5, 0.5, side), np.linspace(-0.5, 0.5, side))
    p = origin + ax * (j[..., None] * unit) + az * (i[..., None] * unit)
    ok = p[..., 2] * np.sign(origin[2]) > 1e-6
    u = np.where(ok, p[..., 0] / np.where(ok, p[..., 2], 1) * focal + optical[0], -1)
    v = np.where(ok, p[..., 1] / np.where(ok, p[..., 2], 1) * focal + optical[1], -1)
    source = np.asarray(image)
    inside = (u >= 0) & (v >= 0) & (u < image.width - 1) & (v < image.height - 1)
    out = np.full((side, side, 3), 24, np.uint8)
    out[inside] = source[np.rint(v[inside]).astype(int), np.rint(u[inside]).astype(int)]
    Image.fromarray(out).save(ensure_not_input(Path(target)))
    return target


def _numbers_to_lines(luma: np.ndarray, spec: dict[str, Any], shortest: float) -> dict[str, Any]:
    """Marks may be the numbers printed by --find instead of coordinates."""
    lines = spec.get("lines")
    if not isinstance(lines, dict) or not any(isinstance(m, int) for marks in lines.values() if isinstance(marks, list) for m in marks):
        return spec
    from via.line_finder import find_lines

    known = {f["number"]: f["line"] for f in find_lines(luma, min_length_pct=shortest)}
    chosen: dict[str, list] = {}
    for name, marks in lines.items():
        missing = [m for m in marks if isinstance(m, int) and m not in known]
        if missing:
            raise ValidationError("bad_marks", f"--find printed no line number {missing[0]} for this picture.")
        chosen[name] = [known[m] if isinstance(m, int) else m for m in marks]
    return {**spec, "lines": chosen}


def _numbers_svg(image: Image.Image, lines: list[dict[str, Any]], target: str) -> None:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    width, height = image.size
    colours = ("#ff5a4f", "#35b6ff", "#5fdc6b", "#ffe14d", "#ff4fd8", "#ffa040")
    body = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="{max(12, width // 70)}" text-anchor="middle">',
            f'<image width="{width}" height="{height}" href="data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"/>',
            f'<rect width="{width}" height="{height}" fill="#0c0e14" opacity="0.35"/>']
    for f in lines:
        x0, y0, x1, y1 = (v / 100 * s for v, s in zip(f["line"], (width, height) * 2))
        colour = colours[f["number"] % len(colours)]
        body.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{colour}" stroke-width="{max(2, width // 500)}"/>')
        body.append(f'<text x="{(x0 + x1) / 2:.0f}" y="{(y0 + y1) / 2:.0f}" fill="{colour}" stroke="#000" stroke-width="3" paint-order="stroke">{f["number"]}</text>')
    ensure_not_input(Path(target)).write_text("\n".join([*body, "</svg>"]), encoding="utf-8")


def find(image_path: str, png: str | None, shortest: float = 4.5, svg: str | None = None) -> dict[str, Any]:
    from via.core import load_and_prepare_image
    from via.line_finder import draw_numbers, find_lines

    image = load_and_prepare_image(Path(image_path))[0].convert("RGB")
    lines = find_lines(to_luma(np.asarray(image)), min_length_pct=shortest)
    if png:
        draw_numbers(image, lines).save(ensure_not_input(Path(png)))
    if svg:
        _numbers_svg(image, lines, svg)
    return {"kind": "straight_edges_found", "lines": lines, "next": (
        "Look at the numbered picture. For each direction pick 3 or more numbers whose edges are parallel IN THE SCENE, long and far apart: "
        '{"lines": {"x": [3, 8, 11], "z": [...], "up": [...]}}. Leave out shadows, slopes, stairs seen at an angle, leaves and anything round.')}


def analyze(image_path: str, spec: dict[str, Any], *, reach: float = 6.0, svg: str | None = None, png: str | None = None,
            plan_to: str | None = None, margin: float = 0.0, span: float = 1.0, min_length: float = 4.5) -> dict[str, Any]:
    from via.core import load_and_prepare_image

    if not (1 <= reach <= 30 and 0 <= margin <= 3 and 0.1 <= span <= 5):
        raise ValidationError("bad_value", "--snap goes from 1 to 30 px, --margin from 0 to 3, --plan-span from 0.1 to 5.")
    image = load_and_prepare_image(Path(image_path))[0].convert("RGB")
    luma = to_luma(np.asarray(image))
    spec = _numbers_to_lines(luma, spec, min_length)
    result = solve(luma, spec, reach)
    draw(image, result, svg, png, margin)
    answer = {"kind": "measured_from_marked_edges", **{k: v for k, v in result.items() if not k.startswith("_")}}
    if plan_to:
        seed = result.get("_figures")
        base = seed[0]["_base"] if seed else np.array([image.width / 2, image.height * 0.6])
        answer["plan"] = plan(image, result.get("_camera"), base, plan_to, span) or "not drawn: the camera was not found"
    answer["reads_as"] = (
        "disagreement_deg: how far the drawn lines are from meeting at one point. size_vs_same_figure: 1.0 means the figure "
        "shrinks with distance as this horizon demands; a trend from 1.0 means figure and scenery follow different cameras. "
        "Poses and marks alone move it by several percent."
    )
    if "circles" in result:
        answer["circles_read_as"] = ("looks_down_here_deg: angle between the line of sight and the floor at that object. range_deg covers lenses from 53 degrees wide to "
                                     "parallel, an unknown optical centre, and parts of the outline left out. It holds only if the object is round and level.")
    answer["drawing_key"] = "thick red, blue, green = edges used (x, z, up); thin = towards the vanishing point; pink ellipse = outline used; yellow = horizon; white = floor squares; pink = box a figure should fill"
    return answer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="perspective", description=__doc__.split("\n\n")[0])
    parser.add_argument("image")
    parser.add_argument("marks", nargs="?", help='JSON: {"lines": {"x": [[x1,y1,x2,y2],...], "z": [...], "up": [...]}, "figures": [{"who","at","feet":[x,y],"top":[x,y]}], "circles": [{"name","ellipse":[cx,cy,width,height]}], "walk": [{"at":[x,y],"size":px,"map_shift":[x,y]}]}, in percent; a line may also be a number printed by --find')
    parser.add_argument("--scroll", nargs="+", metavar="PICTURE", help="next frames of the same shot: says if the backdrop is a flat picture sliding or a camera moving, and gives map_shift for 'walk'")
    parser.add_argument("--layers", nargs="+", metavar="PICTURE", help="next frames of the same shot: speed of each part of the backdrop (parallax), relative distance, and the horizon of a floor; --png paints the layers")
    parser.add_argument("--find", action="store_true", help="list the straight edges of the picture with numbers; --svg or --png draws them")
    parser.add_argument("--snap", type=float, default=6.0, help="how far a mark may move to find the edge, px")
    parser.add_argument("--min-length", type=float, default=4.5, help="shortest edge --find lists, in percent of the diagonal; use the same value with numbered marks")
    parser.add_argument("--svg"); parser.add_argument("--png"); parser.add_argument("--plan", help="floor seen from above, PNG")
    parser.add_argument("--plan-span", type=float, default=1.0); parser.add_argument("--margin", type=float, default=0.0, help="room around the picture, in pictures")
    args = parser.parse_args(argv)
    try:
        if not 1.0 <= args.min_length <= 50.0:
            raise ValidationError("bad_value", "--min-length goes from 1 to 50.")
        if args.scroll or args.layers:
            option = "--layers" if args.layers else "--scroll"
            if args.find or args.marks or (args.scroll and args.layers):
                raise ValidationError("bad_value", f"{option} goes alone: IMAGE {option} NEXT.png [NEXT2.png ...].")
            from via.core import load_and_prepare_image

            names = [args.image, *(args.layers or args.scroll)]
            with protected_inputs([Path(p) for p in names]):
                pictures = [to_luma(np.asarray(load_and_prepare_image(Path(p))[0].convert("RGB"))) for p in names]
                if len({p.shape for p in pictures}) > 1:
                    raise ValidationError("bad_value", f"{option} needs pictures of the same size.")
                if args.layers:
                    found = projection.layers(pictures)
                    if args.png and "_groups" in found:
                        projection.draw_layers(load_and_prepare_image(Path(args.image))[0], found, args.png)
                    print(json.dumps({"kind": "backdrop_layers", **{k: v for k, v in found.items() if not k.startswith("_")}}, ensure_ascii=False, indent=2, allow_nan=False))
                    return 0
                print(json.dumps({"kind": "backdrop_scroll", **projection.scroll(pictures)}, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if args.find == (args.marks is not None):
            raise ValidationError("bad_value", "Give a marks file, or --find without one.")
        with protected_inputs([Path(p) for p in (args.image, args.marks) if p]):
            if args.find:
                if args.plan:
                    raise ValidationError("bad_value", "--find draws with --svg or --png, not --plan.")
                print(json.dumps(find(args.image, args.png, args.min_length, args.svg), ensure_ascii=False, indent=2, allow_nan=False))
                return 0
            try:
                spec = json.loads(Path(args.marks).read_text(encoding="utf-8"))
            except ValueError as exc:
                raise ValidationError("bad_marks", f"The marks file is not valid JSON: {exc}") from exc
            if not isinstance(spec, dict):
                raise ValidationError("bad_marks", "The marks file must hold an object.")
            result = analyze(args.image, spec, reach=args.snap, svg=args.svg, png=args.png, plan_to=args.plan, margin=args.margin, span=args.plan_span, min_length=args.min_length)
    except (ValidationError, ImageLoadError, OSError) as exc:
        print(json.dumps({"error": {"code": getattr(exc, "code", "cannot_read"), "message": str(exc)}}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
