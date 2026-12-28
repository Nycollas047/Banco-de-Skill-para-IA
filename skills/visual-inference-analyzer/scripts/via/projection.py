"""Which kind of projection a picture was drawn with, from three families of parallel edges.

One, two or three families meeting at a finite point give 1-, 2- or 3-point perspective. When none does, the
picture is a parallel projection, and the angles of the three axes separate isometric, dimetric, trimetric and
oblique drawing. Lines that bend (fisheye, 4-, 5- and 6-point curvilinear drawing) are outside this model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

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
