"""Ghost trails, fades and dissolves over a stream of consecutive frames.

*Ghost candidate*: where something was one frame ago and is gone three frames later, the current frame
holds a mixture ``background + alpha * (old - background)`` with 0 < alpha < 1. Motion blur,
transparency and particles can produce the same mixture, so this is a candidate, never a verdict.
Camera motion is compensated as a pure translation; frames with zoom or rotation are not assessed,
and the object has to move far enough to uncover the background within three frames.

*Fade*: several transitions in a row that are a change of gain and offset of the previous frame.
*Dissolve*: several frames in a row that are the average of their neighbours over a large area.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_AHEAD = 3
_GHOST_CONTRAST = 0.12
_ALPHA = (0.12, 0.85)
_MIN_PIXELS = 60
_GHOST_SHARE_PCT = 3.0
_MIN_RUN = 3


def _shifted(frame: np.ndarray, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """``frame`` sampled at ``(x + dx, y + dy)`` with bilinear weights, plus where that is inside."""
    h, w = frame.shape[:2]
    x0, y0 = int(np.floor(dx)), int(np.floor(dy))
    fx, fy = dx - x0, dy - y0
    ys, xs = np.arange(h) + y0, np.arange(w) + x0
    inside = ((ys >= 0) & (ys < h - 1))[:, None] & ((xs >= 0) & (xs < w - 1))[None, :]
    ys, xs = np.clip(ys, 0, h - 2), np.clip(xs, 0, w - 2)
    a, b = frame[ys][:, xs], frame[ys][:, xs + 1]
    c, d = frame[ys + 1][:, xs], frame[ys + 1][:, xs + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy, inside


def ghost_pixels(old: np.ndarray, current: np.ndarray, background: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ghost mask, eligible mask, alpha)`` for three aligned RGB frames in 0-1."""
    delta = old - background
    energy = (delta * delta).sum(axis=2)
    eligible = np.abs(delta).max(axis=2) > _GHOST_CONTRAST
    offset = current - background
    alpha = np.divide((offset * delta).sum(axis=2), energy, out=np.zeros_like(energy), where=eligible)
    residual = offset - alpha[..., None] * delta
    mixed = (eligible & (alpha > _ALPHA[0]) & (alpha < _ALPHA[1])
             & ((residual * residual).sum(axis=2) < 0.04 * energy + 0.0004))
    # One-pixel rims are anti-aliasing and sub-pixel motion; a trail has area.
    solid = np.zeros_like(mixed)
    solid[1:-1, 1:-1] = (mixed[1:-1, 1:-1] & mixed[:-2, 1:-1] & mixed[2:, 1:-1]
                         & mixed[1:-1, :-2] & mixed[1:-1, 2:])
    return solid, eligible, alpha


class EffectsTracker:
    """Fed once per frame with the RGB frame and the transition row that led to it."""

    def __init__(self) -> None:
        self._frames: list[tuple[str, np.ndarray]] = []
        self._moves: list[tuple[float, float] | None] = []
        self.rows: list[dict[str, Any]] = []
        self.peak: dict[str, Any] | None = None
        self._affine: list[dict[str, Any] | None] = []
        self._blend: list[tuple[str, bool]] = []

    def add(self, name: str, rgb: np.ndarray, transition: dict[str, Any] | None) -> None:
        frame = rgb.astype(np.float32) / 255.0
        if transition is not None:
            self._moves.append(_translation(transition))
            self._affine.append(_affine(self._frames[-1][1], frame, name))
        self._frames.append((name, frame))
        if len(self._frames) >= 3:
            self._blend.append(_is_blend(*(f for _, f in self._frames[-3:]), self._frames[-2][0]))
        if len(self._frames) == _AHEAD + 2:
            self._ghost()
            self._frames.pop(0)
            self._moves.pop(0)

    def _ghost(self) -> None:
        name, current = self._frames[1]
        moves = self._moves
        if any(m is None for m in moves):
            self.rows.append({"frame": name, "ghost_pct": None, "ghost_share_pct": None, "alpha_median": None})
            return
        old, old_inside = _shifted(self._frames[0][1], -moves[0][0], -moves[0][1])
        ahead_x = sum(m[0] for m in moves[1:])
        ahead_y = sum(m[1] for m in moves[1:])
        background, back_inside = _shifted(self._frames[-1][1], ahead_x, ahead_y)
        ghost, eligible, alpha = ghost_pixels(old, current, background)
        inside = old_inside & back_inside
        ghost &= inside
        eligible &= inside
        count, area = int(ghost.sum()), int(eligible.sum())
        share = round(100.0 * count / area, 2) if area >= _MIN_PIXELS else None
        row = {
            "frame": name,
            "ghost_pct": round(100.0 * count / ghost.size, 3),
            "ghost_share_pct": share,
            "alpha_median": round(float(np.median(alpha[ghost])), 3) if count >= _MIN_PIXELS else None,
        }
        self.rows.append(row)
        if count >= _MIN_PIXELS and (self.peak is None or count > self.peak["count"]):
            self.peak = {"count": count, "frame": name, "rgb": (current * 255).astype(np.uint8), "mask": ghost}

    def result(self) -> dict[str, Any]:
        assessed = [r for r in self.rows if r["ghost_share_pct"] is not None]
        hits = [r for r in assessed
                if r["ghost_share_pct"] >= _GHOST_SHARE_PCT and r["alpha_median"] is not None]
        ghosting = {
            "assessed_frames": len(assessed),
            "frames_with_candidate": len(hits),
            "candidate": bool(len(hits) >= 2) if assessed else None,
            "mean_share_pct": round(float(np.mean([r["ghost_share_pct"] for r in assessed])), 2) if assessed else None,
            "alpha_median": round(float(np.median([r["alpha_median"] for r in hits])), 3) if hits else None,
            "peak_frame": self.peak["frame"] if self.peak and hits else None,
            "note": "A mixture of the old position and the uncovered background. Motion blur, transparency and "
                    "particles look the same.",
        }
        return {"ghosting": ghosting, "transitions_effects": self._effects()}

    def _effects(self) -> list[dict[str, Any]]:
        fades = _runs([(a["name"], True, a["direction"]) if a else (None, False, 0) for a in self._affine])
        dissolves = _runs([(name, mixed, 1) for name, mixed in self._blend])
        out = [{"type": "fade", "first_frame": a, "last_frame": b, "transitions": n} for a, b, n in fades]
        for first, last, count in dissolves:
            # A fade is also an average of its neighbours; keep the more specific name.
            if not any(f["first_frame"] <= last and first <= f["last_frame"] for f in out):
                out.append({"type": "dissolve", "first_frame": first, "last_frame": last, "transitions": count})
        return out[:20]


def _runs(items: list[tuple[str | None, bool, int]]) -> list[tuple[str, str, int]]:
    found, run = [], []
    for name, active, direction in [*items, (None, False, 0)]:
        if active and (not run or run[-1][1] == direction):
            run.append((name, direction))
            continue
        if len(run) >= _MIN_RUN:
            found.append((run[0][0], run[-1][0], len(run)))
        run = [(name, direction)] if active else []
    return found


def _translation(row: dict[str, Any]) -> tuple[float, float] | None:
    if row.get("probable_cut") or row.get("camera_shift_px") is None:
        return None
    if abs((row.get("camera_scale") or 1.0) - 1.0) > 0.004 or abs(row.get("camera_rotation_deg") or 0.0) > 0.2:
        return None
    return float(row["camera_shift_px"][0]), float(row["camera_shift_px"][1])


def _affine(previous: np.ndarray, current: np.ndarray, name: str) -> dict[str, Any] | None:
    """A transition that is mostly ``current = gain * previous + offset`` with a visible change."""
    a, b = previous[::2, ::2].mean(axis=2).ravel(), current[::2, ::2].mean(axis=2).ravel()
    variance = float(a.var())
    gain = float(((a - a.mean()) * (b - b.mean())).mean() / variance) if variance > 1e-6 else 0.0
    offset = float(b.mean() - gain * a.mean())
    residual = float(np.abs(b - (gain * a + offset)).mean())
    change = float(b.mean() - a.mean())
    spread = float(b.std() - a.std())
    if residual > 0.01 or (abs(change) < 0.008 and abs(spread) < 0.006):
        return None
    return {"name": name, "direction": 1 if (change if abs(change) >= 0.008 else spread) > 0 else -1}


def _is_blend(before: np.ndarray, centre: np.ndarray, after: np.ndarray, name: str) -> tuple[str, bool]:
    a, b, c = (f[::2, ::2] for f in (before, centre, after))
    changed = np.abs(c - a).max(axis=2) > 8.0 / 255.0
    if changed.mean() < 0.25:
        return name, False
    linear = float(np.abs(b - (a + c) / 2.0)[changed].mean())
    return name, linear < 0.12 * float(np.abs(c - a)[changed].mean())
