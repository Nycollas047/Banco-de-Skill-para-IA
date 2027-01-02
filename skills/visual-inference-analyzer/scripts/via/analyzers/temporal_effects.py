"""Ghost trails, fades and dissolves over a stream of consecutive frames.

*Ghost candidate*: where something was one frame ago and is gone three frames later, the current frame
holds a mixture ``background + alpha * (old - background)`` with 0 < alpha < 1. Motion blur,
transparency and particles can produce the same mixture, so this is a candidate, never a verdict.
Camera motion is compensated as a pure translation; frames with zoom or rotation are not assessed,
and the object has to move far enough to uncover the background within three frames.

*Fade*: several transitions in a row that are a change of gain and offset of the previous frame.
*Dissolve*: several frames in a row that are the average of their neighbours over a large area.

*Flash screening*: counts, in any one second, pairs of opposing changes of relative luminance (or of saturated
red) that happen together over a large enough part of some area of the picture. The thresholds follow WCAG 2.3.1
(https://www.w3.org/WAI/WCAG22/Understanding/three-flashes-or-below-threshold.html). It is a screening: viewing
distance and screen size are unknown, so it certifies nothing and is not medical advice.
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
_FLASH_WIDTH = 96
_FLASH_STEP = 0.10  # relative luminance
_FLASH_DARK_BELOW = 0.80
_RED_STEP = 0.2  # distance in the CIE 1976 u'v' diagram
_RED_SATURATED = 0.8
_VEIL = 0.002  # neutral light added before reading color: black has no hue, and noise in the dark must not get one
_FLASH_AREA = 0.25  # of a window a third of the picture wide and high
_FLASHES_PER_SECOND = 3
_LINEAR = np.array([v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in np.arange(256) / 255.0],
                   dtype=np.float32)


class _Swings:
    """Per pixel: did the value just move by ``step`` against its last extreme (+1 up, -1 down, 0 no)?"""

    def __init__(self, first: np.ndarray, step: float, dark_below: float | None) -> None:
        self.step, self.dark_below = step, dark_below
        self.low, self.high = first.copy(), first.copy()
        self.way = np.zeros(first.shape, dtype=np.int8)

    def add(self, value: np.ndarray) -> np.ndarray:
        up = (self.way <= 0) & (value - self.low >= self.step)
        down = (self.way >= 0) & (self.high - value >= self.step)
        if self.dark_below is not None:
            up &= self.low < self.dark_below
            down &= value < self.dark_below
        np.minimum(self.low, value, out=self.low)
        np.maximum(self.high, value, out=self.high)
        for moved, way in ((up, 1), (down, -1)):
            self.way[moved] = way
            self.low[moved] = value[moved]
            self.high[moved] = value[moved]
        return up.astype(np.int8) - down.astype(np.int8)


class _RedSwings:
    """Per pixel: did the color just go to (+1) or leave (-1) a saturated red, more than ``_RED_STEP`` away?

    WCAG 2.x working definition: one state has R/(R+G+B) >= 0.8 and the two states are more than 0.2 apart in
    u'v'. Two saturated reds are never that far apart, so a pulse from bright to dark red is not a red flash.
    """

    _PURE = np.array([0.4507, 0.5229], dtype=np.float32)  # u'v' of the sRGB red primary

    def __init__(self, linear: np.ndarray) -> None:
        uv, red = self._read(linear)
        self.far, self.near = uv.copy(), uv.copy()
        self.was_red = red.copy()
        self.way = np.zeros(red.shape, dtype=np.int8)

    @staticmethod
    def _read(linear: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rgb = linear + _VEIL
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        x = 0.4124 * r + 0.3576 * g + 0.1805 * b
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        z = 0.0193 * r + 0.1192 * g + 0.9505 * b
        below = x + 15.0 * y + 3.0 * z
        return np.stack([4.0 * x / below, 9.0 * y / below], axis=-1), r >= _RED_SATURATED * (r + g + b)

    def add(self, linear: np.ndarray) -> np.ndarray:
        uv, red = self._read(linear)

        def apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return np.linalg.norm(a - b, axis=-1)

        up = (self.way <= 0) & red & (apart(uv, self.far) > _RED_STEP)
        down = (self.way >= 0) & self.was_red & (apart(uv, self.near) > _RED_STEP) & ~up
        # ``far`` is the least red state and ``near`` the reddest one since the last swing.
        from_red = apart(uv, self._PURE)
        less = from_red > apart(self.far, self._PURE)
        more = red & (~self.was_red | (from_red < apart(self.near, self._PURE)))
        self.far[less | up] = uv[less | up]
        self.near[more] = uv[more]
        self.was_red = (self.was_red | red) & ~down
        self.far[down] = uv[down]
        self.way[up], self.way[down] = 1, -1
        return up.astype(np.int8) - down.astype(np.int8)


class FlashMeter:
    """Fed once per RGB frame; ``result`` says whether any one second holds more than three flashes."""

    def __init__(self) -> None:
        self._light: _Swings | None = None
        self._red: _RedSwings | None = None
        self._events: dict[str, list[list[tuple[int, int]]]] = {}
        self.count = 0

    def _measure(self, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = max(1, rgb.shape[1] // _FLASH_WIDTH)
        h, w = rgb.shape[0] // k, rgb.shape[1] // k
        linear = _LINEAR[rgb[: h * k, : w * k]].reshape(h, k, w, k, 3).mean(axis=(1, 3))
        light = 0.2126 * linear[..., 0] + 0.7152 * linear[..., 1] + 0.0722 * linear[..., 2]
        return light.astype(np.float32), linear.astype(np.float32)

    def add(self, rgb: np.ndarray) -> None:
        light, linear = self._measure(rgb)
        index, self.count = self.count, self.count + 1
        if self._light is None:
            self._light = _Swings(light, _FLASH_STEP, _FLASH_DARK_BELOW)
            self._red = _RedSwings(linear)
            return
        assert self._red is not None
        height, width = light.shape
        wh, ww = max(1, height // 3), max(1, width // 3)
        tops = sorted({round(i * (height - wh) / 4) for i in range(5)})
        lefts = sorted({round(i * (width - ww) / 4) for i in range(5)})
        for kind, moved in (("general", self._light.add(light)), ("red", self._red.add(linear))):
            if not moved.any():
                continue
            windows = self._events.setdefault(kind, [[] for _ in range(len(tops) * len(lefts))])
            for n, (top, left) in enumerate((t, l) for t in tops for l in lefts):
                part = moved[top : top + wh, left : left + ww]
                up, down = float((part > 0).mean()), float((part < 0).mean())
                way = 1 if up >= _FLASH_AREA and up >= down else -1 if down >= _FLASH_AREA else 0
                if way and (not windows[n] or windows[n][-1][1] != way):
                    windows[n].append((index, way))

    def result(self, times_s: list[float] | None) -> dict[str, Any]:
        if times_s is None or len(times_s) < self.count or self.count < 2:
            return {"status": "not_measured", "reason": "needs the time of each frame"}
        most = {"general": 0, "red": 0}
        hot: list[float] = []
        for kind, windows in self._events.items():
            for events in windows:
                stamps = [times_s[i] for i, _ in events]
                start = 0
                for end, stamp in enumerate(stamps):
                    while stamp - stamps[start] >= 1.0:
                        start += 1
                    flashes = (end - start + 1) // 2
                    most[kind] = max(most[kind], flashes)
                    if flashes > _FLASHES_PER_SECOND:
                        hot.extend((stamps[start], stamp))
        intervals: list[list[float]] = []
        for a, b in sorted(zip(hot[::2], hot[1::2])):
            if intervals and a <= intervals[-1][1] + 0.5:
                intervals[-1][1] = max(intervals[-1][1], b)
            else:
                intervals.append([a, b])
        return {
            "status": "exceeds_three_per_second" if intervals else "within_three_per_second",
            "max_general_flashes_in_1s": most["general"],
            "max_red_flashes_in_1s": most["red"],
            "intervals_s": [[round(a, 3), round(b, 3)] for a, b in intervals[:20]],
            "note": "Screening after WCAG 2.3.1 thresholds; not a certified photosensitivity test and not medical advice.",
        }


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
