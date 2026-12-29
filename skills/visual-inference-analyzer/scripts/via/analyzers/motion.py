"""Streaming analysis of consecutive frames: duplicates, motion, temporal outliers and luminance rhythm.

Frames are fed one at a time and at most three are held. A *temporal outlier* is a pixel of one frame
that is brighter (or darker) than everything found around its motion-compensated position in BOTH
neighbouring frames. It is what flicker, shimmer, particles, film grain and tracking errors have in
common; the number does not say which one it is. Ghosting is not detected.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import local_min_max_3x3
from via.analyzers import optical_flow as flow_
from via.analyzers.registration import _sample
from via.analyzers.fidelity import _overlap_ncc
from via.analyzers.temporal import _global_shift
from via.analyzers.temporal_effects import EffectsTracker, FlashMeter
from via.core import to_luma

STEP = 8.0 / 255.0
_DUPLICATE_MEAN = 1.0 / 255.0
# Changed pixels with all four neighbours changed too: compression speckle does not count, a small object does.
_DUPLICATE_SOLID_PX = 16
# A thin moving edge has no such pixel, but it is a long straight line. A codec refining a repeated frame also changes
# pixels on edges, in short pieces (longest run 18 px on a textured x264 clip at CRF 23).
_DUPLICATE_RUN_PX = 24
_EDGE_GRADIENT = 0.04
_STATIC_PX = 0.2
_INDEPENDENT_PX = 1.0
_EXPOSURE_STEP = 3.0
_PERIOD_MIN_FRAMES = 16
_PERIOD_MIN_AMPLITUDE = 1.0
_PERIOD_MIN_SHARE = 0.5
# A hard cut: much of the picture changed, its structure no longer correlates and it cannot be tracked.
_CUT_CHANGED_PCT = 20.0
_CUT_MAX_CORRELATION = 0.5
_CUT_MAX_TRACKED_PCT = 40.0


def _spectrum_peak(series: np.ndarray) -> tuple[float, float, float]:
    """``(cycles per frame, amplitude, share of variation)`` of the strongest oscillation."""
    n = series.size
    t = np.arange(n, dtype=np.float64)
    detrended = series - np.polyval(np.polyfit(t, series, 1), t)
    window = np.hanning(n)
    spectrum = np.fft.rfft(detrended * window)
    power = np.abs(spectrum) ** 2
    power[:2] = 0.0
    total = float(power.sum())
    if total <= 1e-12:
        return 0.0, 0.0, 0.0
    k = int(np.argmax(power))
    share = float(power[max(k - 1, 0) : k + 2].sum()) / total
    scale = 1.0 if (n % 2 == 0 and k == n // 2) else 2.0
    return k / n, scale * float(np.abs(spectrum[k])) / float(window.sum()), share


def _periodic(series: np.ndarray, fps: float | None) -> dict[str, Any] | None:
    if series.size < _PERIOD_MIN_FRAMES:
        return None
    frequency, amplitude, share = _spectrum_peak(series)
    if amplitude < _PERIOD_MIN_AMPLITUDE or share < _PERIOD_MIN_SHARE:
        return None
    return {
        "cycles_per_frame": round(frequency, 4),
        "period_frames": round(1.0 / frequency, 2),
        "hz": round(frequency * fps, 3) if fps else None,
        "amplitude_0_255": round(amplitude, 2),
        "share_of_variation": round(share, 3),
    }


def is_duplicate(diff: np.ndarray) -> bool:
    """Whether a luma difference between two frames is only what compression adds to a repeated frame."""
    if float(np.mean(np.abs(diff), dtype=np.float64)) >= _DUPLICATE_MEAN:
        return False
    moved = np.abs(diff) > STEP
    solid = moved[1:-1, 1:-1] & moved[:-2, 1:-1] & moved[2:, 1:-1] & moved[1:-1, :-2] & moved[1:-1, 2:]
    if int(solid.sum()) >= _DUPLICATE_SOLID_PX:
        return False
    return not (_has_run(moved, _DUPLICATE_RUN_PX) or _has_run(moved.T, _DUPLICATE_RUN_PX))


def _has_run(moved: np.ndarray, length: int) -> bool:
    """Whether some column has ``length`` changed pixels in a row."""
    run, size = moved, 1
    while size < length and run.shape[0]:
        step = min(size, length - size)
        run = run[step:] & run[:-step]
        size += step
    return bool(run.any())


class SequenceAnalyzer:
    def __init__(self, *, grid: tuple[int, int] = (3, 3)) -> None:
        self.grid = grid
        self.transitions: list[dict[str, Any]] = []
        self.effects = EffectsTracker()
        self.flashes = FlashMeter()
        self.frames: list[dict[str, Any]] = []
        self.count = 0
        self._window: list[dict[str, Any]] = []
        self.luma_means: list[float] = []
        self._cells: list[np.ndarray] = []
        self.size: tuple[int, int] | None = None
        self._points: np.ndarray | None = None
        self._shape: tuple[int, int] = (0, 0)
        self.outlier_count: np.ndarray | None = None
        self.valid_count: np.ndarray | None = None
        self.peak: dict[str, Any] | None = None
        self.fastest: dict[str, Any] | None = None
        self._edge_outliers = 0
        self._all_outliers = 0

    # -- feeding ---------------------------------------------------------------------------------

    def add(self, name: str, rgb: np.ndarray) -> None:
        self.flashes.add(rgb)
        luma = to_luma(rgb)
        height, width = luma.shape
        if self.size is None:
            self.size = (width, height)
            self._points, self._shape = flow_.grid_points(width, height)
            self.outlier_count = np.zeros(luma.shape, dtype=np.float32)
            self.valid_count = np.zeros(luma.shape, dtype=np.float32)
        current = {"name": name, "rgb": rgb, "luma": luma, "pyramid": flow_.pyramid(luma), "index": self.count}
        self.count += 1
        self.luma_means.append(float(luma.mean(dtype=np.float64)) * 255.0)
        cols, rows = self.grid
        ys = np.linspace(0, height, rows + 1).astype(int)
        xs = np.linspace(0, width, cols + 1).astype(int)
        cells = [luma[ys[r] : ys[r + 1], xs[c] : xs[c + 1]].mean() for r in range(rows) for c in range(cols)]
        self._cells.append(np.array(cells, dtype=np.float64) * 255.0)

        row = None
        if self._window:
            self._transition(self._window[-1], current)
            row = self.transitions[-1]
        self.effects.add(name, rgb, row)
        self._window.append(current)
        if len(self._window) == 3:
            self._center(*self._window)
            self._window.pop(0)

    def _transition(self, previous: dict, current: dict) -> None:
        diff = current["luma"] - previous["luma"]
        mean_abs = float(np.mean(np.abs(diff), dtype=np.float64))
        changed = float(np.mean(np.abs(diff) > STEP, dtype=np.float64)) * 100.0
        duplicate = is_duplicate(diff)
        row: dict[str, Any] = {
            "from": previous["name"],
            "to": current["name"],
            "changed_pct": round(changed, 3),
            "mean_abs_luma_0_255": round(mean_abs * 255.0, 3),
            "duplicate": bool(duplicate),
            "camera_shift_px": None,
            "camera_scale": None,
            "camera_rotation_deg": None,
            "flow_median_px": None,
            "flow_p95_px": None,
            "tracked_points_pct": None,
            "independent_motion_pct": None,
            "probable_cut": False,
        }
        points = self._points
        assert points is not None and self.size is not None
        if duplicate:
            zero, ok = np.zeros_like(points), np.ones(len(points), dtype=bool)
            forward = back = (zero, ok, None)
            row.update(camera_shift_px=[0.0, 0.0], camera_scale=1.0, camera_rotation_deg=0.0)
            static = True
        else:
            dx, dy = _global_shift(previous["luma"], current["luma"])
            fwd_flow, fwd_ok = flow_.track(previous["pyramid"], current["pyramid"], points, (dx, dy))
            back_flow, back_ok = flow_.track(current["pyramid"], previous["pyramid"], points, (-dx, -dy))
            fwd_model = flow_.fit_global(points[fwd_ok], fwd_flow[fwd_ok], self.size)
            back_model = flow_.fit_global(points[back_ok], back_flow[back_ok], self.size)
            forward, back = (fwd_flow, fwd_ok, fwd_model), (back_flow, back_ok, back_model)
            row["tracked_points_pct"] = round(100.0 * float(fwd_ok.mean()), 1)
            static = (dx, dy) == (0, 0)
            if fwd_ok.any():
                magnitude = np.linalg.norm(fwd_flow[fwd_ok], axis=1)
                row["flow_median_px"] = round(float(np.median(magnitude)), 3)
                row["flow_p95_px"] = round(float(np.percentile(magnitude, 95)), 3)
            if fwd_model is not None:
                a, b, tx, ty = fwd_model
                row["camera_shift_px"] = [round(float(tx), 3), round(float(ty), 3)]
                row["camera_scale"] = round(float(np.hypot(a, b)), 5)
                row["camera_rotation_deg"] = round(float(np.degrees(np.arctan2(b, a))), 3)
                residual = fwd_flow[fwd_ok] - flow_.global_flow(fwd_model, points[fwd_ok], self.size)
                independent = np.linalg.norm(residual, axis=1) > _INDEPENDENT_PX
                row["independent_motion_pct"] = round(100.0 * float(independent.mean()), 2)
                static = bool(
                    np.hypot(tx, ty) < _STATIC_PX and abs(np.hypot(a, b) - 1) < 0.001 and abs(b) < 0.001
                )
            speed = row["flow_p95_px"] or 0.0
            if self.fastest is None or speed > self.fastest["speed"]:
                self.fastest = {
                    "speed": speed, "rgb": previous["rgb"], "points": points, "flow": fwd_flow, "ok": fwd_ok,
                    "from": previous["name"], "to": current["name"],
                }
        if not duplicate and changed > _CUT_CHANGED_PCT and (row["tracked_points_pct"] or 0.0) < _CUT_MAX_TRACKED_PCT:
            if _overlap_ncc(previous["luma"], current["luma"], dx, dy)[0] < _CUT_MAX_CORRELATION:
                row["probable_cut"], static = True, False
                for key in ("camera_shift_px", "camera_scale", "camera_rotation_deg", "flow_median_px",
                            "flow_p95_px", "independent_motion_pct"):
                    row[key] = None
        previous["cut_after"] = current["cut_before"] = row["probable_cut"]
        row["camera_static"] = static
        previous["forward"], previous["static_after"] = forward, static
        current["back"], current["static_before"] = back, static
        self.transitions.append(row)

    def _center(self, before: dict, center: dict, after: dict) -> None:
        if center["cut_before"] or center["cut_after"]:
            # One neighbour belongs to another scene: there is nothing to compare this frame with.
            self.frames.append(
                {"frame": center["name"], "outlier_pct": None, "static_flicker_pct": None,
                 "edge_alternation_pct": None, "flat_alternation_pct": None,
                 "compensated_edge_alternation_pct": None, "compensated_flat_alternation_pct": None}
            )
            return
        luma = center["luma"]
        height, width = luma.shape
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        low = high = None
        warped = []
        valid = np.ones(luma.shape, dtype=bool)
        for other, (flow, ok, model) in ((before, center["back"]), (after, center["forward"])):
            assert self._points is not None and self.size is not None
            field = flow_.dense_flow(self._points, self._shape, flow, ok, model, self.size)
            sx, sy = xs + field[..., 0], ys + field[..., 1]
            local_min, local_max = local_min_max_3x3(other["luma"])
            # local_min_max_3x3 pads with zeros: keep a margin away from the borders.
            lo, inside = _sample(local_min, sx, sy)
            hi = _sample(local_max, sx, sy)[0]
            warped.append(_sample(other["luma"], sx, sy)[0])
            valid &= inside & (sx >= 1) & (sx <= width - 2) & (sy >= 1) & (sy <= height - 2)
            low = lo if low is None else np.minimum(low, lo)
            high = hi if high is None else np.maximum(high, hi)
        valid[:2], valid[-2:], valid[:, :2], valid[:, -2:] = False, False, False, False
        outlier = valid & ((luma > high + STEP) | (luma < low - STEP))

        gy, gx = np.gradient(luma)
        on_edge = np.hypot(gx, gy) > _EDGE_GRADIENT
        usable = int(valid.sum())
        count = int(outlier.sum())
        self._all_outliers += count
        self._edge_outliers += int((outlier & on_edge).sum())
        assert self.outlier_count is not None and self.valid_count is not None
        self.outlier_count += outlier
        self.valid_count += valid
        value = 100.0 * count / usable if usable else 0.0

        flicker = edge_alternation = flat_alternation = None
        if center["static_before"] and center["static_after"]:
            d1, d2 = luma - before["luma"], after["luma"] - luma
            reversed_change = (np.abs(d1) > STEP) & (np.abs(d2) > STEP) & (d1 * d2 < 0)
            flicker = round(float(np.mean(reversed_change, dtype=np.float64)) * 100.0, 3)
            # A pixel beside an edge is flat in one frame and edge in another: use all three.
            edges = on_edge.copy()
            for other in (before, after):
                oy, ox = np.gradient(other["luma"])
                edges |= np.hypot(ox, oy) > _EDGE_GRADIENT
            if 64 <= int(edges.sum()) <= edges.size - 64:
                edge_alternation = round(float(reversed_change[edges].mean()) * 100.0, 3)
                flat_alternation = round(float(reversed_change[~edges].mean()) * 100.0, 3)
        # The same reversal test after motion compensation, so that a slowly panning scene is covered too.
        r1, r2 = luma - warped[0], warped[1] - luma
        reversal = (np.abs(r1) > STEP) & (np.abs(r2) > STEP) & (r1 * r2 < 0) & valid
        sharp = on_edge & valid
        flat = ~on_edge & valid
        moved_edge = round(float(reversal[sharp].mean()) * 100.0, 3) if sharp.sum() >= 64 else None
        moved_flat = round(float(reversal[flat].mean()) * 100.0, 3) if flat.sum() >= 64 else None
        self.frames.append(
            {"frame": center["name"], "outlier_pct": round(value, 3), "static_flicker_pct": flicker,
             "edge_alternation_pct": edge_alternation, "flat_alternation_pct": flat_alternation,
             "compensated_edge_alternation_pct": moved_edge, "compensated_flat_alternation_pct": moved_flat}
        )
        score = max(value, flicker or 0.0)
        if self.peak is None or score > self.peak["score"]:
            self.peak = {
                "score": score, "names": [before["name"], center["name"], after["name"]],
                "frames": [before["rgb"], center["rgb"], after["rgb"]], "mask": outlier,
            }

    # -- summary ---------------------------------------------------------------------------------

    def result(self, stamps_ms: list[float] | None = None) -> dict[str, Any]:
        from via.analyzers.media_probe import interval_stats

        result: dict[str, Any] = {
            "status": "ok" if self.count >= 3 else "insufficient_data",
            "frame_count": self.count,
            "analysis_resolution": list(self.size) if self.size else None,
            "timing": None,
            "method": (
                "luma at analysis resolution; Lucas-Kanade grid flow with round-trip check; outlier = outside "
                "the 3x3 range of both motion-compensated neighbours by more than 8/255"
            ),
            "not_assessed": [
                "ghosting from slow, rotating or zooming motion: the trail test needs uncovered background",
                "shimmering: edge alternation is measured, but it does not separate shimmer from other motion",
                "cause of an outlier: flicker, shimmer, particles, grain, compression or tracking error",
            ],
            "limitations": [
                "Validated on synthetic sequences only.",
                "Luma only: a change of color at the same brightness is not seen.",
                "A changed area smaller than about 6x6 px still counts as a repeated frame.",
                "Edges that crawl by about one pixel fall inside the 3x3 tolerance and are not counted.",
                "The compensated edge alternation also rises with moving objects, zoom and resampled pans, so it does not "
                "identify shimmering.",
                "Objects smaller than about two grid steps (32 px) are not motion compensated.",
                "A lossy encoder changes pixels between frames by itself.",
            ],
        }
        fps = None
        if stamps_ms is not None and len(stamps_ms) == self.count:
            result["timing"] = interval_stats(stamps_ms)
            if result["timing"] and not result["timing"]["variable"]:
                fps = 1000.0 / result["timing"]["median_ms"]
            for row, interval in zip(self.transitions, np.diff(np.asarray(stamps_ms))):
                row["interval_ms"] = round(float(interval), 3)
        else:
            result["limitations"].append("No timestamps: rates are per frame, not per second.")
        result["transitions"] = self.transitions
        result["frames"] = self.frames
        if self.count < 3:
            result["limitations"].append("Need at least 3 consecutive frames.")
            return result

        duplicates = [row["duplicate"] for row in self.transitions]
        longest = run = 0
        for flag in duplicates:
            run = run + 1 if flag else 0
            longest = max(longest, run)
        moving = [row for row in self.transitions if not row["duplicate"]]
        cuts = [row["to"] for row in self.transitions if row["probable_cut"]]
        result["cuts"] = {
            "count": len(cuts),
            "first_frames_after": cuts[:20],
            "note": "Heuristic for hard cuts; fades and dissolves are listed in transitions_effects. Frames beside a "
                    "cut are left out of the instability figures.",
        }
        result["duplicates"] = {
            "count": sum(duplicates),
            "pct_of_transitions": round(100.0 * sum(duplicates) / len(duplicates), 2),
            "longest_run": longest,
            "unique_content_fps": None,
            "note": "A repeated frame and a scene where nothing moved look the same.",
        }
        if stamps_ms is not None and len(stamps_ms) == self.count:
            duration = (stamps_ms[-1] - stamps_ms[0]) / 1000.0
            if duration > 0:
                result["duplicates"]["unique_content_fps"] = round(len(moving) / duration, 3)

        def median_of(key: str) -> float | None:
            values = [row[key] for row in moving if row[key] is not None and not row["probable_cut"]]
            return round(float(np.median(values)), 3) if values else None

        result["motion"] = {
            "camera_static_transitions": sum(row["camera_static"] for row in self.transitions),
            "flow_median_px": median_of("flow_median_px"),
            "tracked_points_pct": median_of("tracked_points_pct"),
            "independent_motion_pct": median_of("independent_motion_pct"),
        }
        compared = [row for row in self.frames if row["outlier_pct"] is not None]
        outliers = [row["outlier_pct"] for row in compared]
        flickers = [row["static_flicker_pct"] for row in compared if row["static_flicker_pct"] is not None]

        def mean_of(key: str) -> float | None:
            values = [row[key] for row in compared if row[key] is not None]
            return round(float(np.mean(values)), 3) if values else None
        result["instability"] = {
            "mean_outlier_pct": mean_of("outlier_pct"),
            "max_outlier_pct": round(max(outliers), 3) if outliers else None,
            "peak_frame": max(compared, key=lambda row: row["outlier_pct"])["frame"] if outliers and max(outliers) > 0 else None,
            "outliers_on_edges_pct": (
                round(100.0 * self._edge_outliers / self._all_outliers, 1) if self._all_outliers else None
            ),
            "static_flicker_mean_pct": round(float(np.mean(flickers)), 3) if flickers else None,
            "static_flicker_frames": len(flickers),
            "edge_alternation_pct": mean_of("edge_alternation_pct"),
            "flat_alternation_pct": mean_of("flat_alternation_pct"),
        }
        result.update(self.effects.result())
        for key in ("compensated_edge_alternation_pct", "compensated_flat_alternation_pct"):
            result["instability"][key] = mean_of(key)
        means = np.asarray(self.luma_means)
        steps = [
            {"frame": self.transitions[i]["to"], "delta_0_255": round(float(d), 2)}
            for i, d in enumerate(np.diff(means))
            if abs(d) > _EXPOSURE_STEP and not self.transitions[i]["probable_cut"]
        ]
        seconds = None if stamps_ms is None or len(stamps_ms) != self.count else [t / 1000.0 for t in stamps_ms]
        result["flashes"] = self.flashes.result(seconds)
        result["luminance"] = {
            "mean_series_range_0_255": round(float(means.max() - means.min()), 3),
            "step_count": len(steps),
            "steps": steps[:20],
            "periodic": None if cuts else _periodic(means, fps),
            "periodic_cell": None,
            "periodic_cell_assessed": False,
        }
        cells = np.stack(self._cells)
        # A screen cell only follows one piece of the scene while the camera holds still.
        still = not cuts and result["motion"]["camera_static_transitions"] >= 0.9 * len(self.transitions)
        found = [(p["amplitude_0_255"], index, p) for index in range(cells.shape[1] if still else 0)
                 if (p := _periodic(cells[:, index], fps)) is not None]
        result["luminance"]["periodic_cell_assessed"] = bool(still and len(self.luma_means) >= _PERIOD_MIN_FRAMES)
        if found:
            _, index, peak = max(found, key=lambda item: item[:2])
            cols = self.grid[0]
            result["luminance"]["periodic_cell"] = {"col": index % cols, "row": index // cols, **peak}
        return result

    def outlier_frequency(self) -> np.ndarray | None:
        """Fraction of analyzed frames in which each screen position was an outlier."""
        if self.outlier_count is None or not self.frames:
            return None
        assert self.valid_count is not None
        return np.divide(
            self.outlier_count, self.valid_count, out=np.full_like(self.outlier_count, np.nan),
            where=self.valid_count > 0,
        )
