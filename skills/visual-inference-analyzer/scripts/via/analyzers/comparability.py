"""Decide whether two frames support per-pixel comparison, and where they diverge.

One global shift cannot describe zoom, rotation or parallax. The frames are split into tiles
and each textured tile estimates its own residual shift; disagreement means per-pixel numbers
mix real visual change with geometric displacement.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import sobel_gradients
from via.analyzers.fidelity import (
    _alignment_representation,
    _overlap_ncc,
    _phase_corr_candidates,
    align_images_auto,
)

_COLS, _ROWS = 4, 3
_MIN_TILE = 48
_TILE_MATCH = 0.45
_COARSE_WIDTH = 80
# 80 px correlation: zoomed/rotated copies scored 0.45-0.80, different games at most 0.24.
_SAME_CONTENT_COARSE = 0.40
_MAX_RESIDUAL_PX = 2.0
_ROW_NAMES = ("top", "middle", "bottom")
_COL_NAMES = ("far-left", "centre-left", "centre-right", "far-right")


def _tiles(h: int, w: int) -> list[tuple[str, int, int, int, int]]:
    ys = np.linspace(0, h, _ROWS + 1).astype(int)
    xs = np.linspace(0, w, _COLS + 1).astype(int)
    return [
        (f"{_ROW_NAMES[r]} {_COL_NAMES[c]}", int(ys[r]), int(ys[r + 1]), int(xs[c]), int(xs[c + 1]))
        for r in range(_ROWS)
        for c in range(_COLS)
    ]


def _coarse(luma: np.ndarray) -> np.ndarray:
    """Block-average down to about 80 px wide so small zoom or rotation stops mattering."""
    h, w = luma.shape
    k = max(1, int(round(w / _COARSE_WIDTH)))
    hh, ww = h // k, w // k
    return luma[: hh * k, : ww * k].reshape(hh, k, ww, k).mean(axis=(1, 3), dtype=np.float32)


def assess_comparability(
    ref_luma: np.ndarray,
    cand_luma: np.ndarray,
    alignment: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a verdict for two equally sized [0, 1] luminance frames.

    Verdicts: ``comparable``, ``not_pixel_comparable`` (same content, different geometry),
    ``not_matched`` (different content, or too different to confirm it is the same),
    ``insufficient_data``. ``alignment`` is the result already applied by
    ``--auto-align``; without it the frames are judged exactly as given (shift 0, 0).
    """
    h, w = ref_luma.shape
    out: dict[str, Any] = {
        "verdict": "insufficient_data",
        "per_pixel_metrics_reliable": False,
        "global_correlation": None,
        "coarse_correlation": None,
        "textured_tiles": 0,
        "matched_tiles": 0,
        "still_geometry": False,
        "max_residual_shift_px": None,
        "applied_shift_xy": [0, 0],
        "suggested_shift_xy": None,
        "method": "local_contrast_ncc + per-tile phase correlation (4x3)",
        "reasons": [],
    }
    if not (alignment and alignment.get("enabled")) and np.array_equal(ref_luma, cand_luma):
        out.update(verdict="comparable", per_pixel_metrics_reliable=True, global_correlation=1.0)
        out["reasons"].append("Frames are identical in luminance.")
        return out
    if h < _ROWS * _MIN_TILE or w < _COLS * _MIN_TILE:
        out["reasons"].append("Frames are too small to test geometry tile by tile.")
        return out

    dx = dy = 0
    if alignment and alignment.get("succeeded"):
        dx, dy = (int(v) for v in alignment["shift_xy"])
    out["applied_shift_xy"] = [dx, dy]
    ref_rep = _alignment_representation(ref_luma)
    cand_rep = _alignment_representation(cand_luma)
    global_corr, _ = _overlap_ncc(ref_rep, cand_rep, dx, dy)
    out["global_correlation"] = round(float(global_corr), 4)

    residuals: list[float] = []
    correlations: list[float] = []
    for _, y0, y1, x0, x1 in _tiles(h, w):
        if float(ref_luma[y0:y1, x0:x1].std()) < 0.02:
            continue
        # Candidate window displaced by the applied shift, clipped to the frame.
        ry0, ry1 = max(y0, -dy), min(y1, h - dy)
        rx0, rx1 = max(x0, -dx), min(x1, w - dx)
        if ry1 - ry0 < _MIN_TILE or rx1 - rx0 < _MIN_TILE:
            continue
        r = ref_rep[ry0:ry1, rx0:rx1]
        c = cand_rep[ry0 + dy : ry1 + dy, rx0 + dx : rx1 + dx]
        best_corr, best_shift = -2.0, (0, 0)
        for sx, sy in _phase_corr_candidates(r, c, top_k=3, max_shift_frac=0.35):
            corr, overlap = _overlap_ncc(r, c, sx, sy)
            if overlap >= 40.0 and corr > best_corr:
                best_corr, best_shift = corr, (sx, sy)
        correlations.append(float(best_corr))
        if best_corr >= _TILE_MATCH:
            residuals.append(float(np.hypot(*best_shift)))

    out["textured_tiles"] = len(correlations)
    out["matched_tiles"] = len(residuals)
    if residuals:
        out["max_residual_shift_px"] = round(max(residuals), 2)
    if len(correlations) < 3:
        out["reasons"].append("Fewer than 3 textured tiles: not enough structure to compare.")
        return out

    matched_share = len(residuals) / len(correlations)
    moved = sum(1 for v in residuals if v > _MAX_RESIDUAL_PX)
    coarse = align_images_auto(_coarse(ref_luma), _coarse(cand_luma), min_overlap_pct=50.0)["alignment"]
    out["coarse_correlation"] = coarse["correlation"]
    same_content = matched_share >= 0.5 or float(coarse["correlation"]) >= _SAME_CONTENT_COARSE
    if not same_content:
        out["verdict"] = "not_matched"
        out["reasons"].append(
            "Structures do not match: different content, or geometry or lighting differ too much "
            "to confirm it is the same scene."
        )
    elif moved or matched_share < 0.5:
        out["verdict"] = "not_pixel_comparable"
        if moved:
            out["reasons"].append(
                f"{moved} of {len(residuals)} matching tiles need their own shift (> {_MAX_RESIDUAL_PX:.0f} px): "
                "camera position, zoom, perspective or object positions differ."
            )
        else:
            out["reasons"].append("Less than half of the textured tiles match the reference.")
            if len(residuals) >= 2:
                out["still_geometry"] = True
                out["reasons"].append(
                    f"The {len(residuals)} that match did not move, so the camera may be the same and the content changed "
                    "(water, light, weather); a fixed HUD over another view gives the same reading."
                )
    else:
        out["verdict"] = "comparable"
        out["per_pixel_metrics_reliable"] = True

    if not out["per_pixel_metrics_reliable"] and not (alignment and alignment.get("enabled")):
        probe = align_images_auto(ref_luma, cand_luma)["alignment"]
        if probe["succeeded"] and probe["shift_xy"] != [0, 0]:
            out["suggested_shift_xy"] = probe["shift_xy"]
            out["reasons"].append("A global shift improves the match: run again with --auto-align.")
    return out


def region_differences(ref_luma: np.ndarray, cand_luma: np.ndarray) -> list[dict[str, Any]]:
    """Per-tile luminance change and edge-energy retention, most different first."""
    h, w = ref_luma.shape
    if h < _ROWS * 8 or w < _COLS * 8:
        return []
    rows: list[dict[str, Any]] = []
    for name, y0, y1, x0, x1 in _tiles(h, w):
        r, c = ref_luma[y0:y1, x0:x1], cand_luma[y0:y1, x0:x1]
        rgx, rgy = sobel_gradients(r)[:2]
        cgx, cgy = sobel_gradients(c)[:2]
        ref_edges = float(np.mean(np.sqrt(rgx * rgx + rgy * rgy), dtype=np.float64))
        cand_edges = float(np.mean(np.sqrt(cgx * cgx + cgy * cgy), dtype=np.float64))
        rows.append(
            {
                "region": name,
                "box_px": [x0, y0, x1 - x0, y1 - y0],
                "mae_luma_0_255": round(float(np.mean(np.abs(c - r), dtype=np.float64)) * 255.0, 2),
                "mean_luma_delta": round(float(c.mean(dtype=np.float64) - r.mean(dtype=np.float64)), 4),
                "edge_energy_retention_pct": round(100.0 * cand_edges / ref_edges, 1) if ref_edges > 1e-4 else None,
            }
        )
    return sorted(rows, key=lambda row: row["mae_luma_0_255"], reverse=True)
