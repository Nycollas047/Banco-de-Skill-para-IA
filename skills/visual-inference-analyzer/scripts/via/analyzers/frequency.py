"""Spatial frequency content of the encoded luminance (2D FFT with a Hann window).

Frequencies are in cycles per pixel of the analysis image: 0.5 is the finest pattern an axis can hold.
High-frequency energy is detail, noise, aliasing, dithering or compression alike; the numbers do not say which.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Radial band limits in cycles per pixel.
LOW_LIMIT = 0.10
HIGH_LIMIT = 0.25
RADIAL_BINS = 36
RADIAL_MAX = 0.72
_MIN_SIDE = 32
_MIN_CELL = 16
_FLAT_STD = 0.005
# A periodic candidate must stand this far above what surrounds it four bins away.
_PEAK_ISOLATION = 8.0
_PEAK_MIN_SHARE_PCT = 0.5
_PEAK_MIN_FREQUENCY = 0.03


def power_spectrum(luma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(power, fy, fx)`` for the half plane ``fx >= 0``.

    ``power`` is scaled so that its sum over the whole plane is the variance of the windowed image.
    """
    h, w = luma.shape
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    weight = float(np.sum(window.astype(np.float64) ** 2))
    centered = luma.astype(np.float32, copy=False) - np.float32(np.sum(luma * window) / window.sum())
    spectrum = np.fft.rfft2(centered * window)
    power = (spectrum.real**2 + spectrum.imag**2) / (h * w * weight)
    power[0, 0] = 0.0
    return power, np.fft.fftfreq(h), np.fft.rfftfreq(w)


def _plane_weights(width: int, columns: int) -> np.ndarray:
    """Columns of the half plane that stand for two columns of the full plane count twice."""
    weights = np.full(columns, 2.0)
    weights[0] = 1.0
    if width % 2 == 0:
        weights[-1] = 1.0
    return weights


def _periodic_peaks(power: np.ndarray, fy: np.ndarray, fx: np.ndarray, total: float) -> list[dict[str, float]]:
    """Isolated spikes of the spectrum: candidates for repeating patterns (texture, dithering, grids)."""
    h, _ = power.shape
    reach = 4
    shifted = np.fft.fftshift(power, axes=0)
    # Columns left of fx = 0 follow from symmetry: P(-fx, fy) = P(fx, -fy).
    mirrored = np.fft.fftshift(power[(-np.arange(h)) % h][:, 1 : reach + 1], axes=0)[:, ::-1]
    padded = np.pad(np.hstack([mirrored, shifted]), ((reach, reach), (0, reach)), mode="constant")

    ys, xs = np.nonzero(shifted * 9.0 >= total * _PEAK_MIN_SHARE_PCT / 100.0)
    fy_shifted = np.fft.fftshift(fy)
    peaks: list[dict[str, float]] = []
    for y, x in sorted(zip(ys.tolist(), xs.tolist()), key=lambda p: -shifted[p]):
        radius = float(np.hypot(fy_shifted[y], fx[x]))
        if radius < _PEAK_MIN_FREQUENCY or (x == 0 and fy_shifted[y] < 0):
            continue
        area = padded[y : y + 2 * reach + 1, x : x + 2 * reach + 1]
        value = shifted[y, x]
        if value < area[reach - 1 : reach + 2, reach - 1 : reach + 2].max():
            continue
        ring = np.concatenate([area[0], area[-1], area[1:-1, 0], area[1:-1, -1]])
        if value < _PEAK_ISOLATION * ring.max():
            continue
        share = 100.0 * 2.0 * float(area[reach - 1 : reach + 2, reach - 1 : reach + 2].sum()) / total
        if share < _PEAK_MIN_SHARE_PCT:
            continue
        # Direction of the stripes, not of the wave vector: 0 = horizontal stripes, 90 = vertical.
        direction = (np.degrees(np.arctan2(fy_shifted[y], fx[x])) + 90.0) % 180.0
        peaks.append(
            {
                "period_px": round(1.0 / radius, 2),
                "stripe_direction_deg": round(float(direction), 1),
                "energy_share_pct": round(min(share, 100.0), 2),
            }
        )
        if len(peaks) == 5:
            break
    return peaks


def _grid_high_share(luma: np.ndarray, cols: int, rows: int) -> list[list[float | None]]:
    """High-band share of each cell's own spectrum; ``None`` for flat or tiny cells."""
    h, w = luma.shape
    ys = np.linspace(0, h, rows + 1).astype(int)
    xs = np.linspace(0, w, cols + 1).astype(int)
    grid: list[list[float | None]] = []
    for r in range(rows):
        row: list[float | None] = []
        for c in range(cols):
            cell = luma[ys[r] : ys[r + 1], xs[c] : xs[c + 1]]
            value = None
            if min(cell.shape) >= _MIN_CELL and float(cell.std()) >= _FLAT_STD:
                power, fy, fx = power_spectrum(cell)
                power = power * _plane_weights(cell.shape[1], power.shape[1])
                total = float(power.sum())
                if total > 0:
                    high = np.hypot(fy[:, None], fx[None, :]) >= HIGH_LIMIT
                    value = round(100.0 * float(power[high].sum()) / total, 2)
            row.append(value)
        grid.append(row)
    return grid


def measure_frequency(
    luma: np.ndarray,
    *,
    grid: tuple[int, int] = (3, 3),
    exclude_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Band energies, radial profile, roll-off, slope, periodic candidates and a per-cell map."""
    h, w = luma.shape
    if min(h, w) < _MIN_SIDE:
        return {"measurable": False, "reason": f"Image side below {_MIN_SIDE} px."}
    if exclude_mask is not None and exclude_mask.any():
        if exclude_mask.all():
            return {"measurable": False, "reason": "The whole image is excluded."}
        luma = np.where(exclude_mask, luma[~exclude_mask].mean(), luma).astype(np.float32)

    power, fy, fx = power_spectrum(luma)
    radius = np.hypot(fy[:, None], fx[None, :])
    weighted = power * _plane_weights(w, power.shape[1])
    total = float(weighted.sum())
    result: dict[str, Any] = {
        "measurable": total > 1e-12,
        "unit": "cycles per pixel",
        "band_limits": {"low_below": LOW_LIMIT, "high_from": HIGH_LIMIT},
        "ac_variance": round(total, 8),
        "analysis_size": [w, h],
    }
    if not result["measurable"]:
        result["reason"] = "Flat image: no spatial variation."
        return result

    bands = {
        "low": float(weighted[radius < LOW_LIMIT].sum()),
        "mid": float(weighted[(radius >= LOW_LIMIT) & (radius < HIGH_LIMIT)].sum()),
        "high": float(weighted[radius >= HIGH_LIMIT].sum()),
    }
    result["band_share_pct"] = {k: round(100.0 * v / total, 3) for k, v in bands.items()}
    result["band_power"] = {k: float(f"{v:.6g}") for k, v in bands.items()}

    bins = np.minimum((radius / RADIAL_MAX * RADIAL_BINS).astype(np.int64), RADIAL_BINS - 1).ravel()
    plane = _plane_weights(w, power.shape[1])
    counts = np.bincount(bins, weights=np.broadcast_to(plane, power.shape).ravel(), minlength=RADIAL_BINS)
    sums = np.bincount(bins, weights=weighted.ravel(), minlength=RADIAL_BINS)
    centers = (np.arange(RADIAL_BINS) + 0.5) * RADIAL_MAX / RADIAL_BINS
    profile = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    result["radial_profile"] = {
        "frequency": [round(float(f), 4) for f in centers],
        "mean_power": [float(f"{p:.6g}") for p in profile],
    }
    cumulative = np.cumsum(sums) / total
    upper = (np.arange(RADIAL_BINS) + 1) * RADIAL_MAX / RADIAL_BINS
    result["rolloff_95_cpp"] = round(float(upper[min(int(np.searchsorted(cumulative, 0.95)), RADIAL_BINS - 1)]), 3)

    fit = (centers >= 0.02) & (centers <= 0.45) & (profile > 0)
    result["spectral_slope"] = (
        round(float(np.polyfit(np.log10(centers[fit]), np.log10(profile[fit]), 1)[0]), 2) if fit.sum() >= 5 else None
    )
    result["periodic_candidates"] = _periodic_peaks(power, fy, fx, total)
    result["high_share_grid_pct"] = _grid_high_share(luma, *grid)
    return result


def compare_frequency(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Band power of B divided by A. Below 1 = B has less energy in that band."""
    if not (reference.get("measurable") and candidate.get("measurable")):
        return {"band_power_ratio": None, "comparison_note": "One of the images has nothing to measure."}
    ratios = {
        band: round(candidate["band_power"][band] / value, 4) if value > 1e-10 else None
        for band, value in reference["band_power"].items()
    }
    return {"band_power_ratio": ratios}
