"""Low-allocation pure-NumPy signal processing primitives for Visual Inference Analyzer."""

from __future__ import annotations

import numpy as np


# Rows handled at a time: a band and its scratch buffer stay in the CPU cache, unlike a whole frame.
BLUR_BAND_ROWS = 32


def gaussian_blur_1d(arr: np.ndarray, sigma: float, axis: int) -> np.ndarray:
    """Separable 1D Gaussian blur using symmetric tap folding, one band of rows at a time.

    Cuts multiplications in half and avoids per-tap full-frame temporary allocations.
    """
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=True)

    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / np.float32(2.0 * sigma * sigma))
    kernel /= kernel.sum()

    h, w = arr.shape
    pad_width = ((radius, radius), (0, 0)) if axis == 0 else ((0, 0), (radius, radius))
    padded = np.pad(arr, pad_width, mode="edge")

    out = np.empty((h, w), dtype=np.float32)
    scratch = np.empty((min(BLUR_BAND_ROWS, h), w), dtype=np.float32)

    for top in range(0, h, BLUR_BAND_ROWS):
        band = out[top : top + BLUR_BAND_ROWS]
        rows = band.shape[0]
        tmp = scratch[:rows]

        # Center tap directly from input
        np.multiply(arr[top : top + rows], kernel[radius], out=band)

        # Fold symmetric tap pairs (r - k, r + k)
        for k in range(1, radius + 1):
            if axis == 0:
                before = padded[top + radius - k : top + radius - k + rows, :]
                after = padded[top + radius + k : top + radius + k + rows, :]
            else:
                before = padded[top : top + rows, radius - k : radius - k + w]
                after = padded[top : top + rows, radius + k : radius + k + w]
            np.add(before, after, out=tmp)
            tmp *= kernel[radius + k]
            band += tmp

    return out


def gaussian_blur(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur in float32 with minimal temporary allocations."""
    v = gaussian_blur_1d(arr, sigma, axis=0)
    return gaussian_blur_1d(v, sigma, axis=1)


def sobel_gradients(
    luma: np.ndarray,
    *,
    return_mag: bool = True,
    scale: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Separable Sobel gradient operator in float32.

    Scaling note:
    - Default ``scale=0.25`` normalizes by the [1, 2, 1] smoothing weight sum (4),
      returning ``2 * df/dx`` on a unit ramp. This preserves v1.2/v2.0 calibrated
      thresholds (tracker_mask, Harris thresholds, and HF/gradient ratios).
    - Pass ``scale=0.125`` for exact central-difference normalization (``1 * df/dx``).
    - Pass ``return_mag=False`` when gradient magnitude is unused (e.g., Harris corners)
      to skip ``sqrt(gx^2 + gy^2)`` allocation and compute.
    """
    h, w = luma.shape
    s = np.float32(scale)
    tmp = np.empty((h, w), dtype=np.float32)

    # Vertical smoothing [1, 2, 1] -> horizontal diff [-1, 0, 1] for gx
    np.multiply(luma, np.float32(2.0), out=tmp)
    if h > 1:
        tmp[1:, :] += luma[:-1, :]
        tmp[0, :] += luma[0, :]
        tmp[:-1, :] += luma[1:, :]
        tmp[-1, :] += luma[-1, :]
    else:
        tmp *= np.float32(2.0)

    gx = np.empty((h, w), dtype=np.float32)
    if w > 2:
        np.subtract(tmp[:, 2:], tmp[:, :-2], out=gx[:, 1:-1])
        np.subtract(tmp[:, 1], tmp[:, 0], out=gx[:, 0])
        np.subtract(tmp[:, -1], tmp[:, -2], out=gx[:, -1])
    elif w == 2:
        np.subtract(tmp[:, 1], tmp[:, 0], out=gx[:, 0])
        gx[:, 1] = gx[:, 0]
    else:
        gx.fill(0.0)
    gx *= s

    # Horizontal smoothing [1, 2, 1] -> vertical diff [-1, 0, 1] for gy
    np.multiply(luma, np.float32(2.0), out=tmp)
    if w > 1:
        tmp[:, 1:] += luma[:, :-1]
        tmp[:, 0] += luma[:, 0]
        tmp[:, :-1] += luma[:, 1:]
        tmp[:, -1] += luma[:, -1]
    else:
        tmp *= np.float32(2.0)

    gy = np.empty((h, w), dtype=np.float32)
    if h > 2:
        np.subtract(tmp[2:, :], tmp[:-2, :], out=gy[1:-1, :])
        np.subtract(tmp[1, :], tmp[0, :], out=gy[0, :])
        np.subtract(tmp[-1, :], tmp[-2, :], out=gy[-1, :])
    elif h == 2:
        np.subtract(tmp[1, :], tmp[0, :], out=gy[0, :])
        gy[1, :] = gy[0, :]
    else:
        gy.fill(0.0)
    gy *= s

    if not return_mag:
        return gx, gy, None

    mag = np.empty((h, w), dtype=np.float32)
    np.multiply(gx, gx, out=mag)
    np.multiply(gy, gy, out=tmp)
    mag += tmp
    np.sqrt(mag, out=mag)
    return gx, gy, mag


def laplacian_response(luma: np.ndarray) -> np.ndarray:
    """Zero-pad-copy 4-neighbor Laplacian with edge boundary replication."""
    h, w = luma.shape
    out = np.empty((h, w), dtype=np.float32)
    np.multiply(luma, np.float32(-4.0), out=out)

    # Top neighbor
    if h > 1:
        out[1:, :] += luma[:-1, :]
        out[0, :] += luma[0, :]
        out[:-1, :] += luma[1:, :]
        out[-1, :] += luma[-1, :]
    else:
        out += luma
        out += luma

    # Left & right neighbors
    if w > 1:
        out[:, 1:] += luma[:, :-1]
        out[:, 0] += luma[:, 0]
        out[:, :-1] += luma[:, 1:]
        out[:, -1] += luma[:, -1]
    else:
        out += luma
        out += luma

    return out


def _max_1d_r1_h(arr: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, arr)
    if arr.shape[1] > 1:
        np.maximum(out[:, 1:], arr[:, :-1], out=out[:, 1:])
        np.maximum(out[:, :-1], arr[:, 1:], out=out[:, :-1])


def _max_1d_r1_v(arr: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, arr)
    if arr.shape[0] > 1:
        np.maximum(out[1:, :], arr[:-1, :], out=out[1:, :])
        np.maximum(out[:-1, :], arr[1:, :], out=out[:-1, :])


def _min_1d_r1_h(arr: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, arr)
    if arr.shape[1] > 1:
        np.minimum(out[:, 1:], arr[:, :-1], out=out[:, 1:])
        np.minimum(out[:, :-1], arr[:, 1:], out=out[:, :-1])


def _min_1d_r1_v(arr: np.ndarray, out: np.ndarray) -> None:
    np.copyto(out, arr)
    if arr.shape[0] > 1:
        np.minimum(out[1:, :], arr[:-1, :], out=out[1:, :])
        np.minimum(out[:-1, :], arr[1:, :], out=out[:-1, :])


def local_max_5x5(arr: np.ndarray) -> np.ndarray:
    """Separable 5x5 local maximum (8 passes instead of 24, zero padding copies)."""
    buf1 = np.empty_like(arr)
    buf2 = np.empty_like(arr)
    # Two cascaded 3-tap horizontal passes == exact 5-tap horizontal max
    _max_1d_r1_h(arr, buf1)
    _max_1d_r1_h(buf1, buf2)
    # Two cascaded 3-tap vertical passes == exact 5-tap vertical max
    _max_1d_r1_v(buf2, buf1)
    _max_1d_r1_v(buf1, buf2)
    return buf2


def local_min_max_3x3(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Separable 3x3 local minimum and maximum (4 passes each instead of 8, zero padding)."""
    tmp = np.empty_like(arr)
    lmin = np.empty_like(arr)
    lmax = np.empty_like(arr)

    _min_1d_r1_h(arr, tmp)
    _min_1d_r1_v(tmp, lmin)

    _max_1d_r1_h(arr, tmp)
    _max_1d_r1_v(tmp, lmax)
    return lmin, lmax


def dilate_3x3(mask: np.ndarray) -> np.ndarray:
    """Separable 3x3 binary dilation (4 passes, zero padding copy)."""
    m = mask.astype(np.bool_, copy=False)
    h_dil = m.copy()
    if m.shape[1] > 1:
        h_dil[:, 1:] |= m[:, :-1]
        h_dil[:, :-1] |= m[:, 1:]
    v_dil = h_dil.copy()
    if m.shape[0] > 1:
        v_dil[1:, :] |= h_dil[:-1, :]
        v_dil[:-1, :] |= h_dil[1:, :]
    return v_dil


_LAZY_SUBMODULE_EXPORTS: dict[str, tuple[str, str]] = {
    "analyze_color": ("via.analyzers.color", "analyze_color"),
    "analyze_fps_csv": ("via.analyzers.fps", "analyze_fps_csv"),
    "analyze_hdr": ("via.analyzers.hdr", "analyze_hdr"),
    "evaluate_multiscene": ("via.analyzers.multiscene", "evaluate_multiscene"),
    "load_targets_json": ("via.analyzers.multiscene", "load_targets_json"),
    "analyze_radiograph_reference": ("via.analyzers.radiology", "analyze_radiograph_reference"),
    "MANDATORY_DISCLAIMER": ("via.analyzers.radiology", "MANDATORY_DISCLAIMER"),
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULE_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_SUBMODULE_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MANDATORY_DISCLAIMER",
    "analyze_color",
    "analyze_fps_csv",
    "analyze_hdr",
    "analyze_radiograph_reference",
    "dilate_3x3",
    "evaluate_multiscene",
    "gaussian_blur",
    "gaussian_blur_1d",
    "laplacian_response",
    "load_targets_json",
    "local_max_5x5",
    "local_min_max_3x3",
    "sobel_gradients",
]
