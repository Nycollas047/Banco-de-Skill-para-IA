"""Similarity registration (scale, rotation, translation) of a candidate frame onto a reference.

A coarse search over rotation and scale, with translation from phase correlation, is refined by
Gauss-Newton on the image intensities. Matching uses local-contrast-normalized luminance, so a change
of lighting does not move the estimate. Perspective and object motion are not modelled.

Convention: reference pixel ``p`` corresponds to candidate pixel ``s * R(theta) * (p - c) + c + t``,
with ``c`` the image center. ``s > 1`` means the content is larger in the candidate. Image y grows
downwards, so a positive ``theta`` turns clockwise on screen.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

from via.analyzers import gaussian_blur
from via.analyzers.fidelity import _alignment_representation, _overlap_ncc, _phase_corr_candidates

SCALE_RANGE = (0.70, 1.40)
ROTATION_RANGE_DEG = 30.0
MIN_NCC = 0.50
MIN_OVERLAP_PCT = 50.0
_COARSE_SIDE = 128
_REFINE_SIDES = (128, 256, 640)
_MAX_SAMPLES = 60_000
_ITERATIONS = 40
_MIN_SIDE = 48
_CHUNK_ROWS = 256


def _sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear values of ``image`` (2D or HxWxC) at real coordinates, and which fall inside."""
    h, w = image.shape[:2]
    valid = (xs >= -0.01) & (xs <= w - 0.99) & (ys >= -0.01) & (ys <= h - 0.99)
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0 = np.minimum(xs.astype(np.int32), w - 2)
    y0 = np.minimum(ys.astype(np.int32), h - 2)
    fx, fy = (xs - x0).astype(np.float32), (ys - y0).astype(np.float32)
    if image.ndim == 3:
        fx, fy = fx[..., None], fy[..., None]
    top = image[y0, x0] * (1 - fx) + image[y0, x0 + 1] * fx
    bottom = image[y0 + 1, x0] * (1 - fx) + image[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy, valid


def _sample_cubic(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Catmull-Rom values: keeps more fine detail than bilinear, which matters for A/B metrics."""
    h, w = image.shape[:2]
    valid = (xs >= -0.01) & (xs <= w - 0.99) & (ys >= -0.01) & (ys <= h - 0.99)
    xs, ys = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
    x0, y0 = xs.astype(np.int32), ys.astype(np.int32)

    def weights(t: np.ndarray) -> tuple[np.ndarray, ...]:
        t2, t3 = t * t, t * t * t
        return (-t3 + 2 * t2 - t) / 2, (3 * t3 - 5 * t2 + 2) / 2, (-3 * t3 + 4 * t2 + t) / 2, (t3 - t2) / 2

    wx = weights((xs - x0).astype(np.float32))
    wy = weights((ys - y0).astype(np.float32))
    out = 0.0
    for j in range(4):
        row_index = np.clip(y0 + j - 1, 0, h - 1)
        row = 0.0
        for i in range(4):
            values = image[row_index, np.clip(x0 + i - 1, 0, w - 1)]
            row = row + values * (wx[i][..., None] if image.ndim == 3 else wx[i])
        out = out + row * (wy[j][..., None] if image.ndim == 3 else wy[j])
    return out, valid


def _source_coordinates(
    params: np.ndarray, size: tuple[int, int], xs: np.ndarray, ys: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate coordinates of reference pixels, for ``params = (a, b, tx, ty)``, a = s cos, b = s sin."""
    a, b, tx, ty = params
    cx, cy = (size[0] - 1) / 2.0, (size[1] - 1) / 2.0
    dx, dy = xs - cx, ys - cy
    return a * dx - b * dy + cx + tx, b * dx + a * dy + cy + ty


def warp_to_reference(image: np.ndarray, transform: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Resample a candidate (gray or RGB, same size as the reference) into reference coordinates."""
    h, w = image.shape[:2]
    params = _params(transform["scale"], transform["rotation_deg"], *transform["shift_xy"])
    source = image.astype(np.float32)
    out = np.empty(image.shape, dtype=image.dtype)
    valid = np.empty((h, w), dtype=bool)
    xs = np.arange(w, dtype=np.float32)[None, :]
    for top in range(0, h, _CHUNK_ROWS):
        ys = np.arange(top, min(top + _CHUNK_ROWS, h), dtype=np.float32)[:, None]
        sx, sy = _source_coordinates(params, (w, h), *np.broadcast_arrays(xs, ys))
        values, valid[top : top + ys.shape[0]] = _sample_cubic(source, sx, sy)
        if image.dtype == np.uint8:
            values = np.clip(np.rint(values), 0, 255)
        out[top : top + ys.shape[0]] = values
    return out, valid


def valid_rectangle(valid: np.ndarray) -> tuple[slice, slice]:
    """A large rectangle with only valid pixels, trimming the worst border until none is invalid."""
    top, bottom, left, right = 0, valid.shape[0], 0, valid.shape[1]
    while bottom - top > 1 and right - left > 1:
        area = valid[top:bottom, left:right]
        borders = [1 - area[0].mean(), 1 - area[-1].mean(), 1 - area[:, 0].mean(), 1 - area[:, -1].mean()]
        worst = int(np.argmax(borders))
        if borders[worst] == 0:
            break
        top, bottom = top + (worst == 0), bottom - (worst == 1)
        left, right = left + (worst == 2), right - (worst == 3)
    return slice(top, bottom), slice(left, right)


def _params(scale: float, rotation_deg: float, tx: float, ty: float) -> np.ndarray:
    theta = np.radians(rotation_deg)
    return np.array([scale * np.cos(theta), scale * np.sin(theta), tx, ty], dtype=np.float64)


def _proxy(luma: np.ndarray, side: int) -> tuple[np.ndarray, float, float]:
    """Downscaled matching representation and the x and y factors applied."""
    h, w = luma.shape
    factor = min(1.0, side / max(h, w))
    pw, ph = max(16, round(w * factor)), max(16, round(h * factor))
    if (pw, ph) != (w, h):
        image = Image.fromarray(luma.astype(np.float32), mode="F").resize((pw, ph), Image.Resampling.BOX)
        luma = np.asarray(image, dtype=np.float32)
    return _alignment_representation(luma), pw / w, ph / h


def _coarse_candidates(ref: np.ndarray, cand: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """NCC and parameters for a grid of rotations and scales, best first."""
    h, w = ref.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    steps = int(ROTATION_RANGE_DEG // 5)
    rotations = [5.0 * i for i in range(-steps, steps + 1)]
    scales = np.geomspace(*SCALE_RANGE, num=9).tolist() + [1.0]
    scored: list[tuple[float, np.ndarray]] = []
    for scale in scales:
        for rotation in rotations:
            params = _params(scale, rotation, 0.0, 0.0)
            warped, valid = _sample(cand, *_source_coordinates(params, (w, h), xs, ys))
            warped = np.where(valid, warped, np.float32(0.5))
            for dx, dy in _phase_corr_candidates(ref, warped, top_k=1, max_shift_frac=0.4):
                corr, overlap = _overlap_ncc(ref, warped, dx, dy)
                if overlap < MIN_OVERLAP_PCT:
                    continue
                a, b = params[:2]
                # W(p + d) matches ref(p), so the translation in candidate coordinates is A d.
                scored.append((float(corr), np.array([a, b, a * dx - b * dy, b * dx + a * dy])))
    scored.sort(key=lambda item: -item[0])
    return scored


def _refine(ref: np.ndarray, cand: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Gauss-Newton on zero-mean unit-variance intensities. Returns params, NCC and overlap %."""
    h, w = ref.shape
    ref_s, cand_s = gaussian_blur(ref, 1.0), gaussian_blur(cand, 1.0)
    grad_y, grad_x = np.gradient(cand_s)
    stride = max(1, int(np.ceil(np.sqrt(h * w / _MAX_SAMPLES))))
    ys, xs = np.mgrid[1 : h - 1 : stride, 1 : w - 1 : stride].astype(np.float64)
    ref_values = ref_s[1 : h - 1 : stride, 1 : w - 1 : stride].astype(np.float64)
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    total = ref_values.size

    def evaluate(p: np.ndarray):
        sx, sy = _source_coordinates(p, (w, h), xs, ys)
        warped, valid = _sample(cand_s, sx, sy)
        count = int(valid.sum())
        if count < 64:
            return -1.0, 0.0, None
        values = warped[valid].astype(np.float64)
        target = ref_values[valid]
        std_w, std_r = values.std(), target.std()
        if std_w < 1e-6 or std_r < 1e-6:
            return -1.0, 0.0, None
        values = (values - values.mean()) / std_w
        target = (target - target.mean()) / std_r
        state = (sx[valid], sy[valid], valid, values, target, std_w)
        return float(np.mean(values * target)), 100.0 * count / total, state

    ncc, overlap, state = evaluate(params)
    damping = 1e-3
    for _ in range(_ITERATIONS):
        if state is None:
            break
        sx, sy, valid, values, target, std_w = state
        gx = _sample(grad_x, sx, sy)[0].astype(np.float64) / std_w
        gy = _sample(grad_y, sx, sy)[0].astype(np.float64) / std_w
        dx, dy = xs[valid] - cx, ys[valid] - cy
        jacobian = np.stack([gx * dx + gy * dy, gy * dx - gx * dy, gx, gy], axis=1)
        hessian = jacobian.T @ jacobian
        hessian[np.diag_indices(4)] *= 1.0 + damping
        try:
            step = np.linalg.solve(hessian, jacobian.T @ (target - values))
        except np.linalg.LinAlgError:
            break
        trial_ncc, trial_overlap, trial_state = evaluate(params + step)
        if trial_state is None or trial_ncc <= ncc:
            damping *= 10.0
            if damping > 1e3:
                break
            continue
        params, ncc, overlap, state = params + step, trial_ncc, trial_overlap, trial_state
        damping = max(damping / 10.0, 1e-6)
        if np.abs(step[:2]).max() < 1e-5 and np.abs(step[2:]).max() < 5e-3:
            break
    return params, ncc, overlap


def _describe(params: np.ndarray) -> tuple[float, float]:
    a, b = params[:2]
    return float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)))


def estimate_similarity(ref_luma: np.ndarray, cand_luma: np.ndarray) -> dict[str, Any]:
    """Scale, rotation and translation that bring the candidate onto the reference, or why not.

    ``succeeded`` false means no transform should be applied. Success is not proof that both frames
    show the same scene: the pair still goes through the comparability check after warping.
    """
    result: dict[str, Any] = {
        "model": "similarity",
        "succeeded": False,
        "identity": False,
        "scale": None,
        "rotation_deg": None,
        "shift_xy": None,
        "ncc": None,
        "ncc_without_transform": None,
        "overlap_pct": None,
        "search_range": {"scale": list(SCALE_RANGE), "rotation_deg": ROTATION_RANGE_DEG},
        "method": "coarse rotation/scale search + phase correlation + Gauss-Newton on local contrast",
        "reason": None,
    }
    if ref_luma.shape != cand_luma.shape or min(ref_luma.shape) < _MIN_SIDE:
        result["reason"] = f"Frames must have the same size and be at least {_MIN_SIDE} px on each side."
        return result
    if ref_luma.std() < 0.01 or cand_luma.std() < 0.01:
        result["reason"] = "A frame is nearly flat: nothing to match."
        return result

    ref_c, kx, ky = _proxy(ref_luma, _COARSE_SIDE)
    cand_c = _proxy(cand_luma, _COARSE_SIDE)[0]
    coarse = _coarse_candidates(gaussian_blur(ref_c, 1.0), gaussian_blur(cand_c, 1.0))
    seeds = [np.array([1.0, 0.0, 0.0, 0.0])] + [params for _, params in coarse[:4]]

    # Keep translations in full-resolution pixels between pyramid levels.
    seeds = [np.array([p[0], p[1], p[2] / kx, p[3] / ky]) for p in seeds]
    best = (-2.0, seeds[0], 0.0)
    done: set[int] = set()
    for side in _REFINE_SIDES:
        ref_l, kx, ky = _proxy(ref_luma, side)
        if ref_l.shape[1] in done:
            continue
        done.add(ref_l.shape[1])
        cand_l = _proxy(cand_luma, side)[0]
        refined = []
        for params in seeds:
            scaled = np.array([params[0], params[1], params[2] * kx, params[3] * ky])
            out, ncc, overlap = _refine(ref_l, cand_l, scaled)
            refined.append((ncc, np.array([out[0], out[1], out[2] / kx, out[3] / ky]), overlap))
        refined.sort(key=lambda item: -item[0])
        best = refined[0]
        seeds = [best[1]]

    ncc, params, overlap = best
    scale, rotation = _describe(params)
    plain = float(_overlap_ncc(_alignment_representation(ref_luma), _alignment_representation(cand_luma), 0, 0)[0])
    result.update(
        ncc=round(ncc, 4), ncc_without_transform=round(plain, 4), overlap_pct=round(overlap, 2),
    )
    margin = 1.005
    if ncc < MIN_NCC:
        result["reason"] = f"Best correlation {ncc:.2f} is below {MIN_NCC}: the frames do not match."
        return result
    if not (SCALE_RANGE[0] / margin <= scale <= SCALE_RANGE[1] * margin and abs(rotation) <= ROTATION_RANGE_DEG + 0.5):
        result["reason"] = f"Best match (scale {scale:.3f}, rotation {rotation:.1f} deg) is outside the search range."
        return result
    if overlap < MIN_OVERLAP_PCT:
        result["reason"] = f"Overlap {overlap:.0f}% is below {MIN_OVERLAP_PCT:.0f}%."
        return result

    result.update(
        succeeded=True,
        scale=round(scale, 5),
        rotation_deg=round(rotation, 3),
        shift_xy=[round(float(params[2]), 3), round(float(params[3]), 3)],
    )
    if abs(scale - 1.0) < 0.002 and abs(rotation) < 0.05 and np.abs(params[2:]).max() < 0.5:
        result.update(identity=True, scale=1.0, rotation_deg=0.0, shift_xy=[0.0, 0.0])
    return result
