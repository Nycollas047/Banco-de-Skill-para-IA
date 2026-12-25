"""Sparse pyramidal Lucas-Kanade on a regular grid, vectorised over all points (NumPy only)."""

from __future__ import annotations

import numpy as np
from PIL import Image

from via.analyzers.registration import _sample

GRID_STEP = 16
_HALF = 5
_LEVELS = 3
_ITERATIONS = 6
_MIN_EIGEN = 1e-4
_MAX_ROUND_TRIP_PX = 0.5


def grid_points(width: int, height: int, step: int = GRID_STEP) -> tuple[np.ndarray, tuple[int, int]]:
    """``(N, 2)`` x,y positions and the ``(rows, cols)`` of the grid."""
    xs = np.arange(step // 2, width, step, dtype=np.float32)
    ys = np.arange(step // 2, height, step, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    return np.stack([gx.ravel(), gy.ravel()], axis=1), (len(ys), len(xs))


def pyramid(luma: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(image, d/dx, d/dy)`` per level, finest first."""
    levels = []
    image = luma.astype(np.float32, copy=False)
    for level in range(_LEVELS):
        if level:
            h, w = image.shape
            if min(h, w) < 32:
                break
            resized = Image.fromarray(image, mode="F").resize((w // 2, h // 2), Image.Resampling.BOX)
            image = np.asarray(resized, dtype=np.float32)
        dy, dx = np.gradient(image)
        levels.append((image, dx, dy))
    return levels


def _track_once(pyr_a: list, pyr_b: list, points: np.ndarray, initial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.arange(-_HALF, _HALF + 1, dtype=np.float32)
    ox, oy = (o.ravel() for o in np.meshgrid(offsets, offsets))
    flow = np.broadcast_to(initial, points.shape).astype(np.float32) / 2 ** (len(pyr_a) - 1)
    textured = np.ones(len(points), dtype=bool)
    for level in range(len(pyr_a) - 1, -1, -1):
        image_a, grad_x, grad_y = pyr_a[level]
        image_b = pyr_b[level][0]
        if level < len(pyr_a) - 1:
            flow = flow * 2.0
        px = (points[:, :1] + 0.5) / 2**level - 0.5 + ox
        py = (points[:, 1:] + 0.5) / 2**level - 0.5 + oy
        values = _sample(image_a, px, py)[0]
        gx, gy = _sample(grad_x, px, py)[0], _sample(grad_y, px, py)[0]
        gx = gx - gx.mean(axis=1, keepdims=True)
        gy = gy - gy.mean(axis=1, keepdims=True)
        a, b, c = (gx * gx).sum(axis=1), (gx * gy).sum(axis=1), (gy * gy).sum(axis=1)
        det = a * c - b * b
        smallest = ((a + c) - np.sqrt((a - c) ** 2 + 4 * b * b)) / 2 / ox.size
        solvable = (smallest > _MIN_EIGEN) & (det > 1e-12)
        if level == 0:
            textured = solvable
        active = np.flatnonzero(solvable)
        for _ in range(_ITERATIONS):
            if active.size == 0:
                break
            moved = _sample(image_b, px[active] + flow[active, :1], py[active] + flow[active, 1:])[0]
            error = values[active] - moved
            # Ignore a uniform brightness change inside the window (exposure), which is not motion.
            error -= error.mean(axis=1, keepdims=True)
            ex, ey = (error * gx[active]).sum(axis=1), (error * gy[active]).sum(axis=1)
            step = np.stack(
                [(c[active] * ex - b[active] * ey) / det[active], (a[active] * ey - b[active] * ex) / det[active]],
                axis=1,
            )
            flow[active] += np.clip(step, -2.0, 2.0)
            active = active[np.abs(step).max(axis=1) > 0.03]
    return flow, textured


def track(
    pyr_a: list, pyr_b: list, points: np.ndarray, initial: tuple[float, float] = (0.0, 0.0)
) -> tuple[np.ndarray, np.ndarray]:
    """Flow of each point from A to B and whether it is trustworthy.

    A point is trusted when its window has texture and tracking it back from B returns to where it started.
    """
    start = np.asarray(initial, dtype=np.float32)
    forward, textured = _track_once(pyr_a, pyr_b, points, start)
    backward, _ = _track_once(pyr_b, pyr_a, points + forward, -start)
    height, width = pyr_a[0][0].shape
    landed = points + forward
    inside = (
        (landed[:, 0] >= 0) & (landed[:, 0] <= width - 1) & (landed[:, 1] >= 0) & (landed[:, 1] <= height - 1)
    )
    ok = textured & inside & (np.linalg.norm(forward + backward, axis=1) < _MAX_ROUND_TRIP_PX)
    return forward, ok


def fit_global(points: np.ndarray, flow: np.ndarray, size: tuple[int, int]) -> np.ndarray | None:
    """Robust similarity ``(a, b, tx, ty)`` explaining most of the flow, about the image center."""
    if len(points) < 8:
        return None
    center = np.array([(size[0] - 1) / 2.0, (size[1] - 1) / 2.0])
    source = points - center
    target = points + flow - center
    zeros, ones = np.zeros(len(points)), np.ones(len(points))
    rows_x = np.stack([source[:, 0], -source[:, 1], ones, zeros], axis=1)
    rows_y = np.stack([source[:, 1], source[:, 0], zeros, ones], axis=1)
    matrix = np.concatenate([rows_x, rows_y])
    values = np.concatenate([target[:, 0], target[:, 1]])

    # Start from the median motion, so a large moving object does not drag the first fit.
    median = np.median(flow, axis=0)
    params = np.array([1.0, 0.0, median[0], median[1]])
    for _ in range(5):
        residual = (matrix @ params - values).reshape(2, -1)
        distance = np.hypot(residual[0], residual[1])
        keep = distance <= max(0.5, 2.0 * float(np.median(distance)))
        if keep.sum() < 8:
            break
        rows = np.concatenate([keep, keep])
        params = np.linalg.lstsq(matrix[rows], values[rows], rcond=None)[0]
    return params


def global_flow(params: np.ndarray, points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    a, b, tx, ty = params
    center = np.array([(size[0] - 1) / 2.0, (size[1] - 1) / 2.0], dtype=np.float32)
    x, y = (points - center).T
    moved = np.stack([a * x - b * y + tx, b * x + a * y + ty], axis=1)
    return (moved - (points - center)).astype(np.float32)


def dense_flow(
    points: np.ndarray,
    shape: tuple[int, int],
    flow: np.ndarray,
    ok: np.ndarray,
    params: np.ndarray | None,
    size: tuple[int, int],
) -> np.ndarray:
    """``(H, W, 2)`` field: tracked grid values, median filtered, the global model where tracking failed."""
    fallback = global_flow(params, points, size) if params is not None else np.zeros_like(flow)
    grid = np.where(ok[:, None], flow, fallback).reshape(*shape, 2).astype(np.float32)
    padded = np.pad(grid, ((1, 1), (1, 1), (0, 0)), mode="edge")
    stacked = np.stack([padded[dy : dy + shape[0], dx : dx + shape[1]] for dy in range(3) for dx in range(3)])
    smooth = np.median(stacked, axis=0).astype(np.float32)
    channels = [
        np.asarray(Image.fromarray(smooth[..., i], mode="F").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
        for i in range(2)
    ]
    return np.stack(channels, axis=-1)
