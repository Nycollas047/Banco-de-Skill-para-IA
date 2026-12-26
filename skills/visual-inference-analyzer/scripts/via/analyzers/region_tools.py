"""Color-based region proposals and re-location of an annotated region in a second image.

A proposal is a connected area of similar color. It is not an object and has no meaning until the user
names it. Re-location is a template search by correlation; it follows shifts, not rotation or scale.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

_PROPOSAL_SIDE = 160
_CLUSTERS = 6
_MIN_AREA_PCT = 2.0
_SEARCH_WIDTH = 240
_REACH = 0.12
_SAMPLES = 1500
FOUND_CORRELATION = 0.6


def _kmeans(pixels: np.ndarray, k: int, rounds: int = 12) -> np.ndarray:
    """Deterministic k-means: centres start at evenly spaced brightness ranks."""
    order = np.argsort(pixels.sum(axis=1), kind="stable")
    centres = pixels[order[np.linspace(0, len(pixels) - 1, k).astype(int)]].copy()
    for _ in range(rounds):
        labels = ((pixels[:, None, :] - centres[None]) ** 2).sum(axis=2).argmin(axis=1)
        for index in range(k):
            members = pixels[labels == index]
            if len(members):
                centres[index] = members.mean(axis=0)
    return labels


def _components(labels: np.ndarray) -> np.ndarray:
    """4-connected components of equal labels (flood fill on a small image)."""
    h, w = labels.shape
    values, out = labels.ravel().tolist(), [-1] * (h * w)
    count = 0
    for start in range(h * w):
        if out[start] >= 0:
            continue
        stack, out[start] = [start], count
        while stack:
            at = stack.pop()
            y, x = divmod(at, w)
            for near, inside in ((at - 1, x > 0), (at + 1, x < w - 1), (at - w, y > 0), (at + w, y < h - 1)):
                if inside and out[near] < 0 and values[near] == values[start]:
                    out[near] = count
                    stack.append(near)
        count += 1
    return np.array(out).reshape(h, w)


def propose_regions(image: Image.Image, limit: int = 8) -> list[dict[str, Any]]:
    """The largest connected areas of similar color, as boolean masks at the proposal size."""
    scale = _PROPOSAL_SIDE / max(image.size)
    width, height = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    small = image.convert("RGB").resize((width, height), Image.Resampling.BOX)
    pixels = np.asarray(small, dtype=np.float32).reshape(-1, 3)
    distinct = len(np.unique(pixels, axis=0))
    labels = _kmeans(pixels, min(_CLUSTERS, max(1, distinct))).reshape(height, width)
    parts = _components(labels)
    sizes = np.bincount(parts.ravel())
    out = []
    for index in np.argsort(-sizes, kind="stable")[:limit]:
        area = 100.0 * float(sizes[index]) / parts.size
        if area < _MIN_AREA_PCT:
            break
        mask = parts == index
        ys, xs = np.nonzero(mask)
        out.append(
            {
                "mask": mask,
                "area_pct": round(area, 2),
                "box_pct": [round(100.0 * xs.min() / width, 1), round(100.0 * ys.min() / height, 1),
                            round(100.0 * (xs.max() + 1 - xs.min()) / width, 1),
                            round(100.0 * (ys.max() + 1 - ys.min()) / height, 1)],
                "mean_rgb": [round(float(v)) for v in np.asarray(small)[mask].mean(axis=0)],
            }
        )
    return out


def locate_region(reference_luma: np.ndarray, candidate_luma: np.ndarray, mask: np.ndarray) -> dict[str, Any] | None:
    """Where the content under ``mask`` in the reference appears in the candidate (same canvas size)."""
    h, w = reference_luma.shape
    width = min(w, _SEARCH_WIDTH)
    size = (width, max(1, round(h * width / w)))

    def shrink(array: np.ndarray) -> np.ndarray:
        return np.asarray(Image.fromarray(array.astype(np.float32)).resize(size, Image.Resampling.BOX))

    ref, cand = shrink(reference_luma), shrink(candidate_luma)
    ys, xs = np.nonzero(shrink(mask.astype(np.float32)) > 0.5)
    if ys.size < 32:
        return None
    step = max(1, ys.size // _SAMPLES)
    ys, xs = ys[::step], xs[::step]
    template = ref[ys, xs] - ref[ys, xs].mean()
    norm = float(np.sqrt((template * template).sum()))
    if norm / np.sqrt(ys.size) < 0.01:
        return None  # flat content cannot be located
    reach_x, reach_y = max(2, int(size[0] * _REACH)), max(2, int(size[1] * _REACH))
    best = (-2.0, 0, 0)
    for dy in range(-reach_y, reach_y + 1):
        for dx in range(-reach_x, reach_x + 1):
            yy, xx = ys + dy, xs + dx
            if yy.min() < 0 or xx.min() < 0 or yy.max() >= size[1] or xx.max() >= size[0]:
                continue
            values = cand[yy, xx]
            values = values - values.mean()
            denom = norm * float(np.sqrt((values * values).sum()))
            score = float((template * values).sum()) / denom if denom > 1e-9 else -2.0
            if score > best[0] + 1e-9:
                best = (score, dx, dy)
    if best[0] <= -2.0:
        return None
    found = best[0] >= FOUND_CORRELATION
    return {
        "found": bool(found),
        "correlation": round(best[0], 3),
        "shift_pct": [round(100.0 * best[1] / size[0], 2), round(100.0 * best[2] / size[1], 2)] if found else None,
    }
