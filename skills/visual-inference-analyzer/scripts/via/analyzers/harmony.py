"""Hue families of a frame in OKLCH, by dark, middle and bright areas.

Hue is read with its strength: a gray pixel has no say. These are colors of pixels, so object, light and
grading are mixed. OKLab is Björn Ottosson's published color space; the matrices below are his constants.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers.look import TONES, canvas

_BINS = 72
_WINDOW = 30.0  # a family is what lies within 30 degrees of its centre
_GRAY = 0.012  # mean chroma below this: too gray to talk about hue
LUMA = np.array([0.2126, 0.7152, 0.0722])
_TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
_FROM_LAB, _FROM_LMS = np.linalg.inv(_TO_LAB), np.linalg.inv(_TO_LMS)


def to_linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((np.maximum(rgb, 0.0) + 0.055) / 1.055) ** 2.4)


def to_encoded(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)


def linear_to_lch(linear: np.ndarray) -> np.ndarray:
    lab = np.cbrt(linear @ _TO_LMS.T) @ _TO_LAB.T
    hue = np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0
    return np.stack([lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), hue], axis=-1)


def lch_to_linear(lightness: float, chroma: float, hue: float) -> np.ndarray:
    """Linear sRGB of the color, with chroma lowered until it fits the screen gamut."""
    angle = np.radians(hue)
    for scale in np.linspace(1.0, 0.0, 41):
        lab = np.array([lightness, scale * chroma * np.cos(angle), scale * chroma * np.sin(angle)])
        linear = _FROM_LMS @ (_FROM_LAB @ lab) ** 3
        if linear.min() >= -1e-4 and linear.max() <= 1.0001:
            break
    return np.clip(linear, 0.0, 1.0)


def hue_gap(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _family(hue: np.ndarray, weight: np.ndarray) -> tuple[float, float] | None:
    """Centre and weight share of the strongest 60 degree window."""
    total = float(weight.sum())
    if total <= 0:
        return None
    hist = np.bincount((hue / 360.0 * _BINS).astype(int) % _BINS, weight, _BINS)
    half = int(_WINDOW / 360.0 * _BINS)
    window = sum(np.roll(hist, s) for s in range(-half, half + 1))
    # One even color fills several windows alike: prefer the one it sits in the middle of, not at the rim.
    middle = sum((half + 1 - abs(s)) * np.roll(hist, s) for s in range(-half, half + 1))
    centre = (int((window + 1e-6 * middle).argmax()) + 0.5) * 360.0 / _BINS
    near = np.abs((hue - centre + 180.0) % 360.0 - 180.0) <= _WINDOW
    angle = np.radians(hue[near])
    mean = np.degrees(np.arctan2((weight[near] * np.sin(angle)).sum(), (weight[near] * np.cos(angle)).sum())) % 360.0
    return float(mean), float(weight[near].sum()) / total


def families(hue: np.ndarray, weight: np.ndarray, limit: int = 3) -> list[dict[str, float]]:
    total, out = float(weight.sum()), []
    left = weight.astype(np.float64).copy()
    while len(out) < limit and left.sum() > 0.05 * max(total, 1e-9):
        found = _family(hue, left)
        if found is None:
            break
        centre = found[0]
        near = np.abs((hue - centre + 180.0) % 360.0 - 180.0) <= _WINDOW
        share = float(left[near].sum()) / total
        if share < 0.05:
            break
        out.append({"hue": round(centre, 1), "share_pct": round(100.0 * share, 1)})
        left[near] = 0.0
    return out


def family_share(measured: dict[str, Any], hue: float) -> float:
    """Percent of the color weight within 30 degrees of ``hue``."""
    hist, step = np.asarray(measured["hue_histogram"]), 360.0 / _BINS
    centres = (np.arange(_BINS) + 0.5) * step
    return float(hist[np.abs((centres - hue + 180.0) % 360.0 - 180.0) <= _WINDOW].sum())


def tone_weights(lightness: np.ndarray, valid: np.ndarray) -> list[np.ndarray]:
    """Soft dark, middle and bright weights that add up to one."""
    low, mid, high = (float(v) for v in np.percentile(lightness[valid], (16.7, 50.0, 83.3)))
    down = np.clip((mid - lightness) / max(mid - low, 0.01), 0.0, 1.0)
    up = np.clip((lightness - mid) / max(high - mid, 0.01), 0.0, 1.0)
    return [down, 1.0 - down - up, up]


def accent_mask(lch: np.ndarray, valid: np.ndarray, found: list[dict[str, float]]) -> np.ndarray:
    """0..1 where strong color sits opposite to the main family: fire, lamps, magic. It must survive a tint."""
    chroma, hue = lch[..., 1], lch[..., 2]
    if not found or float(chroma[valid].mean()) < _GRAY:
        return np.zeros(valid.shape)
    gap = np.abs((hue - found[0]["hue"] + 180.0) % 360.0 - 180.0)
    floor = max(0.03, float(chroma[valid].mean()))
    mask = np.clip((gap - 75.0) / 20.0, 0.0, 1.0) * np.clip((chroma - 0.7 * floor) / (0.6 * floor), 0.0, 1.0)
    # Half the color is a second theme of the scene, not an accent.
    return mask if float((chroma * mask)[valid].sum()) < 0.4 * float(chroma[valid].sum()) else np.zeros(valid.shape)


def measure_harmony(rgb: np.ndarray, *, exclude_mask: np.ndarray | None = None, keep_accent: bool = False) -> dict[str, Any]:
    prepared = canvas(rgb, exclude_mask)
    if prepared is None:
        return {"measurable": False, "reason": "too small, or too little left outside the excluded areas"}
    small, valid = prepared
    linear = to_linear(small.astype(np.float64))
    lch = linear_to_lch(linear)
    light, chroma, hue = (lch[..., i] for i in range(3))
    pixels = chroma[valid], hue[valid]
    found = families(pixels[1], pixels[0])
    mean = float(pixels[0].mean())
    hist = np.bincount((pixels[1] / 360.0 * _BINS).astype(int) % _BINS, pixels[0], _BINS)
    # With ``keep_accent`` the areas are read without the accent, which a new tint will leave alone.
    accent = accent_mask(lch, valid, found) if keep_accent else np.zeros(valid.shape)
    tones = {}
    for name, weight in zip(TONES, tone_weights(light, valid)):
        share = np.where(valid, weight * (1.0 - accent), 0.0) + 1e-9 * valid
        color = (linear * share[..., None]).sum(axis=(0, 1)) / share.sum()
        family = _family(hue.ravel(), (chroma * share).ravel())
        tones[name] = {
            "lightness": round(float((light * share).sum() / share.sum()), 4),
            "chroma": round(float((chroma * share).sum() / share.sum()), 4),
            "hue": None if family is None else round(family[0], 1),
            "mean_linear": [round(float(v), 6) for v in color],
        }
    luma = small @ LUMA
    result = {
        "measurable": True,
        "chroma_mean": round(mean, 4),
        "families": found if mean >= _GRAY else [],
        "scheme": _scheme(found, mean),
        "tones": tones,
        "accent_area_pct": round(100.0 * float(accent[valid].mean()), 2),
        "crushed_pct": round(100.0 * float((luma[valid] < 0.03).mean()), 2),
        "hue_histogram": [round(float(v), 3) for v in 100.0 * hist / max(hist.sum(), 1e-9)],
    }
    return result


def _scheme(found: list[dict[str, float]], chroma: float) -> str:
    if chroma < _GRAY or not found:
        return "gray"
    if len(found) == 1 or found[1]["share_pct"] < 10:
        return "one_family"
    gap = hue_gap(found[0]["hue"], found[1]["hue"])
    return "analogous" if gap <= 75 else "wide" if gap < 120 else "opposed"


def hue_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Mean degrees that color weight must travel round the wheel to turn one distribution into the other."""
    gap = np.cumsum((np.asarray(a["hue_histogram"]) - np.asarray(b["hue_histogram"])) / 100.0)
    return round(float(np.abs(gap - np.median(gap)).sum() * 360.0 / _BINS), 1)
