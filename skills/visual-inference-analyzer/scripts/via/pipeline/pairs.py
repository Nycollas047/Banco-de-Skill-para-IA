"""The candidate as seen from the reference: registration, shift and the comparability verdict."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from via.core import to_luma
from via.pipeline.context import ImageContext


@dataclass
class AlignedPair:
    """Reference and resampled candidate, cropped to the rectangle where the candidate has pixels."""

    ref_rgb: np.ndarray
    ref_luma: np.ndarray
    cand_rgb: np.ndarray
    cand_luma: np.ndarray
    excluded: np.ndarray | None
    area: tuple[slice, slice]
    full_cand_rgb: np.ndarray
    full_valid: np.ndarray


def masked_pair(ctx: ImageContext) -> tuple[np.ndarray, np.ndarray]:
    """Reference and candidate luma with excluded areas flattened to the same gray."""
    pair_ref, pair_cand = ctx.reference.luma, ctx.cache.luma_f32
    assert pair_ref is not None
    mask = ctx.exclude_mask
    if mask is not None and mask.shape == pair_ref.shape == pair_cand.shape:
        pair_ref, pair_cand = pair_ref.copy(), pair_cand.copy()
        pair_ref[mask] = 0.5
        pair_cand[mask] = 0.5
    return pair_ref, pair_cand


def pair_verdict(ctx: ImageContext) -> dict[str, Any]:
    """Comparability of this pair: the one fidelity reported, or computed here once."""
    reported = (ctx.metrics.get("pixel_diff_vs_ref") or {}).get("comparability")
    if reported is not None:
        return reported
    if ctx.verdict is None:
        from via.analyzers.comparability import assess_comparability

        alignment = None
        if ctx.pair is not None:
            images = (ctx.pair.ref_luma, ctx.pair.cand_luma)
            if ctx.pair.excluded is not None:
                images = tuple(np.where(ctx.pair.excluded, np.float32(0.5), image) for image in images)
        else:
            images = masked_pair(ctx)
            if ctx.options.args.auto_align:
                from via.analyzers.fidelity import align_images_auto

                alignment = align_images_auto(ctx.reference.luma, ctx.cache.luma_f32)["alignment"]
        ctx.verdict = assess_comparability(*images, alignment)
    return ctx.verdict


def in_reference_frame(ctx: ImageContext) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate RGB, luma and valid pixels on the reference canvas (registered or shifted if asked)."""
    height, width = ctx.arr.shape[:2]
    if ctx.pair is not None:
        rgb, valid = ctx.pair.full_cand_rgb, ctx.pair.full_valid.copy()
        luma = to_luma(rgb)
    else:
        rgb, luma = ctx.arr, ctx.cache.luma_f32
        valid = np.ones((height, width), dtype=bool)
        dx, dy = pair_verdict(ctx)["applied_shift_xy"] if ctx.options.args.auto_align else (0, 0)
        if dx or dy:
            rgb, luma = np.roll(rgb, (-dy, -dx), axis=(0, 1)), np.roll(luma, (-dy, -dx), axis=(0, 1))
            valid[:] = False
            valid[max(0, -dy) : min(height, height - dy), max(0, -dx) : min(width, width - dx)] = True
    return rgb, luma, valid


def run_registration(ctx: ImageContext) -> None:
    """Keep the first image as reference; estimate and apply a similarity transform to later ones."""
    reference = ctx.reference
    if ctx.index == 0:
        reference.arr = ctx.arr.copy()
        reference.luma = ctx.cache.luma_f32.copy()
        return

    from via.analyzers.registration import (
        estimate_similarity, refine_homography, valid_rectangle, warp_to_reference,
    )

    assert reference.arr is not None and reference.luma is not None
    if not ctx.diff_allowed or reference.luma.shape != ctx.cache.luma_f32.shape:
        ctx.metrics["registration"] = {
            "model": "similarity", "succeeded": False, "applied": False,
            "reason": "Not attempted: the images have different aspect ratios.",
        }
        return

    result = estimate_similarity(*masked_pair(ctx))
    if ctx.options.args.register == "homography" and result["succeeded"]:
        result = refine_homography(*masked_pair(ctx), result)
    result["applied"] = bool(result["succeeded"] and not result["identity"])
    ctx.metrics["registration"] = result
    if not result["succeeded"]:
        ctx.warnings.append(f"Registration failed and nothing was transformed: {result['reason']}")
        return
    if not result["applied"]:
        return

    warped, valid = warp_to_reference(ctx.arr, result)
    excluded = None
    if ctx.exclude_mask is not None:
        # Screen areas such as a HUD are excluded in both frames, before and after the transform.
        moved = warp_to_reference(ctx.exclude_mask.astype(np.float32), result)[0] > 0.25
        excluded = ctx.exclude_mask | moved
    area = valid_rectangle(valid)
    cand_rgb = warped[area]
    ctx.pair = AlignedPair(
        ref_rgb=reference.arr[area], ref_luma=reference.luma[area], cand_rgb=cand_rgb, cand_luma=to_luma(cand_rgb),
        excluded=None if excluded is None else excluded[area], area=area, full_cand_rgb=warped,
        full_valid=valid if excluded is None else valid & ~excluded,
    )
    result["compared_area_pct"] = round(100.0 * cand_rgb.shape[0] * cand_rgb.shape[1] / valid.size, 2)
    ctx.warnings.append(
        f"Registration applied ({result['model']}, scale {result['scale']}, rotation {result['rotation_deg']} deg, "
        f"shift {result['shift_xy']} px): pair metrics use resampled pixels of {result['compared_area_pct']}% "
        "of the frame, so small differences include interpolation."
    )
