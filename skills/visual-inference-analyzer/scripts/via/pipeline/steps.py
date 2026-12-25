"""Per-image capability runners, named by the registry.

Each imports its analyzer only when called, so a tool that was not selected is not loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from via.pipeline.context import ImageContext

EDGE_MAPS = frozenset({"edges", "edge_magnitude", "edge_orientation", "edge_density", "edge_diff"})
_HDR_AUTO_SUFFIXES = frozenset({".avif", ".heif", ".heic", ".jxr", ".exr", ".hdr"})


def should_auto_check_hdr(image_path: Path, prep_meta: dict[str, Any]) -> bool:
    """Fast header-only check: auto-trigger HDR verification when bit depth > 8 or HDR container/chunks present."""
    if prep_meta.get("bit_depth_scaled"):
        return True
    if image_path.suffix.lower() in _HDR_AUTO_SUFFIXES:
        return True
    try:
        with open(image_path, "rb") as fh:
            hdr = fh.read(32)
            if len(hdr) >= 25 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
                # PNG IHDR bit depth is at byte offset 24
                if hdr[24] > 8:
                    return True
                # Quick chunk-header scan (no IDAT decompression) for cICP / mDCv / cLLi
                fh.seek(8)
                for _ in range(32):
                    ch_hdr = fh.read(8)
                    if len(ch_hdr) < 8:
                        break
                    ch_len = int.from_bytes(ch_hdr[:4], "big")
                    ch_type = ch_hdr[4:8]
                    if ch_type in (b"cICP", b"mDCv", b"cLLi"):
                        return True
                    if ch_type in (b"IDAT", b"IEND"):
                        break
                    fh.seek(ch_len + 4, 1)
    except OSError:
        return False
    return False


def run_spatial(ctx: ImageContext) -> None:
    from via.analyzers.spatial import (
        compute_interest_points_per_mp,
        compute_spatial_grid,
        detect_interest_points,
    )

    cols, rows = ctx.options.grid
    mask = ctx.exclude_mask
    width, height = ctx.work_img.width, ctx.work_img.height
    metrics, ctx.cells_matrix, warnings = compute_spatial_grid(
        ctx.cache.tracker_mask,
        cols,
        rows,
        need_cells_matrix="heatmap" in ctx.options.requested_maps,
        exclude_mask=mask,
    )
    ctx.warnings.extend(warnings)
    count, ctx.interest_points = detect_interest_points(ctx.cache.luma_f32, exclude_mask=mask)
    ctx.metrics.update(metrics)
    ctx.metrics["interest_points"] = count
    valid_pixels = int((~mask).sum()) if mask is not None else width * height
    ctx.metrics["interest_points_per_mp"] = compute_interest_points_per_mp(
        count, width, height, valid_pixels=valid_pixels
    )
    ctx.sparse_pct = metrics["sparse_cells_pct"]


def run_sharpness(ctx: ImageContext) -> None:
    from via.analyzers.sharpness import compute_oversharpening

    cache = ctx.cache
    ctx.metrics["oversharpening"] = compute_oversharpening(
        cache.luma_f32,
        cache.grad_mag,
        cache.lap,
        gx=cache.gx,
        gy=cache.gy,
        viewport_size=ctx.viewport_img.size,
        lang=ctx.options.args.lang,
        exclude_mask=ctx.exclude_mask,
    )


def run_photometric(ctx: ImageContext) -> None:
    from via.analyzers.photometric import compute_light_entropy_color

    ctx.metrics["tonal_and_light"], ctx.otsu_threshold = compute_light_entropy_color(
        ctx.arr,
        ctx.cache.luma_f32,
        luma_u8=ctx.cache.luma_u8,
        sparse_cells_pct=ctx.sparse_pct,
        lang=ctx.options.args.lang,
        exclude_mask=ctx.exclude_mask,
    )


def run_neutral_sample(ctx: ImageContext) -> None:
    from via.analyzers.photometric import analyze_neutral_sample

    assert ctx.options.neutral_sample is not None
    kind, coords = ctx.options.neutral_sample
    result = analyze_neutral_sample(
        ctx.arr,
        point_pct=coords if kind == "point" else None,  # type: ignore[arg-type]
        box_pct=coords if kind == "box" else None,  # type: ignore[arg-type]
        exclude_mask=ctx.exclude_mask,
        lang=ctx.options.args.lang,
    )
    ctx.metrics["neutral_sample"] = result
    ctx.warnings.extend(result.get("warnings", []))


def run_roi(ctx: ImageContext) -> None:
    from via.analyzers.spatial import compute_roi_analysis

    cache = ctx.cache
    ctx.metrics["roi"] = compute_roi_analysis(
        ctx.arr,
        cache.luma_f32,
        cache.grad_mag,
        cache.lap,
        cache.tracker_mask,
        roi_mode=ctx.options.roi_mode,
        roi_box_pct=ctx.options.roi_box_pct,
        exclude_mask=ctx.exclude_mask,
    )


def run_color(ctx: ImageContext) -> None:
    from via.analyzers.color import analyze_color

    result = analyze_color(
        ctx.arr,
        is_lossy_source=bool(ctx.prep_meta.get("lossy_input", False)),
        exclude_mask=ctx.exclude_mask,
    )
    ctx.metrics["color"] = result
    ctx.warnings.extend(result.get("warnings", []))


def run_hdr(ctx: ImageContext) -> None:
    from via.analyzers.hdr import analyze_hdr

    result = analyze_hdr(ctx.path)
    ctx.metrics["hdr"] = result
    ctx.metrics["hdr_requested"] = ("hdr" in ctx.options.analyzers) or bool(ctx.options.args.check_hdr)
    ctx.warnings.extend(result.get("warnings", []))


def _relative_inference(ctx: ImageContext, reference_points: int) -> None:
    from via.analyzers.fidelity import compute_relative_inference

    relative, delta, warning = compute_relative_inference(
        reference_points, ctx.metrics["interest_points"], ctx.index
    )
    ctx.metrics["relative_inference_pct"] = relative
    ctx.metrics["negative_inference_delta_pct"] = delta
    if warning:
        ctx.warnings.append(warning)


def run_fidelity(ctx: ImageContext) -> None:
    """Mode B: the first image becomes the reference, each later one is compared with it."""
    from via.analyzers.fidelity import evaluate_oversharpening_warnings

    metrics, reference = ctx.metrics, ctx.reference
    metrics["is_reference"] = ctx.index == 0
    if ctx.index == 0:
        reference.metrics = metrics
        reference.arr = ctx.arr.copy()
        reference.luma = ctx.cache.luma_f32.copy()
        if "interest_points" in metrics:
            _relative_inference(ctx, metrics["interest_points"])
        metrics["oversharpening_inflation_warning"] = False
        metrics["upscaled_oversharpening_warning"] = False
        return

    assert reference.metrics is not None and reference.arr is not None and ctx.parity is not None
    if "interest_points" in metrics and "interest_points" in reference.metrics:
        _relative_inference(ctx, reference.metrics["interest_points"])

    metrics["pixel_diff_vs_ref"] = _pixel_diff(ctx) if ctx.diff_allowed else _refused_diff(ctx)

    inflation, upscaled = evaluate_oversharpening_warnings(reference.metrics, metrics, ctx.index)
    metrics["oversharpening_inflation_warning"] = inflation
    metrics["upscaled_oversharpening_warning"] = upscaled


def _masked_pair(ctx: ImageContext) -> tuple[np.ndarray, np.ndarray]:
    """Reference and candidate luma with excluded areas flattened to the same gray."""
    pair_ref, pair_cand = ctx.reference.luma, ctx.cache.luma_f32
    assert pair_ref is not None
    mask = ctx.exclude_mask
    if mask is not None and mask.shape == pair_ref.shape == pair_cand.shape:
        pair_ref, pair_cand = pair_ref.copy(), pair_cand.copy()
        pair_ref[mask] = 0.5
        pair_cand[mask] = 0.5
    return pair_ref, pair_cand


def _pixel_diff(ctx: ImageContext) -> dict[str, Any]:
    from via.analyzers.comparability import assess_comparability, region_differences
    from via.analyzers.fidelity import compute_pixel_diff

    reference, parity, args = ctx.reference, ctx.parity, ctx.options.args
    assert parity is not None and reference.arr is not None and reference.luma is not None
    native_exact = (
        not parity["geometric_mismatch"]
        and reference.viewport_size == ctx.viewport_img.size == reference.target_size
    )
    diff, ctx.pixel_diff_map = compute_pixel_diff(
        reference.arr,
        ctx.arr,
        ref_luma=reference.luma,
        cand_luma=ctx.cache.luma_f32,
        need_diff_map="diff" in ctx.options.requested_maps,
        compute_ssim=True,
        native_pixel_exact=native_exact,
        auto_align=bool(args.auto_align),
    )
    if isinstance(diff.get("alignment"), dict):
        ctx.warnings.extend(diff["alignment"].get("warnings", []))

    # Is a per-pixel comparison meaningful, and where do the frames differ?
    pair_ref, pair_cand = _masked_pair(ctx)
    pair = assess_comparability(pair_ref, pair_cand, diff.get("alignment"))
    diff["comparability"] = pair
    dx, dy = pair["applied_shift_xy"]
    height, width = pair_ref.shape
    diff["region_differences"] = region_differences(
        pair_ref[max(0, -dy) : min(height, height - dy), max(0, -dx) : min(width, width - dx)],
        pair_cand[max(0, dy) : min(height, height + dy), max(0, dx) : min(width, width + dx)],
    )
    if pair["verdict"] != "comparable":
        ctx.warnings.append(
            f"Comparability: {pair['verdict']} - per-pixel metrics are not reliable. "
            + " ".join(pair["reasons"])
        )
    diff["geometric_mismatch"] = parity["geometric_mismatch"]
    diff["align_mode"] = args.align_mode
    diff["aspect_ratio_delta_pct"] = parity["aspect_ratio_delta_pct"]
    if parity["geometric_mismatch"]:
        diff["warning"] = (
            f"Aspect ratio differs by {parity['aspect_ratio_delta_pct']:.2f}%; "
            f"aligned using --align-mode {args.align_mode}."
        )
    return diff


def _refused_diff(ctx: ImageContext) -> dict[str, Any]:
    assert ctx.parity is not None
    delta = ctx.parity["aspect_ratio_delta_pct"]
    return {
        "pixel_diff_valid": False,
        "geometric_mismatch": True,
        "native_pixel_exact": False,
        "align_mode": ctx.options.args.align_mode,
        "aspect_ratio_delta_pct": delta,
        "mae_0_255": None,
        "mae_luma_0_255": None,
        "mae_chroma_0_255": None,
        "psnr_db": None,
        "psnr_infinite": False,
        "ssim_lite": None,
        "changed_pixels_over_5pct": None,
        "changed_pixels_pct": None,
        "warning": f"Refused silent stretched pixel diff: aspect ratio differs by {delta:.2f}% (>2%).",
    }


def run_edge(ctx: ImageContext) -> None:
    """Edges of this image and, from the second image on, what changed against the reference."""
    from via.analyzers import edge

    options, reference = ctx.options, ctx.reference
    settings = {
        "operator": options.edge_operator,
        "thresholds": options.edge_thresholds,
        "exclude_mask": ctx.exclude_mask,
    }
    detected = edge.detect_edges(ctx.cache.luma_f32, **settings)
    result = edge.measure_edges(ctx.cache.luma_f32, detected, grid=options.grid, **settings)
    keep = dict(detected) if options.requested_maps & EDGE_MAPS else None

    if ctx.mode == "comparison":
        if ctx.index == 0:
            reference.edges = detected["edges"]
            if reference.luma is None:
                reference.luma = ctx.cache.luma_f32.copy()
        else:
            change, overlay = _edge_difference(ctx, detected["edges"])
            result.update(change)
            if keep is not None:
                keep["difference"] = overlay

    ctx.metrics["edges"] = result
    ctx.edge_data = keep


def _edge_difference(ctx: ImageContext, candidate_edges: np.ndarray) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Compare thin edges over the overlapping area. Returns the metrics and what the overlay needs."""
    from via.analyzers.comparability import assess_comparability
    from via.analyzers.edge import MATCH_TOLERANCE_PX, compare_edges

    reference = ctx.reference
    assert reference.edges is not None and reference.luma is not None
    change: dict[str, Any] = {"retained_pct": None, "added_pct": None, "match_tolerance_px": MATCH_TOLERANCE_PX}
    if not ctx.diff_allowed or reference.edges.shape != candidate_edges.shape:
        change["comparison_note"] = "Not compared: the images have different aspect ratios."
        return change, None

    # Same verdict as the pixel metrics when they ran; otherwise judge the pair here.
    pair = (ctx.metrics.get("pixel_diff_vs_ref") or {}).get("comparability")
    if pair is None:
        alignment = None
        if ctx.options.args.auto_align:
            from via.analyzers.fidelity import align_images_auto

            alignment = align_images_auto(reference.luma, ctx.cache.luma_f32)["alignment"]
        pair = assess_comparability(*_masked_pair(ctx), alignment)
    change["comparability"] = pair
    if not pair["per_pixel_metrics_reliable"]:
        change["comparison_note"] = f"Not compared: the pair is {pair['verdict']}."
        return change, None

    dx, dy = pair["applied_shift_xy"]
    height, width = candidate_edges.shape
    ref_area = (slice(max(0, -dy), min(height, height - dy)), slice(max(0, -dx), min(width, width - dx)))
    cand_area = (slice(max(0, dy), min(height, height + dy)), slice(max(0, dx), min(width, width + dx)))
    ref_edges, cand_edges = reference.edges[ref_area], candidate_edges[cand_area]
    if ctx.exclude_mask is not None:
        # Excluded screen areas do not move with the scene, so apply both sides' exclusion.
        usable = ~(ctx.exclude_mask[ref_area] | ctx.exclude_mask[cand_area])
        ref_edges, cand_edges = ref_edges & usable, cand_edges & usable

    result = compare_edges(ref_edges, cand_edges)
    change["retained_pct"], change["added_pct"] = result["retained_pct"], result["added_pct"]
    overlay = {
        **result,
        "tolerance_px": MATCH_TOLERANCE_PX,
        "base_luma": ctx.cache.luma_f32[cand_area].copy(),
    }
    return change, overlay
