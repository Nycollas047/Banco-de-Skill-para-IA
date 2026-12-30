"""Per-image capability runners, named by the registry.

Each imports its analyzer only when called, so a tool that was not selected is not loaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from via.pipeline.context import ImageContext
from via.pipeline.pairs import in_reference_frame, masked_pair, pair_verdict

EDGE_MAPS = frozenset({"edges", "edge_magnitude", "edge_orientation", "edge_density", "edge_diff"})
FREQUENCY_MAPS = frozenset({"spectrum", "radial_spectrum", "frequency_grid"})
TONE_MAPS = frozenset({"local_contrast", "tone_histogram"})
CHROMA_MAPS = frozenset({"saturation", "hue", "palette", "color_diff"})
SSIM_MAPS = frozenset({"ssim_map"})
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
                # Quick chunk-header scan (no IDAT decompression) for cICP / mDCV / cLLI (and the draft names mDCv, cLLi)
                fh.seek(8)
                for _ in range(32):
                    ch_hdr = fh.read(8)
                    if len(ch_hdr) < 8:
                        break
                    ch_len = int.from_bytes(ch_hdr[:4], "big")
                    ch_type = ch_hdr[4:8]
                    if ch_type in (b"cICP", b"mDCV", b"mDCv", b"cLLI", b"cLLi"):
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
    from via.analyzers.local_noise import measure_local_noise

    ctx.metrics["local_noise"] = measure_local_noise(cache.luma_f32, ctx.exclude_mask)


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

    keep: list | None = [] if "banding" in ctx.options.requested_maps else None
    result = analyze_color(
        ctx.arr,
        is_lossy_source=bool(ctx.prep_meta.get("lossy_input", False)),
        exclude_mask=ctx.exclude_mask,
        mask_out=keep,
    )
    if keep:
        ctx.banding_mask = keep[0]
    from via.analyzers.stray import find_stray_color

    result["stray"] = find_stray_color(ctx.arr, exclude_mask=ctx.exclude_mask)
    result["stray_area_pct"] = result["stray"]["area_pct"]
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
    from via.analyzers.fidelity import evaluate_oversharpening_warnings, halo_rose_against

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
    if halo_rose_against(reference.metrics, metrics):
        metrics["halo_rose_vs_reference"] = True


def _pixel_diff(ctx: ImageContext) -> dict[str, Any]:
    from via.analyzers.comparability import assess_comparability, region_differences
    from via.analyzers.fidelity import compute_pixel_diff

    reference, parity, args = ctx.reference, ctx.parity, ctx.options.args
    assert parity is not None and reference.arr is not None and reference.luma is not None
    native_exact = (
        not parity["geometric_mismatch"]
        and reference.viewport_size == ctx.viewport_img.size == reference.target_size
    )
    aligned = ctx.pair
    diff, ctx.pixel_diff_map = compute_pixel_diff(
        reference.arr if aligned is None else aligned.ref_rgb,
        ctx.arr if aligned is None else aligned.cand_rgb,
        ref_luma=reference.luma if aligned is None else aligned.ref_luma,
        cand_luma=ctx.cache.luma_f32 if aligned is None else aligned.cand_luma,
        need_diff_map="diff" in ctx.options.requested_maps,
        compute_ssim=True,
        native_pixel_exact=native_exact and aligned is None,
        auto_align=bool(args.auto_align),
    )
    if isinstance(diff.get("alignment"), dict):
        ctx.warnings.extend(diff["alignment"].get("warnings", []))

    # Is a per-pixel comparison meaningful, and where do the frames differ?
    if aligned is None:
        pair_ref, pair_cand = masked_pair(ctx)
    else:
        pair_ref, pair_cand = aligned.ref_luma, aligned.cand_luma
        if aligned.excluded is not None:
            pair_ref, pair_cand = pair_ref.copy(), pair_cand.copy()
            pair_ref[aligned.excluded] = 0.5
            pair_cand[aligned.excluded] = 0.5
        diff["registration_applied"] = True
    pair = assess_comparability(pair_ref, pair_cand, diff.get("alignment"))
    diff["comparability"] = pair
    dx, dy = pair["applied_shift_xy"]
    height, width = pair_ref.shape
    shared_ref = pair_ref[max(0, -dy) : min(height, height - dy), max(0, -dx) : min(width, width - dx)]
    shared_cand = pair_cand[max(0, dy) : min(height, height + dy), max(0, dx) : min(width, width + dx)]
    diff["region_differences"] = region_differences(shared_ref, shared_cand)
    if pair["verdict"] == "comparable":
        from via.analyzers.detail_scale import compare_detail, direction

        structure, _ = compare_detail(shared_ref, shared_cand)
        structure["direction"] = direction(structure)
        diff["detail_structure"] = structure
        for key in ("fine_structure_ratio", "detail_contrast_ratio", "tiles_lost_pct", "tiles_gained_pct",
                    "tiles_softened_pct", "tiles_faded_out_pct"):
            diff[key] = structure[key]
        diff["detail_direction"] = structure["direction"]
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
    from via.analyzers.edge import MATCH_TOLERANCE_PX, compare_edges

    reference = ctx.reference
    assert reference.edges is not None and reference.luma is not None
    change: dict[str, Any] = {"retained_pct": None, "added_pct": None, "match_tolerance_px": MATCH_TOLERANCE_PX}
    if not ctx.diff_allowed or reference.edges.shape != candidate_edges.shape:
        change["comparison_note"] = "Not compared: the images have different aspect ratios."
        return change, None

    pair = pair_verdict(ctx)
    change["comparability"] = pair
    if not pair["per_pixel_metrics_reliable"]:
        change["comparison_note"] = f"Not compared: the pair is {pair['verdict']}."
        return change, None

    dx, dy = pair["applied_shift_xy"]
    height, width = candidate_edges.shape
    ref_area = (slice(max(0, -dy), min(height, height - dy)), slice(max(0, -dx), min(width, width - dx)))
    cand_area = (slice(max(0, dy), min(height, height + dy)), slice(max(0, dx), min(width, width + dx)))
    ref_edges, cand_edges = reference.edges[ref_area], candidate_edges[cand_area]
    cand_base = ctx.cache.luma_f32[cand_area]
    if ctx.pair is not None:
        # Edges are detected again on the registered pixels, over the area both frames cover.
        from via.analyzers.edge import detect_edges

        ref_edges = reference.edges[ctx.pair.area]
        cand_edges = detect_edges(
            ctx.pair.cand_luma, operator=ctx.options.edge_operator, thresholds=ctx.options.edge_thresholds,
            exclude_mask=ctx.pair.excluded,
        )["edges"]
        if ctx.pair.excluded is not None:
            ref_edges = ref_edges & ~ctx.pair.excluded
        cand_base = ctx.pair.cand_luma
    elif ctx.exclude_mask is not None:
        # Excluded screen areas do not move with the scene, so apply both sides' exclusion.
        usable = ~(ctx.exclude_mask[ref_area] | ctx.exclude_mask[cand_area])
        ref_edges, cand_edges = ref_edges & usable, cand_edges & usable

    result = compare_edges(ref_edges, cand_edges)
    change["retained_pct"], change["added_pct"] = result["retained_pct"], result["added_pct"]
    overlay = {
        **result,
        "tolerance_px": MATCH_TOLERANCE_PX,
        "base_luma": cand_base.copy(),
    }
    return change, overlay


def run_frequency(ctx: ImageContext) -> None:
    """Spectrum of this image and, from the second image on, band power relative to the reference."""
    from via.analyzers import frequency

    reference, grid = ctx.reference, ctx.options.grid
    result = frequency.measure_frequency(ctx.cache.luma_f32, grid=grid, exclude_mask=ctx.exclude_mask)
    if result["measurable"]:
        result["low_share_pct"] = result["band_share_pct"]["low"]
        result["high_share_pct"] = result["band_share_pct"]["high"]

    if ctx.mode == "comparison":
        if ctx.index == 0:
            reference.frequency = result
            if reference.luma is None:
                reference.luma = ctx.cache.luma_f32.copy()
        else:
            result.update(_spectrum_change(ctx, result))
    ctx.metrics["frequency"] = result


def _spectrum_change(ctx: ImageContext, result: dict[str, Any]) -> dict[str, Any]:
    from via.analyzers import frequency

    reference = ctx.reference.frequency
    assert reference is not None
    refused = {"band_power_ratio": None, "high_power_ratio": None}
    if not ctx.diff_allowed:
        return {**refused, "comparison_note": "Not compared: the images have different aspect ratios."}
    verdict = pair_verdict(ctx)["verdict"]
    if verdict in ("not_matched", "insufficient_data"):
        return {**refused, "comparison_note": f"Not compared: the pair is {verdict}."}

    compared_on = "full frames"
    if ctx.pair is not None:
        # Zoom changes where energy falls, so compare both spectra on the registered area.
        grid = ctx.options.grid
        reference = frequency.measure_frequency(ctx.pair.ref_luma, grid=grid, exclude_mask=ctx.pair.excluded)
        result = frequency.measure_frequency(ctx.pair.cand_luma, grid=grid, exclude_mask=ctx.pair.excluded)
        compared_on = "registered area"
    change = frequency.compare_frequency(reference, result)
    change["compared_on"] = compared_on
    change["high_power_ratio"] = (change["band_power_ratio"] or {}).get("high")
    if ctx.pair is not None:
        change["comparison_note"] = (
            "B was resampled by the registration, which removes some fine detail: a high-band ratio below 1 "
            "is not evidence of lost detail."
        )
    elif verdict == "not_pixel_comparable":
        change["comparison_note"] = "Same content with different geometry: framing differences also move energy."
    return change


def run_regions(ctx: ImageContext) -> None:
    """Measure each annotated region and, from the second image on, how it changed."""
    from via.analyzers import region_tools, semantic_roi

    specs = [spec for spec in ctx.options.regions or [] if spec["role"] == "measure"]
    size = (ctx.work_img.width, ctx.work_img.height)
    reference = ctx.reference
    compare = ctx.mode == "comparison" and ctx.index > 0 and ctx.diff_allowed
    if compare:
        rgb, luma, valid = in_reference_frame(ctx)
        verdict = pair_verdict(ctx)
    else:
        rgb, luma = ctx.arr, ctx.cache.luma_f32
        valid = np.ones((size[1], size[0]), dtype=bool)
    if ctx.exclude_mask is not None:
        valid = valid & ~ctx.exclude_mask
    if ctx.mode == "comparison" and ctx.index == 0:
        if reference.arr is None:
            reference.arr = ctx.arr.copy()
        if reference.luma is None:
            reference.luma = ctx.cache.luma_f32.copy()

    items = []
    ctx.region_masks = {}
    for spec in specs:
        mask = semantic_roi.rasterize(spec, size)
        ctx.region_masks[spec["name"]] = mask
        item = {"name": spec["name"], **({"entity": spec["entity"]} if "entity" in spec else {})}
        item.update(semantic_roi.measure_region(rgb, luma, mask, valid))
        if compare:
            if verdict["verdict"] in ("not_matched", "insufficient_data"):
                item["change_vs_ref"] = None
            else:
                assert reference.arr is not None and reference.luma is not None
                located = region_tools.locate_region(reference.luma, luma, mask)
                if located is not None:
                    item["located_in_candidate"] = located
                item["change_vs_ref"] = semantic_roi.compare_region(
                    (reference.arr, reference.luma), (rgb, luma), mask, valid,
                    per_pixel=verdict["per_pixel_metrics_reliable"],
                )
        items.append(item)

    ctx.metrics["regions"] = {"source": "annotation supplied by the user; VIA does not verify it", "items": items}
    if compare:
        ctx.metrics["regions"]["comparability"] = verdict
    elif ctx.mode == "comparison" and ctx.index > 0:
        ctx.metrics["regions"]["comparison_note"] = "Not compared: the images have different aspect ratios."


def _distribution_refusal(ctx: ImageContext) -> str | None:
    """Why the distributions of A and B must not be subtracted; None when they may."""
    if not ctx.diff_allowed:
        return "Not compared: the images have different aspect ratios."
    verdict = pair_verdict(ctx)["verdict"]
    if ctx.options.args.same_camera and verdict == "not_matched":
        return None  # the caller vouches for the camera; only whole-frame distributions are subtracted
    return f"Not compared: the pair is {verdict}." if verdict in ("not_matched", "insufficient_data") else None


LOOK_MAPS = frozenset({"value_study", "look_layers"})
INTEGRITY_MAPS: set[str] = set()
STRUCTURE_MAPS = {"noise_map", "complexity_map", "edge_types"}


def run_integrity(ctx: ImageContext) -> None:
    """Checks on the native-resolution frame: resizing for analysis would erase the traces."""
    from via.analyzers import integrity

    rgb = np.asarray(ctx.viewport_img.convert("RGB"), dtype=np.uint8)
    ctx.metrics["integrity"] = integrity.inspect(ctx.path, rgb, ctx.metrics["input_quality"])


def run_structure(ctx: ImageContext) -> None:
    """Noise and complexity per tile, edge kinds and gaps, at analysis resolution."""
    from via.analyzers import edge, structure

    detected = edge.detect_edges(
        ctx.cache.luma_f32, operator=ctx.options.edge_operator, thresholds=ctx.options.edge_thresholds,
        exclude_mask=ctx.exclude_mask,
    )
    result, data = structure.measure_structure(ctx.cache.luma_f32, detected["edges"])
    ctx.metrics["structure"] = result
    if ctx.options.requested_maps & STRUCTURE_MAPS:
        ctx.structure_data = data


def run_tone(ctx: ImageContext) -> None:
    """Tonal distribution and, from the second image on, how it moved against the reference."""
    from via.analyzers import tone

    reference = ctx.reference
    result = tone.measure_tone(ctx.arr, ctx.cache.luma_f32, exclude_mask=ctx.exclude_mask)
    if ctx.mode == "comparison":
        if ctx.index == 0:
            reference.tone = result
            if reference.luma is None:
                reference.luma = ctx.cache.luma_f32.copy()
        elif refusal := _distribution_refusal(ctx):
            result = {**result, "median_delta": None, "comparison_note": refusal}
        else:
            result = {**result, **tone.compare_tone(reference.tone, result)}
    ctx.metrics["tone"] = result


def run_chroma(ctx: ImageContext) -> None:
    """Color distribution and, from the second image on, how it changed against the reference."""
    from via.analyzers import chroma

    reference, grid = ctx.reference, ctx.options.grid
    result = chroma.measure_chroma(ctx.arr, grid=grid, exclude_mask=ctx.exclude_mask)
    if ctx.mode == "comparison":
        if ctx.index == 0:
            reference.chroma = result
            reference.rgb = ctx.arr.copy()
            if reference.luma is None:
                reference.luma = ctx.cache.luma_f32.copy()
        elif refusal := _distribution_refusal(ctx):
            result = {**result, "palette_distance_e76": None, "comparison_note": refusal}
        else:
            result = {**result, **chroma.compare_chroma(reference.chroma, result), **_color_difference(ctx)}
    ctx.metrics["chroma"] = result


def _comparable_pixels(
    ctx: ImageContext, *, trusted: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, tuple[slice, slice]] | None:
    """Reference and candidate RGB of the same pixels, excluded mask and their place on the reference canvas.

    ``trusted``: the caller of this function already decided that the pixels correspond.
    """
    pair = pair_verdict(ctx)
    if not (pair["per_pixel_metrics_reliable"] or trusted) or ctx.reference.rgb is None:
        return None
    if ctx.pair is not None:
        return ctx.pair.ref_rgb, ctx.pair.cand_rgb, ctx.pair.excluded, ctx.pair.area
    dx, dy = pair["applied_shift_xy"]
    height, width = ctx.arr.shape[:2]
    ref_area = (slice(max(0, -dy), min(height, height - dy)), slice(max(0, -dx), min(width, width - dx)))
    area = (slice(max(0, dy), min(height, height + dy)), slice(max(0, dx), min(width, width + dx)))
    ref_rgb, cand_rgb = ctx.reference.rgb[ref_area], ctx.arr[area]
    if ref_rgb.shape != cand_rgb.shape:
        return None
    excluded = None if ctx.exclude_mask is None else ctx.exclude_mask[area]
    return ref_rgb, cand_rgb, excluded, ref_area


def _color_difference(ctx: ImageContext) -> dict[str, Any]:
    """Per-pixel color change, only for pairs whose pixels correspond."""
    from via.analyzers.chroma import color_difference

    pixels = _comparable_pixels(ctx)
    refused = {"delta_e76_mean": None, "delta_e76_p95": None}
    if pixels is None:
        return refused
    ref_rgb, cand_rgb, excluded, _ = pixels
    difference = color_difference(ref_rgb, cand_rgb)
    values = difference if excluded is None else difference[~excluded]
    if values.size == 0:
        return refused
    if "color_diff" in ctx.options.requested_maps:
        ctx.color_diff = {"values": difference, "invalid": excluded}
    return {
        "delta_e76_mean": round(float(values.mean()), 2),
        "delta_e76_p95": round(float(np.percentile(values, 95)), 2),
    }


def run_ssim(ctx: ImageContext) -> None:
    """SSIM per channel, cell and region, from the second image on, for pairs that correspond pixel by pixel."""
    from via.analyzers import ssim
    from via.core import to_luma

    if ctx.mode != "comparison":
        return
    if ctx.index == 0:
        ctx.reference.rgb = ctx.arr.copy()
        if ctx.reference.luma is None:
            ctx.reference.luma = ctx.cache.luma_f32.copy()
        return
    refusal = _distribution_refusal(ctx)
    pixels = None if refusal else _comparable_pixels(ctx)
    if pixels is None:
        ctx.metrics["ssim"] = {
            "luma_mean": None,
            "comparison_note": refusal or "Not compared: the pixels of the two images do not correspond.",
        }
        return
    ref_rgb, cand_rgb, excluded, area = pixels
    result, values = ssim.measure_ssim(
        ref_rgb, cand_rgb, to_luma(ref_rgb), to_luma(cand_rgb), grid=ctx.options.grid, exclude_mask=excluded
    )
    if ctx.region_masks and result["luma_mean"] is not None:
        full = np.full(ctx.arr.shape[:2], np.nan, dtype=np.float32)
        full[area] = values if excluded is None else np.where(excluded, np.nan, values)
        result["regions"] = [
            {"name": name, "ssim": round(float(np.nanmean(full[mask])), 4) if np.isfinite(full[mask]).any() else None}
            for name, mask in ctx.region_masks.items()
        ]
    if "ssim_map" in ctx.options.requested_maps:
        ctx.ssim_data = {"values": values, "invalid": excluded}
    ctx.metrics["ssim"] = result


def run_goals(ctx: ImageContext) -> None:
    """Check the declared goals against the regions measured on this image."""
    from via.analyzers.goals import evaluate_goals

    assert ctx.options.goals is not None
    ctx.metrics["goals"] = evaluate_goals(ctx.options.goals, (ctx.metrics.get("regions") or {}).get("items", []))


def run_vignette(ctx: ImageContext) -> None:
    """Corner-to-centre brightness and, from the second image on, how it moved."""
    from via.analyzers import vignette

    result = vignette.measure_vignette(ctx.cache.luma_f32, exclude_mask=ctx.exclude_mask)
    if ctx.mode == "comparison":
        if ctx.index == 0:
            ctx.reference.vignette = result
            if ctx.reference.luma is None:
                ctx.reference.luma = ctx.cache.luma_f32.copy()
        elif refusal := _distribution_refusal(ctx):
            result = {**result, "ratio_delta": None, "comparison_note": refusal}
        else:
            result = {**result, **vignette.compare_vignette(ctx.reference.vignette, result)}
            if ctx.pair is None and ctx.reference.luma is not None:
                border = vignette.edge_change(ctx.reference.luma, ctx.cache.luma_f32, exclude_mask=ctx.exclude_mask)
                result.update(border=border, border_change_pct=border["border_change_pct"])
    ctx.metrics["vignette"] = result


def run_look(ctx: ImageContext) -> None:
    """Look of this image and, from the second image on, what the change from the reference is made of."""
    from via.analyzers import look

    ctx.metrics["look"] = look.measure_look(ctx.arr, exclude_mask=ctx.exclude_mask)
    if ctx.mode != "comparison":
        return
    if ctx.index == 0:
        ctx.reference.rgb = ctx.arr.copy()
        if ctx.reference.luma is None:
            ctx.reference.luma = ctx.cache.luma_f32.copy()
        return
    refusal = "aspect_ratio" if not ctx.diff_allowed else None
    pixels = None
    if refusal is None:
        verdict = pair_verdict(ctx)["verdict"]
        # Strong relighting alone can break the match, so the caller may vouch for it; other content cannot pass.
        declared = verdict == "not_pixel_comparable" and ctx.options.args.same_camera
        if verdict == "comparable" or declared:
            pixels = _comparable_pixels(ctx, trusted=declared)
        refusal = None if pixels is not None else verdict
    if pixels is None:
        ctx.metrics["look_change"] = {"measurable": False, "refused": refusal}
        return
    ref_rgb, cand_rgb, excluded, _ = pixels
    change, ctx.look_layers = look.decompose_change(ref_rgb, cand_rgb, exclude_mask=excluded)
    if change.get("measurable"):
        for name, moved in change["tones"].items():
            change.update({f"{name}_{axis}": value for axis, value in moved.items()})
        change.update({f"zone_{name}": value for name, value in change["zone_stops"].items()})
        change.update({f"contrast_{name}_ratio": value for name, value in change["contrast_ratio"].items()})
    ctx.metrics["look_change"] = change
    if ctx.options.args.export_lut is not None and ctx.look_layers is not None:
        from via.core import resolve_output_path

        path = resolve_output_path(ctx.options.args.export_lut.parent, ctx.options.args.export_lut.name, ctx.options.args.overwrite)
        path.write_text(look.cube_text(look.build_lut(ctx.look_layers), "VIA scene grade"), encoding="utf-8")
        change["lut_file"] = str(path)
