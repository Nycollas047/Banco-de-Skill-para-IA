"""Stream images one at a time through the capabilities the plan selected."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from via.capabilities import registry
from via.core import (
    FeatureCache,
    build_exclude_mask,
    compute_target_size,
    letterbox_to_size,
    load_and_prepare_image,
    resize_image_safe,
)
from via.diagnostics import build_diagnostics
from via.pipeline.context import ImageContext, Reference, RunOptions


def analyze_images(options: RunOptions, global_warnings: list[str]) -> tuple[list[dict[str, Any]], tuple[int, int]]:
    """Return one metrics dict per image and the reference analysis size."""
    args = options.args
    mode = "comparison" if len(args.images) > 1 else "single"
    reference = Reference()
    results: list[dict[str, Any]] = []
    for index, path in enumerate(args.images):
        extra = global_warnings if index == 0 else []
        # The context lives only inside this call, so one image's buffers are freed before the next.
        results.append(_analyze_one(options, reference, index, path, mode, extra))
    assert reference.target_size is not None
    return results, reference.target_size


def _fit_to_reference(
    options: RunOptions, reference: Reference, viewport_img: Image.Image, warnings: list[str]
) -> tuple[Image.Image, dict[str, Any], bool]:
    """Resize a candidate for comparison: returns the analysis image, parity info and whether to diff."""
    from via.analyzers.fidelity import check_geometric_parity

    vp_size = viewport_img.size
    ref_size, target = reference.viewport_size, reference.target_size
    assert ref_size is not None and target is not None
    parity = check_geometric_parity(ref_size, vp_size, tolerance=0.02)
    if not parity["geometric_mismatch"]:
        return resize_image_safe(viewport_img, target), parity, True

    delta = parity["aspect_ratio_delta_pct"]
    align_mode = options.args.align_mode
    if align_mode == "error":
        # Preserve candidate's own aspect ratio for unwarped single-image metrics
        own_size = compute_target_size(vp_size[0], vp_size[1], options.analysis_width)
        warnings.append(
            f"Geometric aspect-ratio mismatch vs reference ({delta:.2f}% > 2.0%, "
            f"ref={ref_size[0]}x{ref_size[1]} vs cand={vp_size[0]}x{vp_size[1]}): "
            "refused silent stretched pixel diff (--align-mode error). "
            "Use matching --crop/--auto-trim-bars or --align-mode letterbox|stretch."
        )
        return resize_image_safe(viewport_img, own_size), parity, False
    if align_mode == "letterbox":
        warnings.append(
            f"Geometric mismatch ({delta:.2f}%): "
            "candidate letterboxed onto reference canvas (--align-mode letterbox); black borders affect diff."
        )
        return letterbox_to_size(viewport_img, target, fill=(0, 0, 0)), parity, True
    warnings.append(
        f"Geometric mismatch ({delta:.2f}%): "
        "candidate stretched onto reference canvas (--align-mode stretch); pixel diff reflects geometric distortion."
    )
    return resize_image_safe(viewport_img, target), parity, True


def _prepare(
    options: RunOptions, reference: Reference, index: int, path: Path, mode: str, extra_warnings: list[str]
) -> ImageContext:
    args = options.args
    viewport_img, prep_meta = load_and_prepare_image(
        path,
        auto_trim=args.auto_trim_bars,
        crop_pct=options.crop_pct,
        alpha_bg=args.alpha_bg,
        max_megapixels=options.max_megapixels,
    )
    vp_size = viewport_img.size
    warnings: list[str] = list(prep_meta.get("validation_warnings", []))
    warnings.extend(extra_warnings)

    parity: dict[str, Any] | None = None
    diff_allowed = False
    if index == 0:
        reference.viewport_size = vp_size
        reference.target_size = compute_target_size(vp_size[0], vp_size[1], options.analysis_width)
        work_img = resize_image_safe(viewport_img, reference.target_size)
    else:
        work_img, parity, diff_allowed = _fit_to_reference(options, reference, viewport_img, warnings)

    if options.source_lossy:
        # Declared by the caller: a PNG taken from a video no longer shows how it was encoded.
        prep_meta["lossy_input"] = True
        prep_meta["declared_lossy_source"] = True
    arr = np.asarray(work_img, dtype=np.uint8)
    cache = FeatureCache(arr)
    input_quality = registry.load("input_quality")(path, prep_meta, viewport_img, work_img.size)

    # Build exclude_mask on both viewport (validation) and analysis canvas
    rects = options.exclude_rects_pct
    _, viewport_exclusion = build_exclude_mask(vp_size[0], vp_size[1], rects)
    exclude_mask, exclusion = build_exclude_mask(work_img.width, work_img.height, rects)
    excluded_regions = [spec for spec in options.regions or [] if spec["role"] == "exclude"]
    if excluded_regions:
        from via.analyzers.semantic_roi import rasterize

        for spec in excluded_regions:
            mask = rasterize(spec, work_img.size)
            exclude_mask = mask if exclude_mask is None else exclude_mask | mask

    metrics: dict[str, Any] = {
        "file": str(path),
        "name": path.name,
        **prep_meta,
        "analysis_resolution": {"width": work_img.width, "height": work_img.height},
        "input_quality": input_quality,
    }
    if input_quality.get("mostly_one_color"):
        metrics["capture"] = {"one_color_pct": input_quality["dominant_color_pct"]}
    if rects:
        metrics["exclude_rects_pct"] = exclusion["exclude_rects_pct"]
        metrics["excluded_area_pct"] = exclusion["excluded_area_pct"]
        metrics["excluded_viewport_area_pct"] = viewport_exclusion["excluded_area_pct"]
    if excluded_regions:
        metrics["excluded_regions"] = [spec["name"] for spec in excluded_regions]
        metrics["excluded_area_pct"] = round(100.0 * float(exclude_mask.mean()), 4)

    return ImageContext(
        options=options, reference=reference, index=index, path=path, mode=mode,
        prep_meta=prep_meta, viewport_img=viewport_img, work_img=work_img, arr=arr, cache=cache,
        exclude_mask=exclude_mask, metrics=metrics, warnings=warnings, parity=parity,
        diff_allowed=diff_allowed,
    )


def _run_stage(ctx: ImageContext, stage: str) -> None:
    """Run, in registry order, the capabilities of one stage that the plan selected."""
    plan = ctx.options.plan
    for cap in registry.CAPABILITIES:
        if cap.stage != stage:
            continue
        if cap.name in ("fidelity", "registration") and ctx.mode != "comparison":
            continue
        if cap.name in plan.selected:
            registry.load(cap.name)(ctx)
        elif cap.name == "roi" and ctx.options.roi_mode == "off":
            ctx.metrics["roi"] = None
        elif cap.name == "hdr" and cap.name in plan.conditional:
            from via.pipeline.steps import should_auto_check_hdr

            if should_auto_check_hdr(ctx.path, ctx.prep_meta):
                registry.load(cap.name)(ctx)


def _analyze_one(
    options: RunOptions, reference: Reference, index: int, path: Path, mode: str, extra_warnings: list[str]
) -> dict[str, Any]:
    args, maps = options.args, options.requested_maps
    ctx = _prepare(options, reference, index, path, mode, extra_warnings)
    cache = ctx.cache

    _run_stage(ctx, "features")

    # Free gradient/Laplacian/tracker arrays before color/fidelity to keep 4K peak RAM low
    cache.release("gx", "gy", "grad_mag", "lap", "tracker_mask")
    if not {"light_flow", "binary_entropy", "clipping"} & maps:
        cache.release("luma_u8")
    if mode != "comparison" and "sharpness" not in maps:
        cache.release("luma_f32")

    _run_stage(ctx, "post")

    # before_after needs the reference pixels even when fidelity was not selected
    if mode == "comparison" and index == 0 and "before_after" in maps and reference.arr is None:
        reference.metrics = ctx.metrics
        reference.arr = ctx.arr.copy()

    ctx.metrics["validation_warnings"] = ctx.warnings
    if args.foliage:
        ctx.metrics["declared_foliage"] = True
    ctx.metrics["diagnostics"] = build_diagnostics(ctx.metrics, style=args.style, mode=mode, lang=args.lang)

    if args.scene:
        from via.scene import apply_scene, sunset_look, warm_share

        warm = warm_share(ctx.arr, ctx.exclude_mask) if args.scene == "sunset" else None
        if args.scene == "sunset" and index == 0:
            ctx.reference.sunset_look = sunset_look(ctx.metrics, warm)
        apply_scene(ctx.metrics, args.scene, warm, reference=ctx.reference.sunset_look if index else None)

    if (maps or args.zoom_points) and args.out_dir is not None:
        from via.pipeline.artifacts import render_artifacts

        render_artifacts(ctx)

    cache.release()
    return ctx.metrics
