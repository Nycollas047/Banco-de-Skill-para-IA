"""PNG maps for one image. Imported only when maps were requested, so the renderer stays unloaded."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from via import render
from via.core import resolve_output_path
from via.pipeline.context import ImageContext


def render_artifacts(ctx: ImageContext) -> None:
    """Save the requested maps and record their paths in ``ctx.metrics["artifacts"]``."""
    options, metrics, cache = ctx.options, ctx.metrics, ctx.cache
    args, maps = options.args, options.requested_maps
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{ctx.index + 1:02d}_{ctx.path.stem}"
    artifacts: dict[str, str] = {}

    def target(suffix: str):
        return resolve_output_path(args.out_dir, f"{stem}_{suffix}.png", args.overwrite)

    if "heatmap" in maps and ctx.cells_matrix is not None:
        path = target("heatmap")
        render.render_heatmap(ctx.work_img, ctx.cells_matrix, metrics, path)
        artifacts["heatmap"] = str(path)

    if args.zoom_points:
        path = target("zoom_check")
        render.render_zoom_points(ctx.viewport_img, args.zoom_points, path)
        artifacts["zoom_check"] = str(path)
    elif "zoom_check" in maps:
        path = target("zoom_check")
        # Native cropped viewport (NOT downsampled work_img!)
        render.render_zoom_crop(ctx.viewport_img, metrics, path)
        artifacts["zoom_check"] = str(path)

    if "keypoints" in maps and "interest_points" in metrics:
        path = target("keypoints")
        render.render_keypoints(ctx.work_img, ctx.interest_points, metrics, path)
        artifacts["keypoints"] = str(path)

    if "clipping" in maps and "tonal_and_light" in metrics:
        path = target("clipping")
        render.render_clipping(cache.luma_u8, metrics, path)
        artifacts["clipping"] = str(path)

    if "banding" in maps and ctx.banding_mask is not None and "color" in metrics:
        path = target("banding")
        render.render_banding(ctx.work_img, ctx.banding_mask, metrics["color"], path)
        artifacts["banding_map"] = str(path)

    if "sharpness" in maps:
        path = target("sharpness")
        render.render_sharpness(cache.luma_f32, path)
        artifacts["sharpness"] = str(path)

    if "light_flow" in maps and "tonal_and_light" in metrics:
        path = target("light_flow")
        render.render_light_flow(cache.luma_u8, metrics, path)
        artifacts["light_flow"] = str(path)

    if "binary_entropy" in maps and "tonal_and_light" in metrics:
        path = target("binary_entropy")
        render.render_binary_entropy(cache.luma_u8, ctx.otsu_threshold, metrics, path)
        artifacts["binary_entropy"] = str(path)

    if "diff" in maps and ctx.pixel_diff_map is not None and "pixel_diff_vs_ref" in metrics:
        path = target("diff")
        render.render_diff_map(ctx.pixel_diff_map, metrics["pixel_diff_vs_ref"], path)
        artifacts["diff_map"] = str(path)

    if "roi" in maps and metrics.get("roi") is not None:
        path = target("roi")
        render.render_roi_overlay(
            ctx.work_img, metrics["roi"], path, exclude_rects_pct=metrics.get("exclude_rects_pct")
        )
        artifacts["roi"] = str(path)

    reference = ctx.reference
    if (
        "before_after" in maps
        and ctx.mode == "comparison"
        and ctx.index > 0
        and reference.arr is not None
        and reference.metrics is not None
    ):
        path = target("before_after")
        render.render_before_after(
            Image.fromarray(reference.arr, mode="RGB"),
            ctx.work_img,
            reference.metrics,
            metrics,
            path,
            lang=args.lang,
            exclude_rects_pct=metrics.get("exclude_rects_pct"),
        )
        artifacts["before_after"] = str(path)

    if "luminance" in maps:
        from via.visualization.maps import render_luminance

        path = target("luminance")
        render_luminance(cache.luma_f32, path, colormap=options.colormap, invalid=ctx.exclude_mask)
        artifacts["luminance"] = str(path)

    if ctx.edge_data is not None:
        _render_edge_maps(ctx, target, artifacts)

    _render_v4_maps(ctx, target, artifacts)
    _render_distribution_maps(ctx, target, artifacts)
    _render_structure_maps(ctx, target, artifacts)
    _render_look_maps(ctx, target, artifacts)

    if artifacts:
        metrics["artifacts"] = artifacts


def _render_edge_maps(ctx: ImageContext, target: Callable[[str], Path], artifacts: dict[str, str]) -> None:
    from via.visualization import maps as draw

    options, data, result = ctx.options, ctx.edge_data, ctx.metrics["edges"]
    assert data is not None
    wanted = options.requested_maps

    if "edges" in wanted:
        path = target("edges")
        draw.render_edge_mask(data["edges"], path, thresholds=options.edge_thresholds)
        artifacts["edges"] = str(path)

    if "edge_magnitude" in wanted:
        path = target("edge_magnitude")
        draw.render_edge_magnitude(
            data["magnitude"], path, operator=options.edge_operator, colormap=options.colormap,
            invalid=ctx.exclude_mask,
        )
        artifacts["edge_magnitude"] = str(path)

    if "edge_orientation" in wanted:
        path = target("edge_orientation")
        draw.render_edge_orientation(data, path)
        artifacts["edge_orientation"] = str(path)

    if "edge_density" in wanted:
        path = target("edge_density")
        size = (ctx.work_img.width, ctx.work_img.height)
        draw.render_edge_density(result["density_grid_pct"], size, path, colormap=options.colormap)
        artifacts["edge_density"] = str(path)

    if "edge_diff" in wanted and data.get("difference") is not None:
        path = target("edge_diff")
        difference = data["difference"]
        draw.render_edge_diff(difference["base_luma"], difference, path)
        artifacts["edge_diff"] = str(path)


def _render_distribution_maps(ctx: ImageContext, target: Callable[[str], Path], artifacts: dict[str, str]) -> None:
    """Tone and color maps, for the results that exist."""
    wanted, colormap = ctx.options.requested_maps, ctx.options.colormap
    tone, chroma = ctx.metrics.get("tone") or {}, ctx.metrics.get("chroma") or {}
    if not (tone.get("measurable") or chroma.get("measurable") or ctx.ssim_data is not None):
        return
    from via.visualization import color_maps as draw

    jobs: list[tuple[str, bool, Callable[[Path], object]]] = [
        ("local_contrast", bool(tone.get("measurable")),
         lambda path: draw.render_local_contrast(ctx.cache.luma_f32, path, colormap=colormap, exclude=ctx.exclude_mask)),
        ("tone_histogram", bool(tone.get("measurable")), lambda path: draw.render_tone_histogram(tone, path)),
        ("saturation", bool(chroma.get("measurable")),
         lambda path: draw.render_saturation(ctx.arr, path, colormap=colormap, invalid=ctx.exclude_mask)),
        ("hue", bool(chroma.get("measurable")), lambda path: draw.render_hue(chroma, path)),
        ("palette", bool(chroma.get("measurable")), lambda path: draw.render_palette(chroma, path)),
        ("color_diff", ctx.color_diff is not None,
         lambda path: draw.render_color_difference(ctx.color_diff, path, colormap=colormap)),
        ("ssim_map", ctx.ssim_data is not None,
         lambda path: draw.render_ssim(ctx.ssim_data, path, colormap=colormap)),
    ]
    for name, possible, write in jobs:
        if name in wanted and possible:
            path = target(name)
            write(path)
            artifacts[name] = str(path)


def _render_structure_maps(ctx: ImageContext, target: Callable[[str], Path], artifacts: dict[str, str]) -> None:
    data, wanted = ctx.structure_data, ctx.options.requested_maps
    if not data or not data["noise"].size:
        return
    from via.visualization import inspection_maps as draw

    colormap = ctx.options.colormap
    jobs = [
        ("noise_map", lambda path: draw.render_noise(data["noise"], ctx.arr.shape[:2], path, colormap=colormap)),
        ("complexity_map",
         lambda path: draw.render_complexity(data["complexity"], ctx.arr.shape[:2], path, colormap=colormap)),
        ("edge_types", lambda path: draw.render_edge_kinds(
            ctx.arr, data["kinds"], ctx.metrics["structure"]["edge_kinds"]["gaps"], path)),
    ]
    for name, write in jobs:
        if name in wanted:
            path = target(name)
            write(path)
            artifacts[name] = str(path)


def _render_look_maps(ctx: ImageContext, target: Callable[[str], Path], artifacts: dict[str, str]) -> None:
    look, wanted, lang = ctx.metrics.get("look") or {}, ctx.options.requested_maps, ctx.options.args.lang
    if "value_study" in wanted and look.get("measurable"):
        from via.visualization.look_maps import render_value_study

        artifacts["value_study"] = str(render_value_study(ctx.arr, look, target("value_study"), exclude=ctx.exclude_mask, lang=lang))
    if "look_layers" in wanted and ctx.look_layers is not None:
        from via.visualization.look_maps import render_layers

        artifacts["look_layers"] = str(render_layers(ctx.look_layers, ctx.metrics["look_change"], target("look_layers"), lang=lang))


def _render_v4_maps(ctx: ImageContext, target: Callable[[str], Path], artifacts: dict[str, str]) -> None:
    """Frequency, region and registration maps, for the results that exist."""
    options, metrics, reference = ctx.options, ctx.metrics, ctx.reference
    wanted = options.requested_maps
    spectrum = metrics.get("frequency") or {}
    has_registration = (metrics.get("registration") or {}).get("applied") and ctx.pair is not None
    if not (spectrum.get("measurable") or ctx.region_masks or has_registration):
        return
    from via.visualization import maps as draw

    if spectrum.get("measurable"):
        if "spectrum" in wanted:
            path = target("spectrum")
            draw.render_spectrum(ctx.cache.luma_f32, path, colormap=options.colormap, invalid=ctx.exclude_mask)
            artifacts["spectrum"] = str(path)
        if "radial_spectrum" in wanted:
            path = target("radial_spectrum")
            first = reference.frequency if ctx.index > 0 else None
            draw.render_radial_profile(spectrum, first, path)
            artifacts["radial_spectrum"] = str(path)
        if "frequency_grid" in wanted:
            path = target("frequency_grid")
            size = (ctx.work_img.width, ctx.work_img.height)
            draw.render_frequency_grid(spectrum["high_share_grid_pct"], size, path, colormap=options.colormap)
            artifacts["frequency_grid"] = str(path)

    if "regions" in wanted and ctx.region_masks:
        path = target("regions")
        # Regions of a registered or shifted candidate are drawn where they were measured.
        base = ctx.arr
        if ctx.mode == "comparison" and ctx.index > 0 and ctx.diff_allowed:
            from via.pipeline.pairs import in_reference_frame

            base, _, covered = in_reference_frame(ctx)
            # Outside the candidate there is nothing to show.
            base = np.where(covered[..., None], base, 0).astype(np.uint8)
        draw.render_regions(base, ctx.region_masks, path)
        artifacts["regions"] = str(path)

    if "registration" in wanted and has_registration:
        path = target("registration")
        draw.render_registration(ctx.pair.ref_rgb, ctx.pair.cand_rgb, metrics["registration"], path)
        artifacts["registration"] = str(path)
