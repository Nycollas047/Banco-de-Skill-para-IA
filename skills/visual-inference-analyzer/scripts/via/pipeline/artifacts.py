"""PNG maps for one image. Imported only when maps were requested, so the renderer stays unloaded."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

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

    if "zoom_check" in maps:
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
