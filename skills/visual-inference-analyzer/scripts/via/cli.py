"""Streaming CLI orchestration for Visual Inference Analyzer v2.0."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, NoReturn, Sequence

import numpy as np
from PIL import Image

from via import __version__
from via.analyzers.fidelity import (
    check_geometric_parity,
    compute_pixel_diff,
    compute_relative_inference,
    evaluate_oversharpening_warnings,
)
from via.analyzers.photometric import compute_light_entropy_color
from via.analyzers.sharpness import compute_oversharpening
from via.analyzers.spatial import (
    compute_interest_points_per_mp,
    compute_roi_analysis,
    compute_spatial_grid,
    detect_interest_points,
)
from via.core import (
    ALPHA_MATTE_COLORS,
    DEFAULT_ANALYSIS_WIDTH,
    DEFAULT_MAX_MEGAPIXELS,
    FeatureCache,
    VIAError,
    ValidationError,
    atomic_write_json,
    compute_target_size,
    dumps_strict_json,
    letterbox_to_size,
    load_and_prepare_image,
    parse_analysis_width,
    parse_crop,
    parse_grid,
    parse_max_megapixels,
    parse_roi_spec,
    resize_image_safe,
    resolve_output_path,
)
from via.diagnostics import SUPPORTED_STYLES, build_diagnostics

ALL_ANALYZERS = ("spatial", "photometric", "sharpness", "fidelity", "roi")
ALL_MAPS = ("heatmap", "zoom_check", "keypoints", "light_flow", "binary_entropy", "diff", "roi")
DEFAULT_MAPS = ("heatmap", "zoom_check")
EXTRA_MAPS = ("keypoints", "light_flow", "binary_entropy", "diff")


class _StructuredArgumentParser(argparse.ArgumentParser):
    """ArgumentParser raising ValidationError instead of exiting raw so --json errors stay valid JSON."""

    def error(self, message: str) -> NoReturn:
        raise ValidationError("invalid_arguments", message)


def parse_analyzers(spec: str) -> set[str]:
    """Parse comma-separated --analyzers list."""
    raw = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if not raw or "all" in raw:
        return set(ALL_ANALYZERS)
    unknown = [tok for tok in raw if tok not in ALL_ANALYZERS]
    if unknown:
        raise ValidationError(
            "invalid_analyzers",
            f"Unknown analyzer(s): {', '.join(unknown)}. Valid: all, {', '.join(ALL_ANALYZERS)}.",
            {"unknown": unknown},
        )
    return set(raw)


def parse_maps(spec: str | None, extra_maps: bool, no_overlay: bool, has_out_dir: bool) -> set[str]:
    """Resolve requested output maps with backward-compatible --extra-maps and --no-overlay."""
    if no_overlay or not has_out_dir:
        return set()
    if spec is None:
        selected = set(DEFAULT_MAPS)
        if extra_maps:
            selected.update(EXTRA_MAPS)
        return selected

    raw = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if not raw or raw == ["none"] or raw == ["off"]:
        return set()
    if "all" in raw:
        return set(ALL_MAPS)

    selected: set[str] = set()
    for tok in raw:
        if tok == "default":
            selected.update(DEFAULT_MAPS)
        elif tok == "diff_map":
            selected.add("diff")
        elif tok in ALL_MAPS:
            selected.add(tok)
        else:
            raise ValidationError(
                "invalid_maps",
                f"Unknown map(s): {tok!r}. Valid: default, all, none, {', '.join(ALL_MAPS)}.",
                {"map": tok},
            )
    if extra_maps:
        selected.update(EXTRA_MAPS)
    return selected


def _build_parser() -> _StructuredArgumentParser:
    parser = _StructuredArgumentParser(
        prog="analyze_visual_inference.py",
        description=(
            f"Visual Inference Analyzer v{__version__} (pure NumPy + Pillow: spatial density, "
            "Harris interest points, directional oversharpening & noise separation, photometric/Otsu, "
            "lightweight ROI, A/B fidelity & SSIM-lite, 5-layer diagnostics)."
        ),
    )
    parser.add_argument(
        "images",
        nargs="+",
        type=Path,
        help="One or more image paths. First image is the 100%% reference in Mode B comparison.",
    )
    parser.add_argument(
        "--grid",
        type=str,
        default="16x9",
        help="Grid dimensions COLSxROWS (2x2..64x64, default: 16x9; 12x9 for 4:3).",
    )
    parser.add_argument(
        "--analysis-width",
        type=str,
        default=str(DEFAULT_ANALYSIS_WIDTH),
        help="Max analysis dimension in px (0 = native viewport, or >= 64; default: 1280).",
    )
    parser.add_argument(
        "--auto-trim-bars",
        action="store_true",
        help="Automatically trim black letterbox/pillarbox bars after any --crop.",
    )
    parser.add_argument(
        "--crop",
        type=str,
        default=None,
        help="Crop outer edges by finite percentages 'top,right,bottom,left' (e.g., '10,0,13,0').",
    )
    parser.add_argument(
        "--analyzers",
        type=str,
        default="all",
        help=f"Comma-separated analyzers to run (default: all; options: {', '.join(ALL_ANALYZERS)}).",
    )
    parser.add_argument(
        "--roi",
        type=str,
        default="auto",
        help="ROI analysis mode: off|auto|thirds|x,y,w,h (percentages, default: auto).",
    )
    parser.add_argument(
        "--style",
        type=str,
        choices=SUPPORTED_STYLES,
        default="auto",
        help="Art/rendering style prior for style-aware diagnostics (default: auto).",
    )
    parser.add_argument(
        "--align-mode",
        type=str,
        choices=("error", "letterbox", "stretch"),
        default="error",
        help="Mode B alignment when aspect ratios differ >2%% (default: error).",
    )
    parser.add_argument(
        "--alpha-bg",
        type=str,
        choices=tuple(ALPHA_MATTE_COLORS.keys()),
        default="gray",
        help="Matte background color for alpha-compositing transparent inputs (default: gray).",
    )
    parser.add_argument(
        "--max-megapixels",
        type=str,
        default=str(DEFAULT_MAX_MEGAPIXELS),
        help=f"Safety cap for input image megapixels before decode (default: {DEFAULT_MAX_MEGAPIXELS}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Directory to save visual overlay maps.",
    )
    parser.add_argument(
        "--maps",
        type=str,
        default=None,
        help=f"Selective maps to render in --out-dir (default: heatmap,zoom_check; options: all,none,{','.join(ALL_MAPS)}).",
    )
    parser.add_argument(
        "--extra-maps",
        action="store_true",
        help="Backward-compatible alias adding keypoints, light_flow, binary_entropy, and diff maps.",
    )
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Skip generating all PNG overlays even if --out-dir is set.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in --out-dir instead of appending collision-safe suffixes.",
    )
    parser.add_argument(
        "--lang",
        type=str,
        choices=("pt", "en"),
        default="pt",
        help="Display label language for legacy risk/temperature labels (default: pt for v1.2 compat; en available).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print strict JSON output only (allow_nan=False).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Atomically write strict JSON output to this file path.",
    )
    return parser


def _print_error(err: VIAError, as_json: bool) -> int:
    if as_json:
        print(dumps_strict_json({"error": err.to_dict()}))
    else:
        print(f"Error [{err.code}]: {err.message}", file=sys.stderr)
    return 1


def _print_text_report(
    payload: dict[str, Any],
    grid_spec: tuple[int, int],
) -> None:
    mode = payload["mode"]
    ar = payload["analysis_resolution"]
    print(f"=== Visual Inference Analysis v{__version__} ({mode.upper()}) ===")
    print(
        f"Reference analysis canvas: {ar['width']}x{ar['height']} | "
        f"Grid: {grid_spec[0]}x{grid_spec[1]} | Style: {payload['style']}\n"
    )
    for idx, item in enumerate(payload["results"], 1):
        nr = item["native_resolution"]
        tag = " [REFERENCE]" if item.get("is_reference") else ""
        print(f"[{idx}] {item['name']}{tag}")
        print(f"  File resolution   : {nr['width']}x{nr['height']} ({nr['megapixels']} MP, {item['format']}, {item['color_mode']})")
        if "effective_viewport" in item:
            ev = item["effective_viewport"]
            print(f"  Effective viewport: {ev['width']}x{ev['height']} ({ev['megapixels']} MP)")
        if "weighted_detail_macro_pct" in item:
            macro = item["weighted_detail_macro_pct"]
            print(
                f"  Weighted details  : Ultra/Alto {macro['Ultra / Alto']:.2f}% | "
                f"Medianos {macro['Medianos']:.2f}% | Baixos {macro['Baixos']:.2f}% | "
                f"Gini {item.get('detail_gini', 0.0):.2f} | C/P {item.get('center_periphery_ratio', 1.0):.2f}x"
            )
            print(f"  Sparse cells      : {item['sparse_cells_pct']:.2f}% (Ultra Baixo + Pouco Visível)")
            ip_str = f"  Interest points   : {item['interest_points']:,} ({item.get('interest_points_per_mp', 0.0):,.0f}/MP)"
            if "relative_inference_pct" in item:
                rel = item["relative_inference_pct"]
                delta = item["negative_inference_delta_pct"]
                if rel is not None and delta is not None:
                    ip_str += f" ({rel:.2f}%, delta {delta:+.2f}%)"
                else:
                    ip_str += " (undefined: ref has 0 points)"
            print(ip_str)
        if "pixel_diff_vs_ref" in item:
            dm = item["pixel_diff_vs_ref"]
            if not dm.get("pixel_diff_valid", True):
                print(f"  Pixel diff vs ref : INVALID ({dm.get('warning', 'geometric mismatch')})")
            else:
                psnr_s = "inf" if dm.get("psnr_infinite") else f"{dm['psnr_db']} dB"
                print(
                    f"  Pixel diff vs ref : PSNR {psnr_s} | MAE {dm['mae_0_255']} "
                    f"(Y:{dm['mae_luma_0_255']} C:{dm['mae_chroma_0_255']}) | "
                    f"SSIM {dm.get('ssim_lite')} | changed(>5%) {dm['changed_pixels_over_5pct']}%"
                )
        if "oversharpening" in item:
            os_i = item["oversharpening"]
            print(
                f"  Oversharpening    : {os_i['risk_level']} (score {os_i['score']}, "
                f"HF/grad {os_i['hf_gradient_ratio']}, overshoot {os_i['overshoot_edge_pct']}%, "
                f"clip {os_i['edge_clip_pct']}%)"
            )
            print(
                f"  Noise vs detail   : sigma {os_i['estimated_noise_sigma']:.4f} "
                f"({os_i['estimated_noise_sigma_255']:.2f}/255) | coherence {os_i['edge_coherence']:.3f} | "
                f"noise_dominated={os_i['noise_dominated']}"
            )
            if "note" in os_i:
                print(f"  Edge note         : {os_i['note']}")
        if item.get("oversharpening_inflation_warning"):
            print("  WARNING           : Higher detail/point score appears inflated by oversharpening — inspect native zoom crop!")
        if item.get("upscaled_oversharpening_warning"):
            print("  WARNING           : Upscaled output shows elevated oversharpening halos — inspect native zoom crop!")
        if "tonal_and_light" in item:
            td = item["tonal_and_light"]
            lz = td["light_flow_zones_pct"]
            flags_str = f" | flags: {', '.join(td['flags'])}" if td["flags"] else ""
            print(
                f"  Light & entropy   : entropy {td['entropy_bits']:.2f} bits | key={td['key_type']} | "
                f"bright(Otsu>{td['otsu_threshold']}, eta={td['otsu_bimodality_eta']:.2f}) {td['binary_bright_pct']:.1f}% | "
                f"zones S:{lz['shadows']:.1f}% M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%"
            )
            print(
                f"  Tonal & color     : contrast {td['effective_contrast_p95_p05']:.3f} | "
                f"blk {td['crushed_blacks_pct']:.2f}% | wht {td['blown_highlights_pct']:.2f}% | "
                f"temp {td['color_temperature']} (norm {td['normalized_warmth_index']:+.3f}, spread {td['warm_cool_spread']:.3f}) | "
                f"sat {td['mean_saturation']:.3f}{flags_str}"
            )
        if "roi" in item and item["roi"] is not None:
            r = item["roi"]
            d = r["roi_vs_bg_deltas"]
            print(
                f"  ROI ({r['mode']:6s})      : box% {r['box_pct']} | detail ratio {d['detail_density_ratio']:.2f}x | "
                f"HUD suspected={r['suspected_hud_or_overlay_contamination']}"
            )
        if "diagnostics" in item:
            conf = item["diagnostics"]["confidence"]
            diags = item["diagnostics"]["probable_diagnoses"]
            print(f"  Confidence        : {conf['level']} ({conf['score']:.2f}) | Diagnoses: {len(diags)}")
            for d_item in diags:
                print(f"    - [{d_item['severity']}] {d_item['id']}: {d_item['hypothesis']}")
        if item.get("validation_warnings"):
            for w_msg in item["validation_warnings"]:
                print(f"  Warning           : {w_msg}")
        if "artifacts" in item:
            for k, v in item["artifacts"].items():
                print(f"  Artifact ({k:14s}): {v}")
        print()


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the Visual Inference Analyzer CLI pipeline with streaming low-RAM processing."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = "--json" in raw_argv

    try:
        parser = _build_parser()
        args = parser.parse_args(raw_argv)
        wants_json = bool(args.json)

        grid_cols, grid_rows = parse_grid(args.grid)
        analysis_width = parse_analysis_width(args.analysis_width)
        max_megapixels = parse_max_megapixels(args.max_megapixels)
        crop_pct = parse_crop(args.crop) if args.crop is not None else None
        roi_mode, roi_box_pct = parse_roi_spec(args.roi)
        analyzers = parse_analyzers(args.analyzers)

        # Validate --out-dir upfront if provided (so a file at out_dir fails cleanly before heavy work)
        if args.out_dir is not None and not args.no_overlay:
            if args.out_dir.exists() and not args.out_dir.is_dir():
                raise ValidationError(
                    "invalid_out_dir",
                    f"--out-dir path exists and is not a directory: {args.out_dir}",
                    {"out_dir": str(args.out_dir)},
                )

        requested_maps = parse_maps(
            args.maps,
            extra_maps=args.extra_maps,
            no_overlay=args.no_overlay,
            has_out_dir=args.out_dir is not None,
        )

        global_warnings: list[str] = []
        if (args.extra_maps or args.maps) and args.out_dir is None:
            global_warnings.append(
                "--extra-maps/--maps specified without --out-dir; no PNG overlays will be written."
            )

        # Lazy-import render module ONLY when PNG overlays are actually requested
        render_mod = None
        if requested_maps:
            from via import render as render_mod

        mode = "comparison" if len(args.images) > 1 else "single"
        results: list[dict[str, Any]] = []

        # Reference state retained across streaming loop in Mode B (compact uint8 + optional float32 luma)
        ref_viewport_size: tuple[int, int] | None = None
        ref_target_size: tuple[int, int] | None = None
        ref_arr: np.ndarray | None = None
        ref_luma: np.ndarray | None = None
        ref_metrics: dict[str, Any] | None = None

        for idx, img_p in enumerate(args.images):
            viewport_img, prep_meta = load_and_prepare_image(
                img_p,
                auto_trim=args.auto_trim_bars,
                crop_pct=crop_pct,
                alpha_bg=args.alpha_bg,
                max_megapixels=max_megapixels,
            )
            vp_size = viewport_img.size
            item_warnings: list[str] = list(prep_meta.get("validation_warnings", []))
            if idx == 0 and global_warnings:
                item_warnings.extend(global_warnings)

            # Determine analysis target size & Mode B geometric alignment
            parity_info: dict[str, Any] | None = None
            diff_allowed = False
            if idx == 0:
                ref_viewport_size = vp_size
                ref_target_size = compute_target_size(vp_size[0], vp_size[1], analysis_width)
                work_img = resize_image_safe(viewport_img, ref_target_size)
            else:
                assert ref_viewport_size is not None and ref_target_size is not None
                parity_info = check_geometric_parity(ref_viewport_size, vp_size, tolerance=0.02)
                if not parity_info["geometric_mismatch"]:
                    work_img = resize_image_safe(viewport_img, ref_target_size)
                    diff_allowed = True
                elif args.align_mode == "error":
                    # Preserve candidate's own aspect ratio for unwarped single-image metrics
                    cand_target = compute_target_size(vp_size[0], vp_size[1], analysis_width)
                    work_img = resize_image_safe(viewport_img, cand_target)
                    diff_allowed = False
                    item_warnings.append(
                        f"Geometric aspect-ratio mismatch vs reference ({parity_info['aspect_ratio_delta_pct']:.2f}% > 2.0%, "
                        f"ref={ref_viewport_size[0]}x{ref_viewport_size[1]} vs cand={vp_size[0]}x{vp_size[1]}): "
                        "refused silent stretched pixel diff (--align-mode error). "
                        "Use matching --crop/--auto-trim-bars or --align-mode letterbox|stretch."
                    )
                elif args.align_mode == "letterbox":
                    work_img = letterbox_to_size(viewport_img, ref_target_size, fill=(0, 0, 0))
                    diff_allowed = True
                    item_warnings.append(
                        f"Geometric mismatch ({parity_info['aspect_ratio_delta_pct']:.2f}%): "
                        "candidate letterboxed onto reference canvas (--align-mode letterbox); black borders affect diff."
                    )
                else:  # stretch
                    work_img = resize_image_safe(viewport_img, ref_target_size)
                    diff_allowed = True
                    item_warnings.append(
                        f"Geometric mismatch ({parity_info['aspect_ratio_delta_pct']:.2f}%): "
                        "candidate stretched onto reference canvas (--align-mode stretch); pixel diff reflects geometric distortion."
                    )

            arr = np.asarray(work_img, dtype=np.uint8)
            cache = FeatureCache(arr)

            metrics: dict[str, Any] = {
                "file": str(img_p),
                "name": img_p.name,
                **prep_meta,
                "analysis_resolution": {"width": work_img.width, "height": work_img.height},
            }

            cells_matrix: list[list[dict[str, Any]]] | None = None
            ip_pts = np.empty((0, 3), dtype=np.float32)
            otsu_t = 128

            # 1. Spatial analyzer
            sparse_pct: float | None = None
            if "spatial" in analyzers:
                need_cells = "heatmap" in requested_maps
                sp_metrics, cells_matrix, sp_warnings = compute_spatial_grid(
                    cache.tracker_mask,
                    grid_cols,
                    grid_rows,
                    need_cells_matrix=need_cells,
                )
                item_warnings.extend(sp_warnings)
                ip_count, ip_pts = detect_interest_points(cache.luma_f32)
                metrics.update(sp_metrics)
                metrics["interest_points"] = ip_count
                metrics["interest_points_per_mp"] = compute_interest_points_per_mp(
                    ip_count, work_img.width, work_img.height
                )
                sparse_pct = sp_metrics["sparse_cells_pct"]

            # 2. Sharpness & noise-vs-detail analyzer
            if "sharpness" in analyzers:
                metrics["oversharpening"] = compute_oversharpening(
                    cache.luma_f32,
                    cache.grad_mag,
                    cache.lap,
                    gx=cache.gx,
                    gy=cache.gy,
                    viewport_size=vp_size,
                    lang=args.lang,
                )

            # 3. Photometric & tonal analyzer
            if "photometric" in analyzers:
                tonal, otsu_t = compute_light_entropy_color(
                    arr,
                    cache.luma_f32,
                    luma_u8=cache.luma_u8,
                    sparse_cells_pct=sparse_pct,
                    lang=args.lang,
                )
                metrics["tonal_and_light"] = tonal

            # 4. Lightweight ROI analyzer
            if "roi" in analyzers and roi_mode != "off":
                metrics["roi"] = compute_roi_analysis(
                    arr,
                    cache.luma_f32,
                    cache.grad_mag,
                    cache.lap,
                    cache.tracker_mask,
                    roi_mode=roi_mode,
                    roi_box_pct=roi_box_pct,
                )
            elif roi_mode == "off":
                metrics["roi"] = None

            # 5. Mode B Fidelity analyzer
            per_px_diff: np.ndarray | None = None
            if mode == "comparison" and "fidelity" in analyzers:
                metrics["is_reference"] = idx == 0
                if idx == 0:
                    ref_metrics = metrics
                    ref_arr = arr.copy()
                    ref_luma = cache.luma_f32.copy()
                    if "interest_points" in metrics:
                        rel_pct, delta_pct, rel_warn = compute_relative_inference(
                            metrics["interest_points"], metrics["interest_points"], 0
                        )
                        metrics["relative_inference_pct"] = rel_pct
                        metrics["negative_inference_delta_pct"] = delta_pct
                        if rel_warn:
                            item_warnings.append(rel_warn)
                    metrics["oversharpening_inflation_warning"] = False
                    metrics["upscaled_oversharpening_warning"] = False
                else:
                    assert ref_metrics is not None and ref_arr is not None and parity_info is not None
                    if "interest_points" in metrics and "interest_points" in ref_metrics:
                        rel_pct, delta_pct, rel_warn = compute_relative_inference(
                            ref_metrics["interest_points"], metrics["interest_points"], idx
                        )
                        metrics["relative_inference_pct"] = rel_pct
                        metrics["negative_inference_delta_pct"] = delta_pct
                        if rel_warn:
                            item_warnings.append(rel_warn)

                    if diff_allowed:
                        assert ref_target_size is not None and ref_viewport_size is not None
                        native_exact = (
                            not parity_info["geometric_mismatch"]
                            and ref_viewport_size == vp_size == ref_target_size
                        )
                        diff_m, per_px_diff = compute_pixel_diff(
                            ref_arr,
                            arr,
                            ref_luma=ref_luma,
                            cand_luma=cache.luma_f32,
                            need_diff_map=("diff" in requested_maps),
                            compute_ssim=True,
                            native_pixel_exact=native_exact,
                        )
                        diff_m["geometric_mismatch"] = parity_info["geometric_mismatch"]
                        diff_m["align_mode"] = args.align_mode
                        diff_m["aspect_ratio_delta_pct"] = parity_info["aspect_ratio_delta_pct"]
                        if parity_info["geometric_mismatch"]:
                            diff_m["warning"] = (
                                f"Aspect ratio differs by {parity_info['aspect_ratio_delta_pct']:.2f}%; "
                                f"aligned using --align-mode {args.align_mode}."
                            )
                        metrics["pixel_diff_vs_ref"] = diff_m
                    else:
                        metrics["pixel_diff_vs_ref"] = {
                            "pixel_diff_valid": False,
                            "geometric_mismatch": True,
                            "native_pixel_exact": False,
                            "align_mode": args.align_mode,
                            "aspect_ratio_delta_pct": parity_info["aspect_ratio_delta_pct"],
                            "mae_0_255": None,
                            "mae_luma_0_255": None,
                            "mae_chroma_0_255": None,
                            "psnr_db": None,
                            "psnr_infinite": False,
                            "ssim_lite": None,
                            "changed_pixels_over_5pct": None,
                            "changed_pixels_pct": None,
                            "warning": (
                                f"Refused silent stretched pixel diff: aspect ratio differs by "
                                f"{parity_info['aspect_ratio_delta_pct']:.2f}% (>2%)."
                            ),
                        }

                    inf_warn, up_warn = evaluate_oversharpening_warnings(ref_metrics, metrics, idx)
                    metrics["oversharpening_inflation_warning"] = inf_warn
                    metrics["upscaled_oversharpening_warning"] = up_warn

            metrics["validation_warnings"] = item_warnings
            metrics["diagnostics"] = build_diagnostics(metrics, style=args.style, mode=mode)

            # Streaming map rendering (immediately save and free buffers before next image!)
            if requested_maps and render_mod is not None and args.out_dir is not None:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{idx + 1:02d}_{img_p.stem}"
                artifacts: dict[str, str] = {}

                if "heatmap" in requested_maps and cells_matrix is not None:
                    hm_path = resolve_output_path(args.out_dir, f"{stem}_heatmap.png", args.overwrite)
                    render_mod.render_heatmap(work_img, cells_matrix, metrics, hm_path)
                    artifacts["heatmap"] = str(hm_path)

                if "zoom_check" in requested_maps:
                    zm_path = resolve_output_path(args.out_dir, f"{stem}_zoom_check.png", args.overwrite)
                    # Native cropped viewport (NOT downsampled work_img!)
                    render_mod.render_zoom_crop(viewport_img, metrics, zm_path)
                    artifacts["zoom_check"] = str(zm_path)

                if "keypoints" in requested_maps and "interest_points" in metrics:
                    kp_path = resolve_output_path(args.out_dir, f"{stem}_keypoints.png", args.overwrite)
                    render_mod.render_keypoints(work_img, ip_pts, metrics, kp_path)
                    artifacts["keypoints"] = str(kp_path)

                if "light_flow" in requested_maps and "tonal_and_light" in metrics:
                    lf_path = resolve_output_path(args.out_dir, f"{stem}_light_flow.png", args.overwrite)
                    render_mod.render_light_flow(cache.luma_u8, metrics, lf_path)
                    artifacts["light_flow"] = str(lf_path)

                if "binary_entropy" in requested_maps and "tonal_and_light" in metrics:
                    be_path = resolve_output_path(args.out_dir, f"{stem}_binary_entropy.png", args.overwrite)
                    render_mod.render_binary_entropy(cache.luma_u8, otsu_t, metrics, be_path)
                    artifacts["binary_entropy"] = str(be_path)

                if "diff" in requested_maps and per_px_diff is not None and "pixel_diff_vs_ref" in metrics:
                    df_path = resolve_output_path(args.out_dir, f"{stem}_diff.png", args.overwrite)
                    render_mod.render_diff_map(per_px_diff, metrics["pixel_diff_vs_ref"], df_path)
                    artifacts["diff_map"] = str(df_path)

                if "roi" in requested_maps and metrics.get("roi") is not None:
                    roi_path = resolve_output_path(args.out_dir, f"{stem}_roi.png", args.overwrite)
                    render_mod.render_roi_overlay(work_img, metrics["roi"], roi_path)
                    artifacts["roi"] = str(roi_path)

                if artifacts:
                    metrics["artifacts"] = artifacts

            results.append(metrics)

            # Release per-image heavy arrays immediately for O(1) multi-image RAM
            cache.release()
            del viewport_img, work_img, arr, cells_matrix, ip_pts, per_px_diff

        # Release Mode B reference arrays once loop finishes
        del ref_arr, ref_luma

        assert ref_target_size is not None
        payload: dict[str, Any] = {
            "version": __version__,
            "mode": mode,
            "style": args.style,
            "analyzers": sorted(analyzers),
            "analysis_resolution": {"width": ref_target_size[0], "height": ref_target_size[1]},
            "results": results,
        }

        if args.json_out is not None:
            atomic_write_json(payload, args.json_out)

        if args.json:
            print(dumps_strict_json(payload))
            return 0

        _print_text_report(payload, (grid_cols, grid_rows))
        return 0

    except VIAError as err:
        return _print_error(err, as_json=wants_json)
    except OSError as exc:
        return _print_error(VIAError("io_error", str(exc)), as_json=wants_json)
    except ValueError as exc:
        return _print_error(VIAError("value_error", str(exc)), as_json=wants_json)
    except Exception as exc:
        return _print_error(
            VIAError("internal_error", f"Unexpected error: {exc}"),
            as_json=wants_json,
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Primary programmatic entrypoint returning process exit code."""
    return run_cli(argv)


def entrypoint() -> None:
    """Console script entrypoint."""
    raise SystemExit(main())
