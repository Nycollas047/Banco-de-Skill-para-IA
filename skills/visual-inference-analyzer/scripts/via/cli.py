"""Streaming CLI orchestration for Visual Inference Analyzer v2.0."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Callable, NoReturn, Sequence

import numpy as np
from PIL import Image

from via import __version__
from via.analyzers.comparability import assess_comparability, region_differences
from via.environment import load_environment
from via.evidence import SCHEMA_VERSION, build_report, query, summarize
from via.input_quality import assess_input
from via.analyzers.color import analyze_color
from via.analyzers.fidelity import (
    check_geometric_parity,
    compute_pixel_diff,
    compute_relative_inference,
    evaluate_oversharpening_warnings,
)
from via.analyzers.fps import analyze_fps_csv
from via.analyzers.hdr import analyze_hdr
from via.analyzers.photometric import analyze_neutral_sample, compute_light_entropy_color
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
    build_exclude_mask,
    compute_target_size,
    dumps_strict_json,
    letterbox_to_size,
    load_and_prepare_image,
    parse_analysis_width,
    parse_crop,
    parse_exclude_rects,
    parse_grid,
    parse_max_megapixels,
    parse_neutral_sample,
    parse_roi_spec,
    resize_image_safe,
    resolve_output_path,
)
from via.diagnostics import SUPPORTED_STYLES, build_diagnostics, build_fps_diagnostics

DEFAULT_ANALYZERS = ("spatial", "photometric", "sharpness", "fidelity", "roi", "color")
ALL_ANALYZERS = ("spatial", "photometric", "sharpness", "fidelity", "roi", "color", "hdr")
ALL_MAPS = (
    "heatmap",
    "zoom_check",
    "keypoints",
    "light_flow",
    "binary_entropy",
    "diff",
    "roi",
    "before_after",
    "clipping",
    "sharpness",
)
DEFAULT_MAPS = ("heatmap", "zoom_check")
EXTRA_MAPS = ("keypoints", "light_flow", "binary_entropy", "diff")

_HDR_AUTO_SUFFIXES = frozenset({".avif", ".heif", ".heic", ".jxr", ".exr", ".hdr"})


def _should_auto_check_hdr(image_path: Path, prep_meta: dict[str, Any]) -> bool:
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


class _StructuredArgumentParser(argparse.ArgumentParser):
    """ArgumentParser raising ValidationError instead of exiting raw so --json errors stay valid JSON."""

    def error(self, message: str) -> NoReturn:
        raise ValidationError("invalid_arguments", message)


def _supports_kwarg(fn: Callable[..., Any], kwarg: str) -> bool:
    """Return True if callable accepts the given keyword argument."""
    try:
        sig = inspect.signature(fn)
        return kwarg in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        return False


def parse_analyzers(spec: str) -> tuple[set[str], bool]:
    """Parse comma-separated --analyzers list. Returns (selected_set, is_default_all)."""
    raw = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if not raw or "all" in raw:
        return set(DEFAULT_ANALYZERS), True
    unknown = [tok for tok in raw if tok not in ALL_ANALYZERS]
    if unknown:
        raise ValidationError(
            "invalid_analyzers",
            f"Unknown analyzer(s): {', '.join(unknown)}. Valid: all, {', '.join(ALL_ANALYZERS)}.",
            {"unknown": unknown},
        )
    return set(raw), False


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
        elif tok == "comparison":
            selected.add("before_after")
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
        nargs="*",
        type=Path,
        help="One or more image paths (optional when --fps-csv is provided). First image is the 100%% reference in Mode B.",
    )
    parser.add_argument(
        "--fps-csv",
        type=Path,
        default=None,
        help="Frametime/FPS CSV log (PresentMon, CapFrameX, MangoHud, generic). Works standalone or alongside images.",
    )
    parser.add_argument(
        "--fps-source",
        type=str,
        default="auto",
        help="Optional source hint for --fps-csv (default: auto; e.g., presentmon, capframex, mangohud, video).",
    )
    parser.add_argument(
        "--check-hdr",
        action="store_true",
        help="Force HDR verification (PQ/HLG metadata, peak nits, >203 nits %%, wide gamut) even on 8-bit inputs.",
    )
    parser.add_argument(
        "--multiscene-targets",
        type=Path,
        default=None,
        help="Path to multi-scene calibration targets JSON for batch evaluation across supplied images.",
    )
    parser.add_argument(
        "--multiscene-baseline",
        type=Path,
        default=None,
        help="Optional prior VIA JSON report path to detect cross-scene regressions against --multiscene-targets.",
    )
    parser.add_argument(
        "--radiograph",
        type=Path,
        default=None,
        help="Radiograph/X-ray calibration reference file (DICOM/16-bit/8-bit PNG/TIFF; NOT for medical diagnosis).",
    )
    parser.add_argument(
        "--allow-8bit-downscale",
        action="store_true",
        help="Explicit opt-in for 8-bit downscale warning in --radiograph calibration mode.",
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
        "--exclude-rect",
        action="append",
        default=None,
        help=(
            "Exclude rectangular region(s) in %% coordinates 'x,y,w,h' (0..100) from analysis "
            "(repeatable flag or ';'-separated list, e.g., HUD/webcam overlays)."
        ),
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
        "--auto-align",
        action="store_true",
        help="Mode B translational auto-alignment (FFT phase correlation + NCC refinement; refuses SSIM if alignment fails).",
    )
    parser.add_argument(
        "--neutral-sample",
        type=str,
        default=None,
        help="Measure light temperature & tint strictly from a neutral patch: 'x,y' (point %%) or 'x,y,w,h' (box %%).",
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
    v3 = parser.add_argument_group("v3 evidence, sequences and capture environment")
    v3.add_argument("--report", type=Path, default=None, help="Write the v3 evidence report (L1-L5 JSON) to this path.")
    v3.add_argument("--summary", action="store_true", help="Print a compact JSON summary instead of the full output.")
    v3.add_argument("--query", default=None, help="Comma-separated measurement id globs, e.g. 'sharpness.*,img2:fidelity.ssim_lite'.")
    v3.add_argument("--frames", type=Path, default=None, help="EXPERIMENTAL: folder of consecutive frames for temporal analysis.")
    v3.add_argument("--timestamps", type=Path, default=None, help="CSV with timestamp_ms, one row per frame in --frames.")
    v3.add_argument("--capture-meta", type=Path, action="append", default=None, help="Capture environment JSON, one per image, in order.")
    return parser


def _print_error(err: VIAError, as_json: bool) -> int:
    if as_json:
        print(dumps_strict_json({"error": err.to_dict()}))
    else:
        print(f"Error [{err.code}]: {err.message}", file=sys.stderr)
    return 1


def _print_fps_section(fps: dict[str, Any], fps_diag: dict[str, Any] | None = None) -> None:
    print("[FPS / Frametime CSV Analysis]")
    print(f"  Format / Status   : {fps.get('detected_format')} | status={fps.get('status')} | samples={fps.get('sample_count', 0)}")
    if fps.get("measurable"):
        print(
            f"  Framerate         : avg {fps['avg_fps']:.1f} FPS | median {fps['median_fps']:.1f} FPS | "
            f"1% low {fps['fps_1_pct_low']:.1f} FPS | 0.1% low {fps['fps_0_1_pct_low']:.1f} FPS"
        )
        print(
            f"  Worst-frame mean  : 1% low {fps['fps_1_pct_low_mean_worst']:.1f} FPS | "
            f"0.1% low {fps['fps_0_1_pct_low_mean_worst']:.1f} FPS"
        )
        print(
            f"  Frametime         : avg {fps['avg_frametime_ms']:.2f} ms | p99 {fps['frametime_p99_ms']:.2f} ms | "
            f"p99.9 {fps['frametime_p999_ms']:.2f} ms | max {fps['max_frametime_ms']:.2f} ms | cv {fps['frame_pacing_cv']:.3f}"
        )
        print(
            f"  Stutters          : {fps['stutter_count']} ({fps['stutter_pct']:.2f}%, threshold > {fps['stutter_threshold_ms']:.1f} ms)"
        )
    elif fps.get("error"):
        print(f"  Error             : {fps['error']}")
    for w_msg in fps.get("warnings", []):
        print(f"  Warning           : {w_msg}")
    if fps_diag is not None:
        conf = fps_diag["confidence"]
        diags = fps_diag["probable_diagnoses"]
        print(f"  Confidence        : {conf['level']} ({conf['score']:.2f}) | Diagnoses: {len(diags)}")
        for d_item in diags:
            ep = d_item.get("epistemic_label", d_item.get("epistemic_status", ""))
            ep_tag = f" [{ep}]" if ep else ""
            print(f"    - [{d_item['severity']}]{ep_tag} {d_item['id']}: {d_item['hypothesis']}")
    print()


def _print_text_report(
    payload: dict[str, Any],
    grid_spec: tuple[int, int],
) -> None:
    mode = payload["mode"]
    ar = payload.get("analysis_resolution")
    print(f"=== Visual Inference Analysis v{__version__} ({mode.upper()}) ===")
    if ar is not None:
        print(
            f"Reference analysis canvas: {ar['width']}x{ar['height']} | "
            f"Grid: {grid_spec[0]}x{grid_spec[1]} | Style: {payload['style']}\n"
        )
    else:
        print(f"Standalone telemetry mode | Style: {payload['style']}\n")
    for idx, item in enumerate(payload["results"], 1):
        nr = item["native_resolution"]
        tag = " [REFERENCE]" if item.get("is_reference") else ""
        print(f"[{idx}] {item['name']}{tag}")
        quality = item.get("input_quality") or {}
        flags = [
            label
            for key, label in (
                ("suspected_prior_compression", "compression block grid"),
                ("low_high_frequency_content", "little high-frequency content"),
                ("small_image", "small image"),
            )
            if quality.get(key)
        ]
        if flags:
            print(f"  Input quality     : {', '.join(flags)} (affects confidence)")
        print(f"  File resolution   : {nr['width']}x{nr['height']} ({nr['megapixels']} MP, {item['format']}, {item['color_mode']})")
        if "effective_viewport" in item:
            ev = item["effective_viewport"]
            print(f"  Effective viewport: {ev['width']}x{ev['height']} ({ev['megapixels']} MP)")
        if item.get("excluded_area_pct", 0.0) > 0.0:
            print(
                f"  Excluded regions  : {item['excluded_area_pct']:.2f}% area "
                f"({len(item.get('exclude_rects_pct', []))} rect(s))"
            )
        if item.get("camera_exif"):
            ce = item["camera_exif"]
            parts = []
            if ce.get("camera_model"):
                parts.append(str(ce["camera_model"]))
            if ce.get("iso") is not None:
                parts.append(f"ISO {ce['iso']}")
            if ce.get("exposure_time_s") is not None:
                parts.append(f"{ce['exposure_time_s']}s")
            if ce.get("f_number") is not None:
                parts.append(f"f/{ce['f_number']}")
            if ce.get("focal_length_mm") is not None:
                parts.append(f"{ce['focal_length_mm']}mm")
            if parts:
                print(f"  Camera EXIF       : {' | '.join(parts)}")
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
                ssim_s = (
                    f"REFUSED ({dm.get('ssim_refused_reason')})"
                    if dm.get("ssim_lite") is None and dm.get("ssim_refused_reason")
                    else str(dm.get("ssim_lite"))
                )
                print(
                    f"  Pixel diff vs ref : PSNR {psnr_s} | MAE {dm['mae_0_255']} "
                    f"(Y:{dm['mae_luma_0_255']} C:{dm['mae_chroma_0_255']}) | "
                    f"SSIM {ssim_s} | changed(>5%) {dm['changed_pixels_over_5pct']}%"
                )
                pair = dm.get("comparability")
                if pair:
                    flag = "" if pair["per_pixel_metrics_reliable"] else " -> do not use per-pixel numbers"
                    print(f"  Comparability     : {pair['verdict']}{flag}")
                al = dm.get("alignment")
                if isinstance(al, dict) and al.get("enabled"):
                    if al.get("succeeded"):
                        sx, sy = al.get("shift_xy", [0, 0])
                        print(
                            f"  Auto-alignment    : OK shift=({sx},{sy})px | corr={al.get('correlation')} | "
                            f"overlap={al.get('overlap_pct')}%"
                        )
                    else:
                        print(
                            f"  Auto-alignment    : FAILED (corr={al.get('correlation')}, "
                            f"overlap={al.get('overlap_pct')}%) — SSIM refused"
                        )
        if "oversharpening" in item:
            os_i = item["oversharpening"]
            print(
                f"  Oversharpening    : {os_i['risk_level']} (score {os_i['score']}, "
                f"HF/grad {os_i['hf_gradient_ratio']}, overshoot {os_i['overshoot_edge_pct']}%, "
                f"clip {os_i['edge_clip_pct']}%)"
            )
            iso_sig = os_i.get("isotropic_noise_sigma_255", os_i["estimated_noise_sigma_255"])
            n_lvl = os_i.get("noise_level", "high" if os_i["noise_dominated"] else "none")
            print(
                f"  Noise vs detail   : sigma {os_i['estimated_noise_sigma']:.4f} "
                f"(iso {iso_sig:.2f}/255, level={n_lvl}) | coherence {os_i['edge_coherence']:.3f} | "
                f"noise_dominated={os_i['noise_dominated']}"
            )
            if os_i.get("blur_level") is not None:
                if os_i.get("blur_measurable", True):
                    print(
                        f"  Blur / Defocus    : {os_i['blur_level']} (score {os_i['blur_score']:.1f}/100, "
                        f"local_sharpness {os_i['local_sharpness']:.3f}, edge_width {os_i['edge_transition_width_px']:.2f}px)"
                    )
                else:
                    print("  Blur / Defocus    : unmeasurable (insufficient structured edges)")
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
            p99_str = (
                f" | P99-P01 {td['effective_contrast_p99_p01']:.3f}"
                if td.get("effective_contrast_p99_p01") is not None
                else ""
            )
            ds_str = " | dark_silhouette=True" if td.get("dark_silhouette_candidate") else ""
            print(
                f"  Tonal & color     : contrast {td['effective_contrast_p95_p05']:.3f}{p99_str} | "
                f"blk {td['crushed_blacks_pct']:.2f}% | wht {td['blown_highlights_pct']:.2f}% | "
                f"temp {td['color_temperature']} (norm {td['normalized_warmth_index']:+.3f}, spread {td['warm_cool_spread']:.3f}) | "
                f"sat {td['mean_saturation']:.3f}{ds_str}{flags_str}"
            )
        if "neutral_sample" in item and item["neutral_sample"] is not None:
            ns = item["neutral_sample"]
            if ns.get("sample_reliable"):
                print(
                    f"  Neutral sample    : temp {ns['neutral_temperature_label']} "
                    f"(warmth {ns['neutral_warmth_index']:+.3f}) | tint {ns['neutral_tint_label']} "
                    f"({ns['neutral_tint_gm']:+.3f}) | RGB {ns['neutral_rgb_mean']}"
                )
            else:
                print(
                    f"  Neutral sample    : UNRELIABLE ({', '.join(ns.get('unreliable_reasons', []))})"
                )
        if "color" in item and item["color"] is not None:
            col = item["color"]
            pal_str = ", ".join(f"{c['hex']}({c['pct']:.1f}%)" for c in col.get("dominant_palette", [])[:4])
            print(
                f"  Color & banding   : unique {col['unique_colors_count']:,} | "
                f"banding={col['banding_detected']} (score {col['banding_score']:.3f}, area {col['banding_region_pct']:.2f}%)"
                + (f" | lossy_warn=True" if col.get("lossy_source_warning") else "")
            )
            if pal_str:
                print(f"  Dominant palette  : {pal_str}")
        if "hdr" in item and item["hdr"] is not None:
            hd = item["hdr"]
            if hd.get("hdr_status") == "verified_hdr":
                print(
                    f"  HDR verification  : VERIFIED ({hd['transfer_function']}, {hd['bit_depth']}-bit, {hd.get('color_primaries')}) | "
                    f"peak {hd['peak_nits']} nits | p99 {hd['p99_nits']} nits | "
                    f">203 nits {hd['above_reference_white_pct']}% | wide-gamut {hd['wide_gamut_outside_srgb_pct']}%"
                )
            else:
                print(
                    f"  HDR verification  : {hd.get('hdr_status', 'unverifiable').upper()} — {hd.get('status_message', 'unverifiable')}"
                )
        if "roi" in item and item["roi"] is not None:
            r = item["roi"]
            d = r["roi_vs_bg_deltas"]
            if r.get("roi_status") == "inconclusive" or d.get("detail_density_ratio") is None:
                reason = r.get("roi_inconclusive_reason", "insufficient_background_area")
                print(
                    f"  ROI ({r['mode']:6s})      : box% {r['box_pct']} | INCONCLUSIVE ({reason}) | "
                    f"HUD suspected={r['suspected_hud_or_overlay_contamination']}"
                )
            else:
                print(
                    f"  ROI ({r['mode']:6s})      : box% {r['box_pct']} | detail ratio {d['detail_density_ratio']:.2f}x | "
                    f"HUD suspected={r['suspected_hud_or_overlay_contamination']}"
                )
        if "diagnostics" in item:
            conf = item["diagnostics"]["confidence"]
            diags = item["diagnostics"]["probable_diagnoses"]
            print(f"  Confidence        : {conf['level']} ({conf['score']:.2f}) | Diagnoses: {len(diags)}")
            for d_item in diags:
                ep = d_item.get("epistemic_label", d_item.get("epistemic_status", ""))
                ep_tag = f" [{ep}]" if ep else ""
                zm_tag = " [3x zoom verify]" if d_item.get("zoom_verification_required") else ""
                print(f"    - [{d_item['severity']}]{ep_tag}{zm_tag} {d_item['id']}: {d_item['hypothesis']}")
        if item.get("validation_warnings"):
            for w_msg in item["validation_warnings"]:
                print(f"  Warning           : {w_msg}")
        if "artifacts" in item:
            for k, v in item["artifacts"].items():
                print(f"  Artifact ({k:14s}): {v}")
        print()
    if payload.get("fps") is not None:
        _print_fps_section(payload["fps"], payload.get("fps_diagnostics"))
    if payload.get("multiscene") is not None:
        ms = payload["multiscene"]
        print("[Multi-Scene Calibration Report]")
        print(
            f"  Scenes            : {ms['scene_count']} | passed={ms['scenes_passed']} | "
            f"failed={ms['scenes_failed']} | verdict={ms.get('overall_verdict')}"
        )
        for sc in ms.get("scenes", []):
            print(f"    - {sc['scene']}: {sc['status']} (pass={sc['passed_count']}, fail={sc['failed_count']})")
        for reg in ms.get("cross_scene_regressions", []):
            print(f"  REGRESSION        : {reg.get('summary')}")
        print()
    if payload.get("radiograph") is not None:
        rad = payload["radiograph"]
        print("[Radiograph Calibration Reference]")
        print(f"  DISCLAIMER        : {rad.get('disclaimer')}")
        print(
            f"  Status            : {rad.get('status')} | format={rad.get('format')} | "
            f"bit_depth={rad.get('source_bit_depth')}->{rad.get('effective_bit_depth')} | "
            f"phi_present={rad.get('phi_present')}"
        )
        m = rad.get("measurements")
        if isinstance(m, dict):
            print(
                f"  Tonal/Noise/Blur  : P99-P01={m.get('global_contrast_p99_p01')} | "
                f"P95-P05={m.get('global_contrast_p95_p05')} | "
                f"blk={m.get('clipped_blacks_pct')}% | wht={m.get('clipped_whites_pct')}% | "
                f"noise={m.get('noise_sigma_norm')} | blur={m.get('blur_score')}"
            )
        for w_msg in rad.get("warnings", []):
            print(f"  Warning           : {w_msg}")
        print()


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the Visual Inference Analyzer CLI pipeline with streaming low-RAM processing."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = any(a in raw_argv for a in ("--json", "--summary")) or any(
        a.startswith(("--query", "--frames")) for a in raw_argv
    )

    try:
        parser = _build_parser()
        args = parser.parse_args(raw_argv)
        wants_json = wants_json or bool(args.json)

        if args.frames is not None:
            if args.images or args.fps_csv is not None or args.radiograph is not None:
                raise ValidationError("frames_exclusive", "--frames runs alone: do not mix it with images, FPS or radiograph.")
            from via.analyzers.temporal import analyze_sequence

            temporal_payload = {
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "mode": "temporal",
                "temporal": analyze_sequence(args.frames, args.timestamps),
            }
            if args.json_out is not None:
                atomic_write_json(temporal_payload, args.json_out)
            print(dumps_strict_json(temporal_payload))
            return 0

        if not args.images and args.fps_csv is None and args.radiograph is None:
            raise ValidationError(
                "missing_input",
                "Provide at least one image path, --fps-csv <path>, or --radiograph <path>.",
            )

        grid_cols, grid_rows = parse_grid(args.grid)
        analysis_width = parse_analysis_width(args.analysis_width)
        max_megapixels = parse_max_megapixels(args.max_megapixels)
        crop_pct = parse_crop(args.crop) if args.crop is not None else None
        exclude_rects_pct = parse_exclude_rects(args.exclude_rect)
        neutral_sample_spec = (
            parse_neutral_sample(args.neutral_sample) if args.neutral_sample is not None else None
        )
        roi_mode, roi_box_pct = parse_roi_spec(args.roi)
        analyzers, is_default_all = parse_analyzers(args.analyzers)
        if args.check_hdr:
            analyzers.add("hdr")

        environment = (
            load_environment(args.capture_meta, len(args.images)) if args.capture_meta else None
        )

        fps_result: dict[str, Any] | None = None
        fps_diag: dict[str, Any] | None = None
        if args.fps_csv is not None:
            fps_result = analyze_fps_csv(args.fps_csv, source_hint=args.fps_source)
            fps_diag = build_fps_diagnostics(fps_result, lang=args.lang)

        rad_result: dict[str, Any] | None = None
        if args.radiograph is not None:
            from via.analyzers.radiology import analyze_radiograph_reference

            rad_result = analyze_radiograph_reference(
                args.radiograph,
                allow_8bit_downscale=bool(args.allow_8bit_downscale),
            )

        # Standalone telemetry / radiograph mode (no standard images supplied)
        if not args.images:
            mode_standalone = (
                "radiograph_calibration"
                if (rad_result is not None and fps_result is None)
                else "fps_only"
            )
            used_an = (["fps"] if fps_result is not None else []) + (
                ["radiograph"] if rad_result is not None else []
            )
            payload_standalone: dict[str, Any] = {
                "version": __version__,
                "schema_version": SCHEMA_VERSION,
                "mode": mode_standalone,
                "style": args.style,
                "analyzers": used_an,
                "analysis_resolution": None,
                "results": [],
            }
            if fps_result is not None:
                payload_standalone["fps"] = fps_result
                payload_standalone["fps_diagnostics"] = fps_diag
                payload_standalone["diagnostics"] = fps_diag
            if rad_result is not None:
                payload_standalone["radiograph"] = rad_result
            if args.json_out is not None:
                atomic_write_json(payload_standalone, args.json_out)
            if args.report is not None or args.summary or args.query:
                report = build_report(payload_standalone, environment)
                if args.report is not None:
                    atomic_write_json(report, args.report)
                if args.query:
                    patterns = [p.strip() for p in args.query.split(",") if p.strip()]
                    print(dumps_strict_json({"analysis_id": report["analysis_id"], "measurements": query(report, patterns)}))
                    return 0
                if args.summary:
                    print(dumps_strict_json(summarize(report)))
                    return 0
            if args.json:
                print(dumps_strict_json(payload_standalone))
                return 0
            _print_text_report(payload_standalone, (grid_cols, grid_rows))
            return 0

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
            input_quality = assess_input(img_p, prep_meta, viewport_img, work_img.size)

            # Build exclude_mask on both viewport (validation) and analysis canvas
            _, vp_excl_meta = build_exclude_mask(vp_size[0], vp_size[1], exclude_rects_pct)
            exclude_mask, excl_meta = build_exclude_mask(
                work_img.width, work_img.height, exclude_rects_pct
            )

            metrics: dict[str, Any] = {
                "file": str(img_p),
                "name": img_p.name,
                **prep_meta,
                "analysis_resolution": {"width": work_img.width, "height": work_img.height},
                "input_quality": input_quality,
            }
            if exclude_rects_pct:
                metrics["exclude_rects_pct"] = excl_meta["exclude_rects_pct"]
                metrics["excluded_area_pct"] = excl_meta["excluded_area_pct"]
                metrics["excluded_viewport_area_pct"] = vp_excl_meta["excluded_area_pct"]

            cells_matrix: list[list[dict[str, Any]]] | None = None
            ip_pts = np.empty((0, 3), dtype=np.float32)
            otsu_t = 128

            # 1. Spatial analyzer
            sparse_pct: float | None = None
            if "spatial" in analyzers:
                need_cells = "heatmap" in requested_maps
                sp_kw: dict[str, Any] = {"need_cells_matrix": need_cells}
                if exclude_mask is not None and _supports_kwarg(compute_spatial_grid, "exclude_mask"):
                    sp_kw["exclude_mask"] = exclude_mask
                sp_metrics, cells_matrix, sp_warnings = compute_spatial_grid(
                    cache.tracker_mask,
                    grid_cols,
                    grid_rows,
                    **sp_kw,
                )
                item_warnings.extend(sp_warnings)
                ip_kw: dict[str, Any] = {}
                if exclude_mask is not None and _supports_kwarg(detect_interest_points, "exclude_mask"):
                    ip_kw["exclude_mask"] = exclude_mask
                ip_count, ip_pts = detect_interest_points(cache.luma_f32, **ip_kw)
                metrics.update(sp_metrics)
                metrics["interest_points"] = ip_count
                eff_px = (
                    int((~exclude_mask).sum())
                    if exclude_mask is not None
                    else work_img.width * work_img.height
                )
                if exclude_mask is not None and _supports_kwarg(compute_interest_points_per_mp, "valid_pixels"):
                    metrics["interest_points_per_mp"] = compute_interest_points_per_mp(
                        ip_count, work_img.width, work_img.height, valid_pixels=eff_px
                    )
                else:
                    metrics["interest_points_per_mp"] = compute_interest_points_per_mp(
                        ip_count, work_img.width, work_img.height
                    )
                sparse_pct = sp_metrics["sparse_cells_pct"]

            # 2. Sharpness & noise-vs-detail analyzer
            if "sharpness" in analyzers:
                sh_kw: dict[str, Any] = {
                    "gx": cache.gx,
                    "gy": cache.gy,
                    "viewport_size": vp_size,
                    "lang": args.lang,
                }
                if exclude_mask is not None and _supports_kwarg(compute_oversharpening, "exclude_mask"):
                    sh_kw["exclude_mask"] = exclude_mask
                metrics["oversharpening"] = compute_oversharpening(
                    cache.luma_f32,
                    cache.grad_mag,
                    cache.lap,
                    **sh_kw,
                )

            # 3. Photometric & tonal analyzer
            if "photometric" in analyzers:
                ph_kw: dict[str, Any] = {
                    "luma_u8": cache.luma_u8,
                    "sparse_cells_pct": sparse_pct,
                    "lang": args.lang,
                }
                if exclude_mask is not None and _supports_kwarg(compute_light_entropy_color, "exclude_mask"):
                    ph_kw["exclude_mask"] = exclude_mask
                tonal, otsu_t = compute_light_entropy_color(
                    arr,
                    cache.luma_f32,
                    **ph_kw,
                )
                metrics["tonal_and_light"] = tonal

            # 3b. Neutral reference patch light temperature (3.2)
            if neutral_sample_spec is not None:
                ns_mode, ns_coords = neutral_sample_spec
                ns_res = analyze_neutral_sample(
                    arr,
                    point_pct=ns_coords if ns_mode == "point" else None,  # type: ignore[arg-type]
                    box_pct=ns_coords if ns_mode == "box" else None,  # type: ignore[arg-type]
                    exclude_mask=exclude_mask,
                    lang=args.lang,
                )
                metrics["neutral_sample"] = ns_res
                item_warnings.extend(ns_res.get("warnings", []))

            # 4. Lightweight ROI analyzer
            if "roi" in analyzers and roi_mode != "off":
                roi_kw: dict[str, Any] = {
                    "roi_mode": roi_mode,
                    "roi_box_pct": roi_box_pct,
                }
                if exclude_mask is not None and _supports_kwarg(compute_roi_analysis, "exclude_mask"):
                    roi_kw["exclude_mask"] = exclude_mask
                metrics["roi"] = compute_roi_analysis(
                    arr,
                    cache.luma_f32,
                    cache.grad_mag,
                    cache.lap,
                    cache.tracker_mask,
                    **roi_kw,
                )
            elif roi_mode == "off":
                metrics["roi"] = None

            # Free gradient/Laplacian/tracker arrays immediately before color/fidelity to keep 4K peak RAM low
            cache.release("gx", "gy", "grad_mag", "lap", "tracker_mask")
            if not {"light_flow", "binary_entropy", "clipping"} & requested_maps:
                cache.release("luma_u8")
            if mode != "comparison" and "sharpness" not in requested_maps:
                cache.release("luma_f32")

            # 4b. Color count, palette & gradient banding analyzer (2.1)
            if "color" in analyzers:
                color_res = analyze_color(
                    arr,
                    is_lossy_source=bool(prep_meta.get("lossy_input", False)),
                    exclude_mask=exclude_mask,
                )
                metrics["color"] = color_res
                item_warnings.extend(color_res.get("warnings", []))

            # 4c. HDR verifier (2.3: explicit --analyzers hdr / --check-hdr, or auto when >8-bit / HDR tags)
            hdr_requested = ("hdr" in analyzers) or bool(args.check_hdr)
            run_hdr = hdr_requested or (is_default_all and _should_auto_check_hdr(img_p, prep_meta))
            if run_hdr:
                hdr_res = analyze_hdr(img_p)
                metrics["hdr"] = hdr_res
                metrics["hdr_requested"] = hdr_requested
                item_warnings.extend(hdr_res.get("warnings", []))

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
                        diff_kw: dict[str, Any] = {
                            "ref_luma": ref_luma,
                            "cand_luma": cache.luma_f32,
                            "need_diff_map": ("diff" in requested_maps),
                            "compute_ssim": True,
                            "native_pixel_exact": native_exact,
                        }
                        if args.auto_align and _supports_kwarg(compute_pixel_diff, "auto_align"):
                            diff_kw["auto_align"] = True
                        diff_m, per_px_diff = compute_pixel_diff(
                            ref_arr,
                            arr,
                            **diff_kw,
                        )
                        if isinstance(diff_m.get("alignment"), dict):
                            item_warnings.extend(diff_m["alignment"].get("warnings", []))
                        # v3: is per-pixel comparison meaningful, and where do the frames differ?
                        pair_ref, pair_cand = ref_luma, cache.luma_f32
                        if exclude_mask is not None and exclude_mask.shape == pair_ref.shape == pair_cand.shape:
                            pair_ref, pair_cand = pair_ref.copy(), pair_cand.copy()
                            pair_ref[exclude_mask] = 0.5
                            pair_cand[exclude_mask] = 0.5
                        pair = assess_comparability(pair_ref, pair_cand, diff_m.get("alignment"))
                        diff_m["comparability"] = pair
                        dx, dy = pair["applied_shift_xy"]
                        h_an, w_an = pair_ref.shape
                        diff_m["region_differences"] = region_differences(
                            pair_ref[max(0, -dy) : min(h_an, h_an - dy), max(0, -dx) : min(w_an, w_an - dx)],
                            pair_cand[max(0, dy) : min(h_an, h_an + dy), max(0, dx) : min(w_an, w_an + dx)],
                        )
                        if pair["verdict"] != "comparable":
                            item_warnings.append(
                                f"Comparability: {pair['verdict']} - per-pixel metrics are not reliable. "
                                + " ".join(pair["reasons"])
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

            # Ensure reference image/metrics are retained in Mode B when before_after map is requested even without fidelity
            if mode == "comparison" and idx == 0 and "before_after" in requested_maps and ref_arr is None:
                ref_metrics = metrics
                ref_arr = arr.copy()

            metrics["validation_warnings"] = item_warnings
            metrics["diagnostics"] = build_diagnostics(
                metrics, style=args.style, mode=mode, lang=args.lang
            )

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

                if "clipping" in requested_maps and "tonal_and_light" in metrics:
                    cl_path = resolve_output_path(args.out_dir, f"{stem}_clipping.png", args.overwrite)
                    render_mod.render_clipping(cache.luma_u8, metrics, cl_path)
                    artifacts["clipping"] = str(cl_path)

                if "sharpness" in requested_maps:
                    sm_path = resolve_output_path(args.out_dir, f"{stem}_sharpness.png", args.overwrite)
                    render_mod.render_sharpness(cache.luma_f32, sm_path)
                    artifacts["sharpness"] = str(sm_path)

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
                    render_mod.render_roi_overlay(
                        work_img,
                        metrics["roi"],
                        roi_path,
                        exclude_rects_pct=metrics.get("exclude_rects_pct"),
                    )
                    artifacts["roi"] = str(roi_path)

                if (
                    "before_after" in requested_maps
                    and mode == "comparison"
                    and idx > 0
                    and ref_arr is not None
                    and ref_metrics is not None
                ):
                    ba_path = resolve_output_path(args.out_dir, f"{stem}_before_after.png", args.overwrite)
                    render_mod.render_before_after(
                        Image.fromarray(ref_arr, mode="RGB"),
                        work_img,
                        ref_metrics,
                        metrics,
                        ba_path,
                        lang=args.lang,
                        exclude_rects_pct=metrics.get("exclude_rects_pct"),
                    )
                    artifacts["before_after"] = str(ba_path)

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
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "style": args.style,
            "analyzers": sorted(analyzers) + (["fps"] if fps_result is not None else []),
            "analysis_resolution": {"width": ref_target_size[0], "height": ref_target_size[1]},
            "results": results,
        }
        if fps_result is not None:
            payload["fps"] = fps_result
            payload["fps_diagnostics"] = fps_diag
        if rad_result is not None:
            payload["radiograph"] = rad_result
        if args.multiscene_targets is not None or args.multiscene_baseline is not None:
            from via.analyzers.multiscene import evaluate_multiscene, load_targets_json

            targets_cfg = (
                load_targets_json(args.multiscene_targets)
                if args.multiscene_targets is not None
                else None
            )
            baseline_reports: list[dict[str, Any]] | None = None
            if args.multiscene_baseline is not None:
                raw_base = json.loads(args.multiscene_baseline.read_text(encoding="utf-8"))
                baseline_reports = (
                    raw_base["results"]
                    if isinstance(raw_base, dict) and isinstance(raw_base.get("results"), list)
                    else raw_base
                )
            payload["multiscene"] = evaluate_multiscene(
                results,
                targets_cfg,
                baseline_reports=baseline_reports,
            )

        if environment is not None:
            payload["environment"] = environment
        if args.json_out is not None:
            atomic_write_json(payload, args.json_out)

        if args.report is not None or args.summary or args.query:
            report = build_report(payload, environment)
            if args.report is not None:
                atomic_write_json(report, args.report)
            if args.query:
                patterns = [p.strip() for p in args.query.split(",") if p.strip()]
                print(dumps_strict_json({"analysis_id": report["analysis_id"], "measurements": query(report, patterns)}))
                return 0
            if args.summary:
                print(dumps_strict_json(summarize(report)))
                return 0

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
