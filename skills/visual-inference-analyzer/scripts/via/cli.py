"""Command-line interface for Visual Inference Analyzer: parse, plan, dispatch."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, NoReturn, Sequence

from via import __version__
from via.capabilities import registry
from via.environment import load_environment
from via.evidence import SCHEMA_VERSION
from via.evidence_media import build_media_report
from via.evidence_verifier import answer, list_claims, load_report, parse_claims, verify
from via.output_guard import check_outputs, input_paths
from via.provenance import source_files
from via.core import (
    ALPHA_MATTE_COLORS,
    DEFAULT_ANALYSIS_WIDTH,
    DEFAULT_MAX_MEGAPIXELS,
    VIAError,
    ValidationError,
    atomic_write_json,
    protected_inputs,
    atomic_save_png,
    load_and_prepare_image,
    dumps_strict_json,
    parse_analysis_width,
    parse_crop,
    parse_exclude_rects,
    parse_grid,
    parse_max_megapixels,
    parse_neutral_sample,
    parse_roi_spec,
    resolve_output_path,
)
from via.diagnostics import SUPPORTED_STYLES, build_fps_diagnostics
from via.pipeline.context import RunOptions
from via.pipeline.images import analyze_images
from via.pipeline.output import emit, emit_media
from via.pipeline.audio import AUDIO_MAPS, AV_MAPS, MAX_SECONDS_LIMIT
from via.pipeline.steps import CHROMA_MAPS, EDGE_MAPS, FREQUENCY_MAPS, LOOK_MAPS, SSIM_MAPS, STRUCTURE_MAPS, TONE_MAPS
from via.pipeline.video import MAX_FRAMES_LIMIT, TEMPORAL_MAPS
from via.visualization.colormaps import SEQUENTIAL as SEQUENTIAL_COLORMAPS

DEFAULT_ANALYZERS = registry.default_names()
ALL_ANALYZERS = registry.selectable_names()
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
    "banding",
    "sharpness",
    "luminance",
    "edges",
    "edge_magnitude",
    "edge_orientation",
    "edge_density",
    "edge_diff",
    "spectrum",
    "radial_spectrum",
    "frequency_grid",
    "regions",
    "registration",
    "local_contrast",
    "tone_histogram",
    "saturation",
    "hue",
    "palette",
    "color_diff",
    "frame_pacing",
    "ssim_map",
    "noise_map",
    "complexity_map",
    "edge_types",
    "value_study",
    "look_layers",
    *TEMPORAL_MAPS,
    *AUDIO_MAPS,
    *AV_MAPS,
)
DEFAULT_MAPS = ("heatmap", "zoom_check")
EXTRA_MAPS = ("keypoints", "light_flow", "binary_entropy", "diff")


class _StructuredArgumentParser(argparse.ArgumentParser):
    """ArgumentParser raising ValidationError instead of exiting raw so --json errors stay valid JSON."""

    def error(self, message: str) -> NoReturn:
        raise ValidationError("invalid_arguments", message)


class _Once(argparse.Action):
    """A path option that reads one file: repeating it would silently drop the first one."""

    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            parser.error(f"{option_string} was given more than once and only one file is read; run each one separately.")
        setattr(namespace, self.dest, values)


def parse_analyzers(spec: str) -> tuple[set[str], bool]:
    """Parse comma-separated --analyzers list. Returns (selected_set, is_default_all)."""
    raw = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    unknown = [tok for tok in raw if tok != "all" and tok not in ALL_ANALYZERS]
    if unknown:
        raise ValidationError(
            "invalid_analyzers",
            f"Unknown analyzer(s): {', '.join(unknown)}. Valid: all, {', '.join(ALL_ANALYZERS)}.",
            {"unknown": unknown},
        )
    if not raw or "all" in raw:
        # Names listed next to "all" add opt-in analyzers to the default set.
        return set(DEFAULT_ANALYZERS) | (set(raw) - {"all"}), True
    return set(raw), False


def parse_edge_thresholds(spec: str) -> tuple[float, float]:
    """Parse --edge-thresholds "low,high" (luma change per pixel)."""
    try:
        low, high = (float(tok) for tok in spec.split(","))
    except ValueError:
        low, high = 0.0, 0.0
    if not 0.0 < low <= high <= 1.0:
        raise ValidationError(
            "invalid_edge_thresholds", f"--edge-thresholds needs 'low,high' with 0 < low <= high <= 1, got {spec!r}."
        )
    return low, high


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


def parse_subject(text: str) -> tuple[float, float, float, float]:
    try:
        x, y, w, h = (float(part) for part in text.split(","))
    except ValueError:
        raise ValidationError("bad_subject", "--subject takes x,y,w,h in percent, for example 30,40,20,50.") from None
    if not (0 <= x < 100 and 0 <= y < 100 and 0 < w <= 100 - x and 0 < h <= 100 - y):
        raise ValidationError("bad_subject", "--subject must stay inside the picture (0 to 100 percent).")
    return x, y, w, h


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
        "--fps-csv", action=_Once,
        type=Path,
        default=None,
        help="Frametime/FPS CSV log (PresentMon, CapFrameX, MangoHud, generic). Works standalone or alongside images.",
    )
    parser.add_argument(
        "--fps-process", action=_Once, default=None, metavar="NAME|PID|SWAPCHAIN",
        help="With --fps-csv: use only the frames of this program, when the log mixes several.",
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
        help="Force HDR verification (PQ/HLG metadata, peak nits, >203 nits %%, wide gamut) on images, even 8-bit, or on --video.",
    )
    parser.add_argument(
        "--multiscene-targets", action=_Once,
        type=Path,
        default=None,
        help="Path to multi-scene calibration targets JSON for batch evaluation across supplied images.",
    )
    parser.add_argument(
        "--multiscene-baseline", action=_Once,
        type=Path,
        default=None,
        help="Optional prior VIA JSON report path to detect cross-scene regressions against --multiscene-targets.",
    )
    parser.add_argument(
        "--multiscene-history", action=_Once,
        type=Path,
        default=None,
        help="JSON file that accumulates the multi-scene figures of each run and reports the change since the last one.",
    )
    parser.add_argument(
        "--propose-regions",
        type=Path,
        default=None,
        metavar="DIR",
        help="Write color-based region proposals (regions.json and masks) for one image, then stop. Not object detection.",
    )
    parser.add_argument(
        "--radiograph", action=_Once,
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
        "--colormap",
        choices=SEQUENTIAL_COLORMAPS,
        default="viridis",
        help="Colormap for the luminance, edge_magnitude and edge_density maps (default: viridis).",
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
        help="Atomically write the measurements as strict JSON to this file (not '-'). The text of --answer, --summary, --query and --verify is only printed: use --report to save a file that --from-report can answer from.",
    )
    v3 = parser.add_argument_group("evidence, sequences and capture environment")
    v3.add_argument("--report", type=Path, default=None, help="Write the evidence report (L1-L5 JSON) to this path.")
    v3.add_argument("--summary", action="store_true", help="Print a compact JSON summary instead of the full output.")
    v3.add_argument("--query", default=None, help="Comma-separated measurement id globs, e.g. 'sharpness.*,img2:fidelity.ssim_lite'.")
    v3.add_argument("--frames", action=_Once, type=Path, default=None, help="EXPERIMENTAL: folder of consecutive frames for temporal analysis.")
    v3.add_argument("--timestamps", action=_Once, type=Path, default=None, help="CSV with timestamp_ms, one row per frame in --frames.")
    v3.add_argument(
        "--verify", default=None,
        help="Comma-separated claims (see --list-claims): is there usable evidence for each?",
    )
    v3.add_argument(
        "--answer", action="store_true",
        help="View to answer from: what may and may not be said, then the measurements. Add --verify to choose claims.",
    )
    v3.add_argument("--list-claims", action="store_true", help="Print the claims --verify accepts.")
    v3.add_argument(
        "--from-report", action=_Once, type=Path, default=None, help="With --verify: check a saved report instead of analyzing."
    )
    v3.add_argument(
        "--source-lossy", action="store_true",
        help="The images come from a lossy source (video frame, re-saved JPEG), whatever their file format.",
    )
    v3.add_argument("--capture-meta", type=Path, action="append", default=None, help="Capture environment JSON, one per image, in order.")
    v3.add_argument("--answer-out", action=_Once, type=Path, default=None, help="Save the --answer view to this file (implies --answer; folders are created).")
    v4 = parser.add_argument_group("capabilities")
    v4.add_argument("--list-capabilities", action="store_true", help="Print every capability and its contract as JSON.")
    v4.add_argument("--plan", action="store_true", help="Print what would run and why, without opening any file.")
    shots = parser.add_argument_group("versions of a game or shader")
    shots.add_argument(
        "--same-camera", action="store_true",
        help="Mode B: you vouch that the camera did not move. Whole-frame color, tone and contrast changes are "
             "computed even if the lighting makes the pair look unmatched; per-pixel metrics stay refused.",
    )
    shots.add_argument(
        "--foliage", action="store_true",
        help="You say the frame has leaf cutouts or pixel textures: a halo alert concentrated there becomes a check (P2).",
    )
    shots.add_argument(
        "--zoom-at", action="append", default=None, metavar="X,Y",
        help="Point to magnify, in percent of the picture (repeatable, up to 6). Replaces the automatic zoom_check crop; needs --out-dir.",
    )
    shots.add_argument("--scene", default=None, help="day|sunset|night|cave|underwater|rain: how to read alerts (with --compare-dirs, also a JSON file of name to scene).")
    shots.add_argument("--compare-dirs", action=_Once, nargs=2, type=Path, default=None, metavar=("BEFORE", "AFTER"), help="Compare two folders, files matched by name.")
    shots.add_argument("--auto-regions", action="store_true", help="With --compare-dirs: also report brightness and saturation per color area of the reference.")
    shots.add_argument("--diff-reports", action=_Once, nargs=2, type=Path, default=None, metavar=("OLD", "NEW"), help="Table of changes between two --report files.")
    shots.add_argument(
        "--thumbnails", action="store_true",
        help="With --scan and --out-dir: also a sheet of 24 frames spread over what was read, each with its time.",
    )
    shots.add_argument(
        "--compare-segments", action=_Once, type=Path, default=None, metavar="SCENES.json",
        help="With --video (and --compare-video for the second one) and --out-dir: median, min and max per scene over the times in the file.",
    )
    shots.add_argument(
        "--fps-compare", action=_Once, nargs=2, type=Path, default=None, metavar=("BEFORE", "AFTER"),
        help="Compare frame times: each side is a log, or a folder of repeated runs. Alone, or with --compare-dirs.",
    )
    shots.add_argument("--gpu-passes", action=_Once, type=Path, default=None, help="JSON with GPU time per pass, shown next to the comparison as declared telemetry.")
    shots.add_argument("--same-camera-only", action=_Once, default=None, metavar="NAMES", help="With --compare-dirs: comma-separated scenes whose camera you vouch for, instead of all of them.")
    shots.add_argument("--noise-dir", action=_Once, type=Path, default=None, metavar="DIR", help="With --compare-dirs: a second capture of the BEFORE version, same file names. Changes it also shows are marked as noise.")
    shots.add_argument("--target-dir", action=_Once, type=Path, default=None, metavar="DIR", help="With --compare-dirs: pictures of the look you want, same file names. Says whether the color got closer.")
    shots.add_argument("--jobs", type=int, default=1, metavar="N", help="With --compare-dirs: scenes analyzed at the same time (1 to 16). Each one uses its own memory.")
    art = parser.add_argument_group("v5 art direction")
    art.add_argument(
        "--suggest", action="store_true",
        help="Art reading and visual options (light, material, animation, composition) with expected behaviour. "
             "With two images, A is your version and B the look you like.",
    )
    art.add_argument("--mood", action=_Once, default=None, help="With --suggest or --palette: the mood you intend (somber, cold, tense, dramatic, dreamy, melancholic, cozy, open; Portuguese names work).")
    art.add_argument(
        "--palette", action="store_true",
        help="Color guide: neighbouring hues for shadow, middle and bright areas plus an accent, as shader values that keep brightness. "
             "Takes your picture and, optionally, a color reference of any scene.",
    )
    art.add_argument(
        "--ignore-sky", action="store_true",
        help="With --palette: leave out the smooth area joined to the top edge of your picture, so a big sky does not decide the colors.",
    )
    art.add_argument("--base-color", action=_Once, default=None, metavar="#RRGGBB", help="With --palette: build the colors around this one.")
    art.add_argument("--subject", action=_Once, default=None, metavar="X,Y,W,H", help="With --suggest: box of the main character or object, in percent.")
    art.add_argument("--export-lut", action=_Once, type=Path, default=None, metavar="FILE.cube", help="With two images: write the color part of the change from A to B as a 3D LUT for this scene.")
    video = parser.add_argument_group("video and sequences")
    video.add_argument("--video", action=_Once, type=Path, default=None, help="Video file to analyze (needs ffmpeg and ffprobe).")
    video.add_argument(
        "--motion", action="store_true", help="With --frames: flow, repeated frames, temporal outliers and maps."
    )
    video.add_argument("--probe-only", action="store_true", help="With --video: metadata and frame intervals only.")
    video.add_argument("--video-start", type=float, default=0.0, help="Seconds to skip before the window.")
    video.add_argument(
        "--video-max-frames", type=int, default=240, help=f"Frames in the window (3..{MAX_FRAMES_LIMIT}, default 240)."
    )
    video.add_argument("--hdr-samples", type=int, default=24, metavar="N",
                       help="With --video and --check-hdr: frames read over the whole file (4..240). More frames find a shorter peak.")
    video.add_argument("--video-width", type=int, default=640, help="Analysis width, never upscales (64..1920).")
    video.add_argument(
        "--panel", action=_Once, default=None, metavar="MAPS",
        help="With --video and --out-dir: side-by-side videos, the frame and one map of it. 'all' or a comma list of "
        "light_flow,binary_entropy,sharpness,keypoints,heatmap,edges,clipping.",
    )
    video.add_argument(
        "--compare-start", type=float, default=None, metavar="S",
        help="With --panel: compare the window at --video-start with another at this second, side by side.",
    )
    video.add_argument(
        "--compare-video", action=_Once, type=Path, default=None,
        help="With --panel: the second window comes from this file (same shape of picture).",
    )
    video.add_argument(
        "--scan", action="store_true",
        help="With --video: read the whole file small and list cuts, still-camera stretches, dark, frozen and flashing "
        "parts, with the options to analyse each one. Add --out-dir for a timeline, a sheet and a JSON.",
    )
    video.add_argument(
        "--sync-mark", action="append", default=None, metavar="VIDEO_S:LOG_S",
        help="With --video and --fps-csv: the same instant in both clocks. Twice (start and end) also measures drift.",
    )
    video.add_argument("--sync-uncertainty", type=float, default=None, metavar="MS", help="How far off the marks may be.")
    video.add_argument(
        "--sync-refine", action="store_true",
        help="Refine the marked offset by the uneven pacing seen in repeated frames; refused when there is no signal.",
    )
    scene_tools = parser.add_argument_group("scenes and textures for image generators (SceneLang)")
    scene_tools.add_argument(
        "--scenelang", action=_Once, type=Path, default=None, metavar="SCENE.yaml",
        help="Scene written in SceneLang. Alone: prompt, guide and box request. With the generated image: check it.",
    )
    scene_tools.add_argument(
        "--boxes", action=_Once, type=Path, default=None, metavar="FILE.json",
        help="With --scenelang and an image: where each element appeared, as fractions [x, y, width, height].",
    )
    scene_tools.add_argument(
        "--previous-round", action=_Once, type=Path, default=None, metavar="cena_relatorio.json",
        help="With --scenelang and an image: say what was fixed or broke since that report.",
    )
    scene_tools.add_argument(
        "--scene-draft", action="store_true", help="Read colors and light of one reference image as scene fields."
    )
    scene_tools.add_argument(
        "--texture", action="store_true", help="Check whether the image(s) repeat side by side without a visible seam."
    )
    scene_tools.add_argument(
        "--texture-request", action=_Once, type=Path, default=None, metavar="REQUEST.yaml",
        help="A repeatable surface to ask a generator for; prints the prompt, or checks images against it.",
    )
    scene_tools.add_argument(
        "--texture-convert", action="store_true",
        help="Make colour, height, normal and roughness files from the image(s) in --out-dir. All but colour are guesses.",
    )
    scene_tools.add_argument(
        "--texture-size", type=int, default=None, metavar="N",
        help="With --texture-convert: longest side, a power of two (default: nearest to the input).",
    )
    scene_tools.add_argument(
        "--seam", choices=("auto", "fix", "keep"), default="auto",
        help="With --texture-convert: mix away a seam only where one was found (auto), always (fix) or never (keep).",
    )
    scene_tools.add_argument(
        "--flatten-light", action="store_true", help="With --texture-convert: even out slow changes of brightness."
    )
    scene_tools.add_argument(
        "--height-invert", action="store_true", help="With --texture-convert: darker is higher."
    )
    scene_tools.add_argument(
        "--normal-strength", type=float, default=1.0, metavar="X", help="With --texture-convert: relief strength (default 1)."
    )
    replay = parser.add_argument_group("replay studio (16:9 replay from a recording and, optionally, its log)")
    replay.add_argument(
        "--replay-dir", action=_Once, type=Path, default=None, metavar="DIR",
        help="With --video: write the plan and preview images of a replay there. Renders nothing.",
    )
    replay.add_argument(
        "--replay-mark", action="append", default=None, metavar="SECOND[:comment]",
        help="A moment of the video you want in the replay; repeatable.",
    )
    replay.add_argument("--replay-before", type=float, default=2.0, metavar="S", help="Seconds before a moment (default 2).")
    replay.add_argument("--replay-after", type=float, default=2.0, metavar="S", help="Seconds after a moment (default 2).")
    replay.add_argument("--replay-max", type=int, default=6, metavar="N", help="Most moments in the replay (1..20, default 6).")
    replay.add_argument(
        "--replay-info", action=_Once, type=Path, default=None, metavar="FILE.json",
        help="What you tell about the machine (jogo, placa, driver, resolucao, preset, gerador_de_quadros).",
    )
    replay.add_argument(
        "--replay-render", action=_Once, type=Path, default=None, metavar="PLAN.json",
        help="Render an approved plan into replay.mp4 and manifesto.json.",
    )
    replay.add_argument(
        "--approve", action="store_true", help="With --replay-render: the person saw the previews and agreed."
    )
    audio = parser.add_argument_group("audio and audio-video")
    audio.add_argument(
        "--audio", type=Path, action="append", default=None,
        help="Audio (or media) file; twice to compare. WAV is read natively, other formats need ffmpeg.",
    )
    audio.add_argument("--av-sync", action="store_true", help="With --video: relate its audio track to the picture.")
    audio.add_argument("--audio-start", type=float, default=0.0, help="Seconds to skip (audio only).")
    audio.add_argument(
        "--audio-max-seconds", type=float, default=600.0,
        help=f"Longest window, up to {MAX_SECONDS_LIMIT} s (audio only, default 600).",
    )
    edges = parser.add_argument_group("edge analysis (--analyzers edge, or all,edge)")
    edges.add_argument("--edge-operator", choices=("scharr", "sobel"), default="scharr", help="Gradient operator.")
    edges.add_argument(
        "--edge-thresholds",
        default="0.03,0.08",
        help="Hysteresis 'low,high' in luma change per pixel (default: 0.03,0.08).",
    )
    pairs = parser.add_argument_group("registration and regions")
    pairs.add_argument(
        "--register",
        choices=("similarity", "homography"),
        default=None,
        help="Mode B: undo scale, rotation and translation (homography also small perspective) before comparing.",
    )
    pairs.add_argument(
        "--goals", action=_Once,
        type=Path,
        default=None,
        help="JSON (or YAML, with PyYAML) of per-entity goals to check against --regions.",
    )
    pairs.add_argument(
        "--regions", action=_Once,
        type=Path,
        default=None,
        help="JSON with named polygons, rectangles or mask images to measure (see references). With --panel: a brightness "
        "graph of each, where from_s and to_s say when it counts.",
    )
    return parser


def _print_error(err: VIAError, as_json: bool) -> int:
    if as_json:
        print(dumps_strict_json({"error": err.to_dict()}))
    else:
        print(f"Error [{err.code}]: {err.message}", file=sys.stderr)
    return 1


def _make_plan(args: argparse.Namespace, analyzers: set[str], is_default_all: bool, roi_mode: str) -> registry.Plan:
    return registry.plan(
        requested=analyzers,
        all_requested=is_default_all,
        image_count=len(args.images),
        has_fps_csv=args.fps_csv is not None,
        has_radiograph=args.radiograph is not None,
        has_frames=args.frames is not None,
        has_scene_targets=(args.multiscene_targets is not None or args.multiscene_baseline is not None
                           or args.multiscene_history is not None),
        has_neutral_sample=args.neutral_sample is not None,
        check_hdr=bool(args.check_hdr),
        roi_off=roi_mode == "off",
        has_register=args.register is not None,
        has_regions=args.regions is not None,
        has_goals=args.goals is not None,
        has_video=args.video is not None,
        has_motion=args.motion,
        has_audio=args.audio is not None,
        has_av_sync=args.av_sync,
        has_sync_marks=args.sync_mark is not None,
        has_replay_dir=args.replay_dir is not None,
        has_replay_plan=args.replay_render is not None,
    )


_PANEL_OPTIONS = {"compare_start", "compare_video", "regions", "panel", "video", "video_start", "video_max_frames", "video_width", "grid", "out_dir", "overwrite",
                  "json", "summary", "json_out"}


def _run_panel(args: argparse.Namespace) -> int:
    defaults = vars(_build_parser().parse_args([]))
    extra = sorted(k for k, v in vars(args).items() if k not in _PANEL_OPTIONS and v != defaults.get(k))
    if extra:
        flags = ", ".join("image inputs" if k == "images" else "--" + k.replace("_", "-") for k in extra)
        raise ValidationError("unsupported_option", f"--panel only renders the video panel. Not used with it: {flags}.")
    result = registry.load("video_panel")(args)
    payload = {"version": __version__, **result}
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if args.json and not args.summary:
        print(dumps_strict_json(payload))
    else:
        print("\n".join([*result["summary_pt"], *(f"Aviso: {w}" for w in result["warnings"]),
                         *(f"Arquivo: {f}" for f in result["files"])]))
    return 0


_SCAN_OPTIONS = {"thumbnails", "scan", "video", "video_start", "exclude_rect", "out_dir", "overwrite", "json", "summary", "json_out"}


def _run_scan(args: argparse.Namespace) -> int:
    defaults = vars(_build_parser().parse_args([]))
    extra = sorted(k for k, v in vars(args).items() if k not in _SCAN_OPTIONS and v != defaults.get(k))
    if extra:
        flags = ", ".join("image inputs" if k == "images" else "--" + k.replace("_", "-") for k in extra)
        raise ValidationError("unsupported_option", f"--scan reads the whole video to say where to look. Not used with it: {flags}.")
    result = registry.load("video_scan")(args)
    payload = {"version": __version__, **result}
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if args.json and not args.summary:
        print(dumps_strict_json(payload))
    else:
        print("\n".join([*result["summary_pt"], *(f"Aviso: {w}" for w in result["warnings"]),
                         *(f"Arquivo: {f}" for f in result["files"])]))
    return 0


# Options the scene and texture tools accept; anything else set beside them is refused, never ignored.
_SCENE_TOOL_OPTIONS = {"images", "scenelang", "boxes", "previous_round", "scene_draft", "texture", "texture_request",
                       "out_dir", "overwrite", "json", "mood", "summary", "json_out", "texture_convert",
                       "texture_size", "seam", "flatten_light", "height_invert", "normal_strength"}


def _scene_tool(args: argparse.Namespace) -> str | None:
    """The capability a scene or texture request selects, or None for the image analysis."""
    chosen = [
        name for name, used in (
            ("scene_check", args.scenelang is not None),
            ("scene_draft", args.scene_draft),
            ("texture_check", args.texture or (args.texture_request is not None and not args.texture_convert)),
            ("texture_convert", args.texture_convert),
        ) if used
    ]
    if not args.texture_convert:
        defaults = vars(_build_parser().parse_args([]))
        for name in ("texture_size", "seam", "flatten_light", "height_invert", "normal_strength"):
            if getattr(args, name) != defaults[name]:
                raise ValidationError("unsupported_option", f"--{name.replace('_', '-')} needs --texture-convert.")
    if not chosen:
        for flag, value in (("--boxes", args.boxes), ("--previous-round", args.previous_round)):
            if value is not None:
                raise ValidationError("unsupported_option", f"{flag} needs --scenelang.")
        return None
    if len(chosen) > 1:
        raise ValidationError("unsupported_option", "Use one of --scenelang, --scene-draft or --texture at a time.")
    defaults = vars(_build_parser().parse_args([]))
    extra = sorted(k for k, v in vars(args).items() if k not in _SCENE_TOOL_OPTIONS and v != defaults.get(k))
    if extra:
        flags = ", ".join("--" + k.replace("_", "-") for k in extra)
        raise ValidationError("unsupported_option", f"Not used with scenes or textures: {flags}.")
    if args.mood is not None and chosen[0] != "scene_draft":
        raise ValidationError("unsupported_option", "--mood needs --scene-draft here.")
    args.mood_name = None
    if args.mood is not None:
        from via.art_direction import parse_mood

        args.mood_name = parse_mood(args.mood)
    if chosen[0] == "scene_check" and not args.images:
        return "scene_plan"
    return chosen[0]


def _check_frames_alone(args: argparse.Namespace) -> None:
    if args.frames is not None and (args.images or args.fps_csv is not None or args.radiograph is not None):
        raise ValidationError("frames_exclusive", "--frames runs alone: do not mix it with images, FPS or radiograph.")


def _check_media_options(args: argparse.Namespace) -> None:
    """Reject option mixes of video, sequence and audio inputs that would otherwise be ignored in silence."""
    audio_window = args.audio_start != 0.0 or args.audio_max_seconds != 600.0
    if args.video is None:
        if args.probe_only or args.video_start or args.av_sync:
            raise ValidationError("video_required", "--probe-only, --video-start and --av-sync need --video.")
        if args.motion and args.frames is None:
            raise ValidationError("motion_needs_sequence", "--motion needs --frames (--video already includes it).")
        if args.audio is None and audio_window:
            raise ValidationError("audio_required", "--audio-start and --audio-max-seconds need --audio.")
        if not args.motion and args.audio is None and args.frames is None:
            return
    if args.audio is not None:
        limit = 2 if args.video is None else 1
        if len(args.audio) > limit:
            raise ValidationError("too_many_audio", f"At most {limit} --audio file(s) here, got {len(args.audio)}.")
    if args.video is not None:
        if audio_window:
            raise ValidationError("bad_video_option", "With --video the audio window follows the video window.")
        if args.probe_only and (args.audio is not None or args.av_sync):
            raise ValidationError("video_exclusive", "--probe-only reads metadata only: drop --audio and --av-sync.")
        if args.images or args.frames is not None or args.timestamps is not None or args.radiograph is not None:
            raise ValidationError(
                "video_exclusive",
                "--video takes only a frametime log beside it: do not mix it with images, frames, timestamps or radiograph.",
            )
        if args.probe_only and args.fps_csv is not None:
            raise ValidationError("video_exclusive", "--probe-only reads metadata only: drop --fps-csv.")
        if args.probe_only and (args.check_hdr or args.hdr_samples != 24):
            raise ValidationError("video_exclusive", "--probe-only reads metadata only: drop --check-hdr and --hdr-samples.")
    elif args.audio is not None:
        if (
            args.images or args.frames is not None or args.timestamps is not None
            or args.fps_csv is not None or args.radiograph is not None
        ):
            raise ValidationError(
                "audio_exclusive", "--audio runs alone or with --video: not with images, frames, FPS or radiograph."
            )
    _check_frames_alone(args)
    if args.probe_only and (args.report is not None or args.summary or args.query or args.verify or args.answer):
        raise ValidationError("video_exclusive", "--probe-only reads metadata only: no report or verification.")
    # Areas to leave out work on the analyses that compare frames; the panel only draws, and has --regions.
    takes_exclusion = (args.video is not None or (args.frames is not None and args.motion)) and args.panel is None and not args.probe_only
    unsupported = [
        flag for flag, used in (
            ("--capture-meta", args.capture_meta is not None), ("--register", args.register is not None),
            ("--regions", args.regions is not None), ("--goals", args.goals is not None), ("--auto-align", args.auto_align),
            ("--crop", args.crop is not None), ("--exclude-rect", args.exclude_rect is not None and not takes_exclusion),
            ("--zoom-at", args.zoom_at is not None),
            ("--roi", args.roi != "auto"), ("--neutral-sample", args.neutral_sample is not None),
            ("--check-hdr", args.check_hdr and args.video is None), ("--source-lossy", args.source_lossy), ("--same-camera", args.same_camera),
            ("--scene", args.scene is not None), ("--foliage", args.foliage), ("--suggest", args.suggest),
            ("--mood", args.mood is not None), ("--subject", args.subject is not None), ("--export-lut", args.export_lut is not None),
            ("--same-camera-only", args.same_camera_only is not None), ("--multiscene-targets", args.multiscene_targets is not None),
            ("--multiscene-baseline", args.multiscene_baseline is not None),
            ("--multiscene-history", args.multiscene_history is not None),
            ("--propose-regions", args.propose_regions is not None),
        ) if used
    ]
    if unsupported:
        raise ValidationError("unsupported_option", f"Not available for video, sequences or audio: {', '.join(unsupported)}.")
    if not 0 <= args.audio_start < float("inf"):
        raise ValidationError("bad_audio_option", "--audio-start must be zero or more seconds.")
    if not 0 < args.audio_max_seconds <= MAX_SECONDS_LIMIT:
        raise ValidationError("bad_audio_option", f"--audio-max-seconds must be above 0 and at most {MAX_SECONDS_LIMIT}.")
    if args.video_start < 0 or not args.video_start < float("inf"):
        raise ValidationError("bad_video_option", "--video-start must be zero or more seconds.")
    if not 3 <= args.video_max_frames <= MAX_FRAMES_LIMIT:
        raise ValidationError("bad_video_option", f"--video-max-frames must be 3..{MAX_FRAMES_LIMIT}.")
    if not 4 <= args.hdr_samples <= 240:
        raise ValidationError("bad_video_option", "--hdr-samples must be 4..240.")
    if not 64 <= args.video_width <= 1920:
        raise ValidationError("bad_video_option", "--video-width must be 64..1920.")


_PRINTED_ROWS = 60


def _shorten_rows(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep stdout small: long per-frame tables are replaced by the rows with most outliers."""
    sequence = payload.get("sequence")
    if not sequence or len(sequence.get("transitions", ())) <= _PRINTED_ROWS:
        return payload
    frames = sorted(sequence["frames"], key=lambda row: row["outlier_pct"] or 0.0, reverse=True)[:10]
    short = {key: value for key, value in sequence.items() if key not in ("transitions", "frames")}
    short["top_outlier_frames"] = frames
    short["rows_omitted"] = "Per-frame rows are written with --json-out."
    return {**payload, "sequence": short}


def _media_maps(args: argparse.Namespace, available: tuple[str, ...], warnings: list[str]) -> set[str]:
    """Every map of this mode by default; an explicit selection is intersected with what the mode offers."""
    if args.analyzers != "all":
        warnings.append("--analyzers does not apply to video, sequences or audio.")
    explicit = args.maps is not None or args.extra_maps
    maps = parse_maps(args.maps, args.extra_maps, args.no_overlay, args.out_dir is not None)
    if args.out_dir is not None and args.out_dir.exists() and not args.out_dir.is_dir():
        raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {args.out_dir}")
    if not explicit and args.out_dir is not None and not args.no_overlay:
        return set(available)
    if explicit and args.out_dir is None:
        warnings.append("--maps specified without --out-dir; no PNG overlays will be written.")
    elif maps and not maps & set(available):
        warnings.append(f"The maps here are: {', '.join(available)}. None was requested.")
    return maps & set(available)


def _emit_media(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    return emit_media(args, payload, _shorten_rows(payload))


def _run_from_report(args: argparse.Namespace) -> int:
    if not (args.verify or args.answer):
        raise ValidationError("verify_required", "--from-report needs --verify or --answer.")
    if (
        args.images or args.frames is not None or args.video is not None or args.audio is not None
        or args.fps_csv is not None or args.radiograph is not None or args.report is not None
        or args.source_lossy or args.summary or args.query or args.json_out is not None
    ):
        raise ValidationError("from_report_exclusive", "--from-report only takes --verify and --answer.")
    report = load_report(args.from_report)
    try:
        result = answer(report, args.claims) if args.answer else verify(report, args.claims)
    except (AttributeError, KeyError, TypeError) as exc:  # right shape, wrong value types
        raise ValidationError("bad_report", f"{args.from_report.name} holds unexpected values: {exc!r}") from exc
    if args.answer_out is not None:
        atomic_write_json({"analysis_id": report.get("analysis_id"), **result}, args.answer_out)
    print(dumps_strict_json({"analysis_id": report.get("analysis_id"), **result}))
    return 0


def _frame_pacing(args: argparse.Namespace, fps_result: dict[str, Any], samples: list[float]) -> None:
    """P95 and the frametime graph, only when ``--maps frame_pacing`` (or all) asks for them."""
    asked = {token.strip().lower() for token in (args.maps or "").split(",")} & {"frame_pacing", "all"}
    if not asked or args.no_overlay:
        return
    if args.out_dir is None:
        fps_result["warnings"].append("The frame pacing graph needs --out-dir; not written.")
        return
    if args.out_dir.exists() and not args.out_dir.is_dir():
        raise ValidationError("invalid_out_dir", f"--out-dir path exists and is not a directory: {args.out_dir}")
    from via.visualization import pacing

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = resolve_output_path(args.out_dir, f"{args.fps_csv.stem or 'fps'}_frame_pacing.png", args.overwrite)
    fps_result["frametime_p95_ms"] = pacing.render_frame_pacing(samples, fps_result, Path(path))
    fps_result["artifacts"] = {"frame_pacing": str(path)}


def _run_sequence(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {"version": __version__, "schema_version": SCHEMA_VERSION, "mode": "sequence"}
    if args.probe_only:
        payload["media"] = registry.load("media_probe")(args.video)
        from via.analyzers.media_probe import frame_timestamps_ms, incomplete_warning

        cut: list[str] = []
        readable = len(frame_timestamps_ms(args.video, cut))
        if cut:
            payload["warnings"] = [incomplete_warning(cut[0], payload["media"], readable)]
    else:
        warnings: list[str] = []
        with_audio = args.audio is not None or args.av_sync
        available = TEMPORAL_MAPS + (AUDIO_MAPS[:-1] + AV_MAPS if with_audio else ())
        if args.fps_csv is not None:
            available += ("frame_pacing",)
        maps = _media_maps(args, available, warnings)
        args.hdr_video = args.video is not None and (args.check_hdr or "hdr_brightness" in (args.claims or ()))
        payload.update(registry.load("motion")(args, grid=parse_grid(args.grid), maps=maps - {"frame_pacing"}))
        payload["warnings"] = warnings + payload["warnings"]
        if args.fps_csv is not None:
            _add_log(args, payload)
        if args.replay_dir is not None:
            return _plan_replay(args, payload)
    return _emit_media(args, payload)


def _plan_replay(args: argparse.Namespace, payload: dict[str, Any]) -> int:
    report = build_media_report(payload, source_files(args))
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if args.report is not None:
        atomic_write_json(report, args.report)
    result = registry.load("replay_plan")(args, payload, report)
    print(dumps_strict_json({"version": __version__, "warnings": payload["warnings"], "replay": result}))
    return 0


def _check_sync(args: argparse.Namespace) -> None:
    """Refuse wrong alignment options before any file is read."""
    if args.sync_mark is None:
        if args.sync_refine or args.sync_uncertainty is not None:
            raise ValidationError("unsupported_option", "--sync-refine and --sync-uncertainty need --sync-mark.")
        return
    from via.analyzers import correlation

    if args.video is None or args.fps_csv is None or args.probe_only:
        raise ValidationError("unsupported_option", "--sync-mark aligns --video with --fps-csv: give both.")
    correlation.parse_marks(args.sync_mark)
    if args.sync_uncertainty is not None and not 1.0 <= args.sync_uncertainty <= 10000.0:
        raise ValidationError("bad_sync_mark", "--sync-uncertainty is between 1 and 10000 ms.")


def _check_replay(args: argparse.Namespace) -> None:
    """Refuse wrong replay options before any file is read."""
    planning = (args.replay_mark, args.replay_info)
    changed = (args.replay_before, args.replay_after, args.replay_max) != (2.0, 2.0, 6)
    if args.replay_render is not None:
        other = (args.images, args.video, args.frames, args.audio, args.fps_csv, args.radiograph, args.report,
                 args.json_out, args.sync_mark, args.from_report, *planning)
        if any(other) or changed:
            raise ValidationError("unsupported_option", "--replay-render takes only --approve and --replay-dir.")
        return
    if args.approve:
        raise ValidationError("unsupported_option", "--approve needs --replay-render.")
    if args.replay_dir is None:
        if any(planning) or changed:
            raise ValidationError("unsupported_option", "The --replay options need --replay-dir.")
        return
    if args.video is None or args.probe_only:
        raise ValidationError("unsupported_option", "--replay-dir needs --video.")
    if args.summary or args.query or args.verify or args.answer:
        raise ValidationError("unsupported_option", "--replay-dir writes its own report: ask about it with --from-report.")
    if not (0 <= args.replay_before <= 10 and 0.5 <= args.replay_after <= 10):
        raise ValidationError("bad_replay_option", "--replay-before is 0..10 s and --replay-after 0.5..10 s.")
    if not 1 <= args.replay_max <= 20:
        raise ValidationError("bad_replay_option", "--replay-max is 1..20.")


_TWO_CLOCKS = (
    "The log and the video use different clocks and were not synchronized: do not match a time in one "
    "to a moment in the other."
)


def _add_log(args: argparse.Namespace, payload: dict[str, Any]) -> None:
    """Measure the frametime log given with a video. Without marks the two stay apart, each on its own clock."""
    samples: list[float] = []
    log: dict[str, Any] = {}
    video_times = payload.pop("_frame_times_s", None)
    result = registry.load("fps")(
        args.fps_csv, source_hint=args.fps_source, samples=samples, process=args.fps_process, timeline=log
    )
    payload["fps"] = result
    payload["fps_diagnostics"] = build_fps_diagnostics(result, lang=args.lang)
    if result.get("measurable"):
        _frame_pacing(args, result, samples)
    if args.sync_mark is not None:
        _align_log(args, payload, result, log, video_times)
    if payload.get("log_sync", {}).get("status") != "synchronized":
        payload["warnings"].append(_TWO_CLOCKS)


def _align_log(
    args: argparse.Namespace, payload: dict[str, Any], fps: dict[str, Any], log: dict[str, Any],
    video_times: list[float] | None,
) -> None:
    from via.analyzers import correlation

    why = None
    if not fps.get("measurable"):
        why = fps.get("error") or "The frametime log could not be measured."
    elif video_times is None:
        why = "The video frames have no usable timestamps."
    if why is None:
        from via.pipeline.video import scan_repeats

        marks = correlation.parse_marks(args.sync_mark)
        rows = payload["sequence"]["transitions"]
        duplicate, cut = [row["duplicate"] for row in rows], [row["probable_cut"] for row in rows]
        first = marks[0][0] - marks[0][1]
        margin = 1.0 + (args.sync_uncertainty or 0.0) / 1000.0
        reach = (max(0.0, first - margin), first + 1.02 * float(log["end_s"][-1]) + margin)
        if video_times[0] > reach[0] + 0.05 or video_times[-1] < reach[1]:
            # The full analysis covers a short window; the log may run far past it.
            scan = scan_repeats(args.video, payload["media"], args.video_width, *reach)
            if scan is not None and len(scan["times_s"]) > len(video_times):
                known = {round(t, 4) for t, is_cut in zip(video_times[1:], cut) if is_cut}
                video_times, duplicate = scan["times_s"], scan["duplicate"]
                cut = [round(t, 4) in known for t in video_times[1:]]
                payload["sequence"]["repeat_scan"] = {
                    "count": sum(duplicate), "frames": len(video_times),
                    "start_s": round(video_times[0], 3), "end_s": round(video_times[-1], 3),
                }
        sync, found = registry.load("log_video_sync")(
            marks=marks, uncertainty_ms=args.sync_uncertainty,
            refine=args.sync_refine, log=log, stutter_threshold_ms=fps["stutter_threshold_ms"],
            generated="frame_generation" in fps, frame_type_column=log["frame_type_column"],
            video={
                "times_s": video_times,
                "duplicate": duplicate,
                "cut": cut,
            },
        )
    else:
        sync, found = {"status": "not_synchronized", "reason": why}, None
    payload["log_sync"] = sync
    if found is not None:
        if "repeat_scan" in payload["sequence"]:
            for event in found["events"]:
                event["evidence"] = ["fps:stutter_count", "seq:repeat_scan.count"]
        payload["warnings"].extend(found.pop("warnings"))
        payload["correlations"] = found
    if sync["status"] != "synchronized":
        payload["warnings"].append(f"--sync-mark was not used: {sync['reason']}")
    elif sync.get("refine", {}).get("status") == "refused":
        payload["warnings"].append(f"--sync-refine was not applied: {sync['refine']['reason']}")
    if args.sync_mark is not None and len(args.sync_mark) == 1 and sync["status"] == "synchronized":
        payload["warnings"].append("One mark gives the offset only: a drift between the two clocks was not measured.")


def _run_audio(args: argparse.Namespace) -> int:
    payload: dict[str, Any] = {"version": __version__, "schema_version": SCHEMA_VERSION, "mode": "audio"}
    warnings: list[str] = []
    maps = _media_maps(args, AUDIO_MAPS, warnings)
    payload.update(registry.load("audio")(args, maps=maps))
    payload["warnings"] = warnings + payload["warnings"]
    return _emit_media(args, payload)


def _run_temporal(args: argparse.Namespace) -> int:
    _check_frames_alone(args)
    if args.verify is not None or args.answer:
        raise ValidationError("unsupported_option", "Add --motion to verify claims about --frames.")
    if args.source_lossy:
        raise ValidationError("unsupported_option", "--source-lossy applies to still images.")
    unused = [flag for flag, used in (("--report", args.report is not None), ("--summary", args.summary), ("--query", bool(args.query))) if used]
    if unused:
        raise ValidationError("unsupported_option", f"Add --motion to use {', '.join(unused)} with --frames.")
    payload = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "mode": "temporal",
        "temporal": registry.load("temporal")(args.frames, args.timestamps),
    }
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    print(dumps_strict_json(payload))
    return 0


def _run_propose_regions(args: argparse.Namespace) -> int:
    import numpy as np
    from PIL import Image

    from via.analyzers.region_tools import propose_regions

    if len(args.images) != 1 or args.regions is not None:
        raise ValidationError("propose_needs_one_image", "--propose-regions takes exactly one image and no --regions.")
    ignored = [
        flag for flag, used in (
            ("--analyzers", args.analyzers is not None and args.analyzers != "all"), ("--out-dir", args.out_dir is not None),
            ("--report", args.report is not None), ("--verify", args.verify is not None),
            ("--json-out", args.json_out is not None),
        ) if used
    ]
    if ignored:
        raise ValidationError("unsupported_option", "--propose-regions runs alone; remove " + ", ".join(ignored) + ".")
    folder = args.propose_regions
    if folder.exists() and not folder.is_dir():
        raise ValidationError("invalid_out_dir", f"--propose-regions path is not a directory: {folder}")
    image, _ = load_and_prepare_image(args.images[0], max_megapixels=parse_max_megapixels(args.max_megapixels))
    folder.mkdir(parents=True, exist_ok=True)
    items, shown = [], []
    for index, proposal in enumerate(propose_regions(image), start=1):
        name = f"proposal_{index}"
        mask = Image.fromarray(proposal["mask"].astype(np.uint8) * 255)
        mask = mask.resize((mask.width * 4, mask.height * 4), Image.Resampling.NEAREST)
        path = atomic_save_png(mask, resolve_output_path(folder, f"{name}.png", args.overwrite))
        items.append({"name": name, "mask": path.name})
        shown.append({"name": name, **{k: proposal[k] for k in ("area_pct", "box_pct", "mean_rgb")}})
    target = atomic_write_json({"regions": items}, resolve_output_path(folder, "regions.json", args.overwrite))
    print(dumps_strict_json({
        "version": __version__, "regions_file": str(target), "proposals": shown,
        "note": "Connected areas of similar color, not recognised objects. Look at the masks, keep the ones "
                "that matter and rename them before using --regions.",
    }))
    return 0


def _multiscene_history(path: Path, style: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    """Append this run to ``path`` and report how each figure moved since the previous entry."""
    entries: list[Any] = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))["entries"]
        except (OSError, ValueError, KeyError, TypeError):
            entries = None
        if not isinstance(entries, list) or not all(isinstance(e, dict) and isinstance(e.get("scenes"), dict) for e in entries):
            raise ValidationError("invalid_history", f"Not a multi-scene history file, left untouched: {path}")
    entry = {
        "version": __version__, "style": style,
        "scenes": {s["scene"]: s["metrics_snapshot"] for s in evaluation["scenes"]},
    }
    previous = entries[-1] if entries else None
    changes: dict[str, Any] = {}
    if previous:
        for scene, figures in entry["scenes"].items():
            before = previous["scenes"].get(scene, {})
            moved = {
                k: round(v - before[k], 4)
                for k, v in figures.items()
                if isinstance(v, (int, float)) and isinstance(before.get(k), (int, float))
            }
            if moved:
                changes[scene] = moved
        if previous.get("style") != style:
            evaluation["warnings"].append(
                f"The previous history entry used style {previous.get('style')!r}, this one {style!r}: "
                "the references may not be compatible."
            )
    atomic_write_json({"entries": [*entries, entry][-200:]}, path)
    return {"entries": min(len(entries) + 1, 200), "change_since_previous": changes}


def _run_multiscene(args: argparse.Namespace, results: list[dict[str, Any]]) -> dict[str, Any]:
    evaluate = registry.load("multiscene")
    from via.analyzers.multiscene import load_targets_json

    targets = load_targets_json(args.multiscene_targets) if args.multiscene_targets is not None else None
    baseline = None
    other_style = None
    if args.multiscene_baseline is not None:
        raw = json.loads(args.multiscene_baseline.read_text(encoding="utf-8"))
        baseline = raw["results"] if isinstance(raw, dict) and isinstance(raw.get("results"), list) else raw
        other_style = raw.get("style") if isinstance(raw, dict) else None
    evaluation = evaluate(results, targets, baseline_reports=baseline)
    if other_style is not None and other_style != args.style:
        evaluation["warnings"].append(
            f"The baseline was analyzed with style {other_style!r} and this run with {args.style!r}: "
            "the references may not be compatible."
        )
    if args.multiscene_history is not None:
        evaluation["history"] = _multiscene_history(args.multiscene_history, args.style, evaluation)
    return evaluation


_BATCH_PASSTHROUGH = ("source_lossy", "foliage", "same_camera", "auto_align", "auto_trim_bars")
_BATCH_ART = ("suggest", "mood", "subject", "export_lut")
_BATCH_VALUES = ("crop", "style", "analysis_width", "grid", "align_mode", "max_megapixels", "lang")


def _zoom_points(args: argparse.Namespace) -> list[tuple[float, float]]:
    if args.zoom_at is None:
        return []
    if not args.images or args.out_dir is None or args.no_overlay:
        raise ValidationError("unsupported_option", "--zoom-at needs an image and --out-dir, without --no-overlay.")
    points = []
    for text in args.zoom_at:
        try:
            x, y = (float(v) for v in text.split(","))
        except ValueError:
            raise ValidationError("bad_zoom_point", f"--zoom-at takes x,y in percent, not '{text}'.") from None
        if not (0 <= x <= 100 and 0 <= y <= 100):
            raise ValidationError("bad_zoom_point", f"--zoom-at is in percent, 0 to 100: '{text}'.")
        points.append((x, y))
    if len(points) > 6:
        raise ValidationError("bad_zoom_point", "--zoom-at takes at most 6 points.")
    return points


def _folder_only(args: argparse.Namespace) -> list[str]:
    return [flag for flag, used in (("--noise-dir", args.noise_dir is not None), ("--target-dir", args.target_dir is not None),
                                    ("--jobs", args.jobs != 1)) if used]


def _run_batch(args: argparse.Namespace) -> int:
    """--compare-dirs and --diff-reports run on their own: nothing else is read."""
    from via import batch
    from via.passes import load_passes

    if args.compare_dirs and args.diff_reports:
        raise ValidationError("conflicting_modes", "Use --compare-dirs or --diff-reports, not both.")
    others = [
        flag for flag, used in (
            ("image paths", bool(args.images)), ("--video", args.video is not None), ("--audio", args.audio is not None),
            ("--frames", args.frames is not None), ("--fps-csv", args.fps_csv is not None),
            ("--radiograph", args.radiograph is not None), ("--report", args.report is not None),
            ("--verify", args.verify is not None), ("--answer", args.answer), ("--json-out", args.json_out is not None),
            ("--capture-meta", args.capture_meta is not None and bool(args.diff_reports)), ("--regions", args.regions is not None),
            ("--maps", args.maps is not None), ("--zoom-at", args.zoom_at is not None),
        ) if used
    ]
    if args.diff_reports and args.analyzers not in (None, "all"):
        others.append("--analyzers")
    if others:
        raise ValidationError("unsupported_option", "Folder and report comparison run alone; remove " + ", ".join(others) + ".")
    if used := ["--" + n.replace("_", "-") for n in _BATCH_ART if getattr(args, n)]:
        raise ValidationError("unsupported_option", f"{', '.join(used)} work on one pair, not on folders or saved reports.")
    vouched = None
    if args.same_camera_only is not None:
        if args.diff_reports or args.same_camera:
            raise ValidationError("unsupported_option", "--same-camera-only goes with --compare-dirs, and replaces --same-camera.")
        vouched = [name.strip() for name in args.same_camera_only.split(",") if name.strip()]
        if not vouched:
            raise ValidationError("bad_scene_names", "--same-camera-only needs at least one scene name.")
    if not 1 <= args.jobs <= 16:
        raise ValidationError("bad_jobs", "--jobs must be 1 to 16.")
    if args.diff_reports and (used := _folder_only(args)):
        raise ValidationError("unsupported_option", f"{', '.join(used)} need --compare-dirs.")
    passes = load_passes(args.gpu_passes) if args.gpu_passes is not None else None
    frametime = _frametimes(args)
    environment = None
    if args.compare_dirs and args.capture_meta is not None:
        from via.environment import load_environment

        if len(args.capture_meta) != 2:
            raise ValidationError("capture_meta_count", "With --compare-dirs give two --capture-meta files: before, then after.")
        environment = load_environment(args.capture_meta, 2)
    if args.diff_reports:
        result = batch.diff_reports(*args.diff_reports, same_camera=args.same_camera)
    else:
        defaults = _build_parser().parse_args([])
        extra = ["--" + n.replace("_", "-") for n in _BATCH_PASSTHROUGH if getattr(args, n)]
        for name in _BATCH_VALUES:
            if getattr(args, name) != getattr(defaults, name):
                extra += ["--" + name.replace("_", "-"), str(getattr(args, name))]
        for rect in args.exclude_rect or []:
            extra += ["--exclude-rect", rect]
        result = batch.compare_dirs(
            *args.compare_dirs, passthrough=extra, same_camera=args.same_camera, scene=args.scene,
            out_dir=args.out_dir, auto_regions=args.auto_regions, same_camera_only=vouched, analyzers=args.analyzers or "all",
            noise=args.noise_dir, target=args.target_dir, jobs=args.jobs, overwrite=args.overwrite,
        )
    if passes:
        result["gpu_passes"] = passes
    if frametime:
        result["frametime"] = frametime
    if environment:
        result["environment"] = environment
    batch.write_outputs(result, args.out_dir, args.json, args.lang)
    return 1 if result["errors"] and not result["scenes"] else 0


def _frametimes(args: argparse.Namespace) -> dict[str, Any] | None:
    if args.fps_compare is None:
        return None
    from via import batch

    return batch.compare_frametimes(*args.fps_compare, source=args.fps_source, process=args.fps_process)


def _run_segments(args: argparse.Namespace) -> int:
    defaults = vars(_build_parser().parse_args([]))
    allowed = {"compare_segments", "video", "compare_video", "out_dir", "overwrite", "lang", "json",
               "exclude_rect", *_BATCH_VALUES, "auto_trim_bars", "foliage"}
    extra = sorted(k for k, v in vars(args).items() if k not in allowed and v != defaults.get(k))
    if extra:
        flags = ", ".join("image inputs" if k == "images" else "--" + k.replace("_", "-") for k in extra)
        raise ValidationError("unsupported_option", f"Not used with --compare-segments: {flags}.")
    if args.video is None or args.out_dir is None:
        raise ValidationError("missing_input", "--compare-segments needs --video and --out-dir.")
    from via import batch
    from via.core import resolve_output_path

    passthrough = ["--" + n.replace("_", "-") for n in ("auto_trim_bars", "foliage") if getattr(args, n)]
    for name in _BATCH_VALUES:
        if getattr(args, name) != defaults[name]:
            passthrough += ["--" + name.replace("_", "-"), str(getattr(args, name))]
    for rect in args.exclude_rect or []:
        passthrough += ["--exclude-rect", rect]
    result = batch.compare_segments(
        args.compare_segments, args.video, args.compare_video or args.video, out_dir=args.out_dir,
        passthrough=passthrough, overwrite=args.overwrite,
    )
    text = batch.segments_markdown(result, args.lang)
    table = resolve_output_path(args.out_dir, "segments.md", args.overwrite)
    table.write_text(text, encoding="utf-8")
    atomic_write_json(result, table.with_suffix(".json"))
    print(dumps_strict_json(result) if args.json else text)
    return 0


def _run_fps_compare(args: argparse.Namespace) -> int:
    defaults = vars(_build_parser().parse_args([]))
    allowed = {"fps_compare", "fps_source", "fps_process", "lang", "json", "json_out", "overwrite"}
    extra = sorted(k for k, v in vars(args).items() if k not in allowed and v != defaults.get(k))
    if extra:
        flags = ", ".join("image inputs" if k == "images" else "--" + k.replace("_", "-") for k in extra)
        raise ValidationError("unsupported_option", f"--fps-compare runs alone or with --compare-dirs. Not used with it: {flags}.")
    from via import batch

    data = _frametimes(args)
    if args.json_out is not None:
        atomic_write_json(data, args.json_out)
    print(dumps_strict_json(data) if args.json else "\n".join(batch.frametime_markdown(data, args.lang != "en")))
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.list_capabilities:
        print(dumps_strict_json({"version": __version__, "capabilities": registry.describe()}))
        return 0
    if args.list_claims:
        print(dumps_strict_json({"version": __version__, "claims": list_claims()}))
        return 0
    if args.plan:
        # These run before the planner is reached, so "--plan" would do the work it promises not to do.
        runs = [flag for flag, used in (
            ("--compare-dirs", args.compare_dirs), ("--diff-reports", args.diff_reports), ("--replay-render", args.replay_render is not None),
            ("--palette", args.palette), ("--panel", args.panel is not None), ("--scan", args.scan),
            ("--from-report", args.from_report is not None), ("that scene or texture tool", _scene_tool(args) is not None),
            ("--fps-compare", args.fps_compare is not None), ("--compare-segments", args.compare_segments is not None),
        ) if used]
        if runs:
            raise ValidationError("unsupported_option", f"--plan does not cover {', '.join(runs)}: run it without --plan.")
    if args.compare_segments is not None:
        return _run_segments(args)
    if args.fps_compare is not None and not (args.compare_dirs or args.diff_reports):
        return _run_fps_compare(args)
    if args.palette:
        from via.pipeline.palette import run_palette

        return run_palette(args, _build_parser())
    if args.base_color is not None:
        raise ValidationError("unsupported_option", "--base-color needs --palette.")
    if args.ignore_sky:
        raise ValidationError("unsupported_option", "--ignore-sky needs --palette.")
    if args.panel is not None:
        return _run_panel(args)
    if args.compare_start is not None or args.compare_video is not None:
        raise ValidationError("unsupported_option", "--compare-start and --compare-video need --panel.")
    if args.thumbnails and not (args.scan and args.out_dir is not None):
        raise ValidationError("unsupported_option", "--thumbnails needs --scan and --out-dir.")
    if args.scan:
        return _run_scan(args)
    bridge = _scene_tool(args)
    if bridge is not None:
        result = registry.load(bridge)(args)
        payload = {"version": __version__, **result}
        if args.json_out is not None:
            atomic_write_json(payload, args.json_out)
        if args.summary and "summary_pt" in result:
            print("\n".join([*result["summary_pt"], *(f"Aviso: {w}" for w in result["warnings"])]))
        elif args.json or "summary_pt" not in result:
            print(dumps_strict_json(payload))
        else:
            print("\n".join([*result["summary_pt"], *(f"Aviso: {w}" for w in result["warnings"]),
                             *(f"Arquivo: {f}" for f in result["files"])]))
            for key in ("prompt", "next_prompt"):
                if key in result and args.out_dir is None:
                    print(f"\n--- {key} ---\n{result[key]}")
        return 0
    if args.fps_process is not None and args.fps_csv is None and args.fps_compare is None:
        raise ValidationError("unsupported_option", "--fps-process needs --fps-csv.")
    _check_replay(args)
    if args.replay_render is not None:
        result = registry.load("replay_render")(args.replay_render, args.replay_dir, args.approve)
        print(dumps_strict_json({"version": __version__, "replay": result}))
        return 0
    _check_sync(args)
    if args.compare_dirs or args.diff_reports:
        return _run_batch(args)
    if used := _folder_only(args):
        raise ValidationError("unsupported_option", f"{', '.join(used)} need --compare-dirs.")
    if args.auto_regions:
        raise ValidationError("unsupported_option", "--auto-regions needs --compare-dirs.")
    if args.scene is not None:
        from via.scene import SCENES

        if args.scene not in SCENES:
            raise ValidationError("bad_scene", f"--scene must be one of: {', '.join(SCENES)}.")
    if args.same_camera and len(args.images) < 2:
        raise ValidationError("unsupported_option", "--same-camera needs two images.")
    if args.same_camera_only is not None:
        raise ValidationError("unsupported_option", "--same-camera-only needs --compare-dirs.")
    if (args.mood is not None or args.subject is not None) and not args.suggest:
        raise ValidationError("unsupported_option", "--mood needs --suggest or --palette, and --subject needs --suggest.")
    if args.suggest and not args.images and args.video is None and args.audio is None and args.frames is None:
        raise ValidationError("missing_input", "--suggest needs an image, or two (yours first, then the look you like).")
    if args.suggest and (args.summary or args.query or args.answer or args.verify):
        raise ValidationError("unsupported_option", "--suggest prints its own text: use it without --summary, --query, --answer or --verify.")
    if args.export_lut is not None:
        if len(args.images) != 2:
            raise ValidationError("unsupported_option", "--export-lut needs exactly two images.")
        if args.export_lut.suffix.lower() != ".cube" or not args.export_lut.parent.is_dir():
            raise ValidationError("bad_lut_path", "--export-lut takes a .cube file in an existing folder.")
    args.mood_name = None
    if args.mood is not None:
        from via.art_direction import parse_mood

        args.mood_name = parse_mood(args.mood)
    if args.gpu_passes is not None and len(args.images) < 2:
        raise ValidationError("unsupported_option", "--gpu-passes needs two images or --compare-dirs.")
    args.answer = args.answer or args.answer_out is not None
    args.zoom_points = _zoom_points(args)
    args.claims = parse_claims(args.verify) if args.verify is not None else None
    if args.from_report is not None:
        return _run_from_report(args)

    if args.register is not None and args.auto_align:
        raise ValidationError("conflicting_alignment", "Use --register or --auto-align, not both.")

    if args.plan:
        _check_media_options(args)
        _check_frames_alone(args)
        analyzers, is_default_all = parse_analyzers(args.analyzers)
        if args.check_hdr:
            analyzers.add("hdr")
        if args.suggest or args.export_lut is not None:
            analyzers.add("look")
        roi_mode, _ = parse_roi_spec(args.roi)
        plan = _make_plan(args, analyzers, is_default_all, roi_mode)
        print(dumps_strict_json({"version": __version__, "plan": plan.to_dict()}))
        return 0

    _check_media_options(args)
    if args.propose_regions is not None:
        if args.video is not None or args.audio is not None or args.frames is not None:
            raise ValidationError("propose_needs_one_image", "--propose-regions takes exactly one image.")
        return _run_propose_regions(args)
    if args.video is not None or args.motion:
        return _run_sequence(args)
    if args.audio is not None:
        return _run_audio(args)

    if args.frames is not None:
        return _run_temporal(args)

    if not args.images and args.fps_csv is None and args.radiograph is None:
        if args.claims and args.report is None and not (args.answer or args.summary or args.query) and args.json_out is None:
            # Nothing to analyze: every claim that needs input is refused with what it lacks.
            print(dumps_strict_json({"analysis_id": None, **verify(None, args.claims)}))
            return 0
        raise ValidationError(
            "missing_input",
            "Provide at least one image path, --fps-csv <path>, or --radiograph <path>.",
        )

    grid = parse_grid(args.grid)
    analysis_width = parse_analysis_width(args.analysis_width)
    max_megapixels = parse_max_megapixels(args.max_megapixels)
    crop_pct = parse_crop(args.crop) if args.crop is not None else None
    exclude_rects_pct = parse_exclude_rects(args.exclude_rect)
    neutral_sample = parse_neutral_sample(args.neutral_sample) if args.neutral_sample is not None else None
    roi_mode, roi_box_pct = parse_roi_spec(args.roi)
    analyzers, is_default_all = parse_analyzers(args.analyzers)
    if args.check_hdr:
        analyzers.add("hdr")
    if args.suggest or args.export_lut is not None:
        analyzers.add("look")
    subject_box = parse_subject(args.subject) if args.subject is not None else None
    plan = _make_plan(args, analyzers, is_default_all, roi_mode)

    environment = load_environment(args.capture_meta, len(args.images)) if args.capture_meta else None

    fps_result: dict[str, Any] | None = None
    fps_diag: dict[str, Any] | None = None
    if args.fps_csv is not None:
        samples: list[float] = []
        fps_result = registry.load("fps")(
            args.fps_csv, source_hint=args.fps_source, samples=samples, process=args.fps_process
        )
        fps_diag = build_fps_diagnostics(fps_result, lang=args.lang)
        if fps_result.get("measurable"):
            _frame_pacing(args, fps_result, samples)

    rad_result: dict[str, Any] | None = None
    if args.radiograph is not None:
        rad_result = registry.load("radiograph")(
            args.radiograph, allow_8bit_downscale=bool(args.allow_8bit_downscale)
        )

    # Standalone telemetry / radiograph mode (no standard images supplied)
    if not args.images:
        mode = "radiograph_calibration" if (rad_result is not None and fps_result is None) else "fps_only"
        payload: dict[str, Any] = {
            "version": __version__,
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "style": args.style,
            "analyzers": (["fps"] if fps_result is not None else [])
            + (["radiograph"] if rad_result is not None else []),
            "analysis_resolution": None,
            "results": [],
        }
        if fps_result is not None:
            payload["fps"] = fps_result
            payload["fps_diagnostics"] = fps_diag
            payload["diagnostics"] = fps_diag
        if rad_result is not None:
            payload["radiograph"] = rad_result
        return emit(payload, args, environment, grid)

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

    edge_thresholds = parse_edge_thresholds(args.edge_thresholds)

    regions = None
    if args.regions is not None:
        from via.analyzers.semantic_roi import load_regions

        regions = load_regions(args.regions)
    goals = None
    if args.goals is not None:
        if regions is None:
            raise ValidationError("goals_need_regions", "--goals needs --regions: goals are checked on annotated regions.")
        from via.analyzers.goals import load_goals

        goals = load_goals(args.goals)

    global_warnings: list[str] = []
    if (args.extra_maps or args.maps) and args.out_dir is None:
        global_warnings.append(
            "--extra-maps/--maps specified without --out-dir; no PNG overlays will be written."
        )

    if args.maps and "all" not in args.maps.lower():
        for present, maps_needed, wanted_option in (
            ("color" in analyzers, {"banding"}, "the color analyzer (--analyzers all)"),
            ("edge" in analyzers, EDGE_MAPS, "the edge analyzer (--analyzers all,edge)"),
            ("frequency" in analyzers, FREQUENCY_MAPS, "the frequency analyzer (--analyzers all,frequency)"),
            ("tone" in analyzers, TONE_MAPS, "the tone analyzer (--analyzers all,tone)"),
            ("chroma" in analyzers, CHROMA_MAPS, "the chroma analyzer (--analyzers all,chroma)"),
            (args.fps_csv is not None, {"frame_pacing"}, "--fps-csv"),
            ("ssim" in analyzers, SSIM_MAPS, "the ssim analyzer (--analyzers all,ssim) and two images"),
            ("look" in analyzers, LOOK_MAPS, "the look analyzer (--suggest, or --analyzers all,look)"),
            ("structure" in analyzers, STRUCTURE_MAPS, "the structure analyzer (--analyzers all,structure)"),
            (regions is not None, {"regions"}, "--regions"),
            (args.register is not None, {"registration"}, "--register"),
            (False, set(TEMPORAL_MAPS), "--video, or --frames with --motion"),
            (False, set(AUDIO_MAPS) | set(AV_MAPS), "--audio, or --video with --av-sync"),
        ):
            unused = sorted(requested_maps & maps_needed)
            if unused and not present:
                global_warnings.append(f"Map(s) {', '.join(unused)} need {wanted_option}; not written.")

    options = RunOptions(
        args=args, analyzers=analyzers, plan=plan, grid=grid, analysis_width=analysis_width,
        max_megapixels=max_megapixels, crop_pct=crop_pct, exclude_rects_pct=exclude_rects_pct,
        source_lossy=args.source_lossy,
        neutral_sample=neutral_sample, roi_mode=roi_mode, roi_box_pct=roi_box_pct,
        requested_maps=requested_maps, colormap=args.colormap, edge_operator=args.edge_operator,
        edge_thresholds=edge_thresholds, register=args.register is not None, regions=regions, goals=goals,
    )
    results, size = analyze_images(options, global_warnings)

    payload = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "mode": "comparison" if len(args.images) > 1 else "single",
        "style": args.style,
        "analyzers": sorted(analyzers) + (["fps"] if fps_result is not None else []),
        "analysis_resolution": {"width": size[0], "height": size[1]},
        "results": results,
    }
    if fps_result is not None:
        payload["fps"] = fps_result
        payload["fps_diagnostics"] = fps_diag
    if rad_result is not None:
        payload["radiograph"] = rad_result
    if "multiscene" in plan.selected:
        payload["multiscene"] = _run_multiscene(args, results)
    if environment is not None:
        payload["environment"] = environment
    if args.same_camera:
        payload["same_camera"] = True
    if args.gpu_passes is not None:
        from via.passes import load_passes

        payload["gpu_passes"] = load_passes(args.gpu_passes)
    if args.export_lut is not None and not (results[1].get("look_change") or {}).get("lut_file"):
        change = results[1].get("look_change") or {}
        why = change.get("reason") or "the two images could not be compared pixel by pixel"
        print(f"LUT not written: {why}.", file=sys.stderr)
    if args.suggest:
        from via.pipeline.suggest import suggest

        return suggest(payload, args, environment, subject_box)
    return emit(payload, args, environment, grid)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the Visual Inference Analyzer CLI and map every failure to a structured error."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    wants_json = any(a in raw_argv for a in ("--json", "--summary", "--list-capabilities", "--list-claims", "--plan")) or any(
        a.startswith(("--scenelang", "--scene-draft", "--texture", "--boxes", "--previous-round", "--replay", "--approve", "--verify", "--answer", "--from-report", "--query", "--frames", "--video", "--motion", "--probe-only", "--audio", "--av-sync")) for a in raw_argv
    )

    try:
        args = _build_parser().parse_args(raw_argv)
        wants_json = wants_json or bool(args.json)
        with protected_inputs(input_paths(args)):
            check_outputs(args)
            return _run(args)
    except VIAError as err:
        return _print_error(err, as_json=wants_json)
    except BrokenPipeError:
        raise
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
    try:
        code = run_cli(argv)
        sys.stdout.flush()
    except BrokenPipeError:
        # The reader left (``| head``). Point stdout at nothing so the final flush stays quiet.
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, sys.stdout.fileno())
        return 0
    return code


def entrypoint() -> None:
    """Console script entrypoint."""
    raise SystemExit(main())
