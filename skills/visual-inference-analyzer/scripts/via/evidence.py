"""Evidence engine and confidence limits for the v3 report.

Levels: L1 measurement, L2 mathematical meaning, L3 perceptual inference, L4 probable
diagnosis, L5 recommendation. Every L2-L5 entry carries the ids of the L1 entries it rests on.
Reliability is rule based (input quality and comparability), never a calibrated probability.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
from typing import Any

SCHEMA_VERSION = "3.1"

# key: (unit/scale, method, meaning used for L2 or None, category)
_REGISTRY: dict[str, tuple[str, str, str | None, str]] = {
    "spatial.sparse_cells_pct": ("% of cells", "share of grid cells in the lowest detail tiers", "Share of the frame with little local detail.", "detail"),
    "spatial.detail_gini": ("0-1", "Gini coefficient of detail trackers per cell", "0 = detail evenly spread; near 1 = concentrated in few cells.", "detail"),
    "spatial.center_periphery_ratio": ("ratio", "mean central detail density / mean peripheral density", "Above 1 = more detail in the centre.", "detail"),
    "spatial.interest_points": ("count", "Harris corners after non-maximum suppression", "Number of distinct corner-like structures; not a quality score.", "detail"),
    "photometric.entropy_bits": ("bits, 0-8", "Shannon entropy of the 256-bin luma histogram", "Spread of tones; says nothing about where they are.", "tone"),
    "photometric.effective_contrast_p95_p05": ("0-1", "luma percentile 95 minus percentile 5", "Tonal range ignoring the darkest and brightest 5% of pixels.", "tone"),
    "photometric.effective_contrast_p99_p01": ("0-1", "luma percentile 99 minus percentile 1", "Tonal range ignoring 1% at each end.", "tone"),
    "photometric.crushed_blacks_pct": ("% of pixels", "pixels at or below the black clipping limit", "Pixels with almost no shadow detail.", "tone"),
    "photometric.blown_highlights_pct": ("% of pixels", "pixels at or above the white clipping limit", "Pixels with almost no highlight detail.", "tone"),
    "photometric.normalized_warmth_index": ("(R-B)/mean luma", "mean red minus mean blue, divided by mean luma", "Positive = warmer average; mixes object colour with light colour.", "color"),
    "photometric.mean_saturation": ("0-1", "mean of (max-min)/max per pixel, near-black pixels count as 0", "Average colourfulness of pixels.", "color"),
    "sharpness.oversharpening_score_0_100": ("0-100", "edge overshoot, clipping and high-frequency ratios", "Heuristic halo risk; hard-edged art styles raise it.", "sharpness"),
    "sharpness.blur_score": ("0-100", "edge transition width, local sharpness and HF ratio", "Heuristic softness; 15-22 is inconclusive.", "sharpness"),
    "sharpness.edge_transition_width_px": ("analysis px", "median width of strong-edge transitions", "Wider transitions mean softer edges.", "sharpness"),
    "sharpness.estimated_noise_sigma": ("0-1 luma", "Immerkaer 3x3 high-pass kernel, median absolute response, strong edges excluded", "Estimated grain standard deviation.", "noise"),
    "capture.one_color_pct": ("%", "pixels within a few levels of the most frequent color", "A loading screen, menu or flat wall.", "preconditions"),
    "local_noise.noisy_tiles_pct": ("%", "32 px tiles whose variation sits almost only at pixel scale", "Grain in part of the frame, which the frame-wide median misses.", "noise"),
    "local_noise.lone_bright_px_per_mp": ("per megapixel", "pixels brighter than all 8 neighbours by over 0.20", "Candidate fireflies; stars, snow and glints count too.", "noise"),
    "color.unique_colors_count": ("count", "distinct RGB triples", "Depends on resolution and compression.", "color"),
    "color.banding_score": ("0-1", "stair-step transitions inside smooth gradients", "Possible quantization steps; compression can cause them.", "banding"),
    "color.banding_staircase_pct": ("%", "share of the frame inside a repeating staircase of even steps", "A gradient that ran out of tonal levels.", "banding"),
    "color.banding_staircase_step": ("8-bit levels", "typical step of that staircase", None, "banding"),
    "color.banding_region_pct": ("%", "share of analyzed pixels in stair-step runs", None, "banding"),
    "color.stray_area_pct": ("%", "saturated pixels over 50 degrees of hue away from every color family", "Small spots of a foreign color; an effect, an item or a lamp counts too.", "color"),
    "roi.detail_density_ratio": ("ratio", "tracker density inside ROI / outside", "Above 1 = more detail inside the region.", "detail"),
    "fidelity.psnr_db": ("dB", "10*log10(255^2 / MSE) over RGB", "Pixel error on a log scale; not perceived quality.", "fidelity"),
    "fidelity.mae_0_255": ("0-255", "mean absolute RGB difference", "Average size of the pixel change.", "fidelity"),
    "fidelity.ssim_lite": ("-1 to 1", "Gaussian-window (sigma 1.5) SSIM on luma", "Structural similarity; 1 = identical.", "fidelity"),
    "fidelity.fine_structure_ratio": ("B/A", "median over 32 px tiles of (fine / medium variation) in B over the same in A", "Fine detail with brightness and contrast cancelled out: near 1 = kept, below 0.90 = softer.", "fidelity"),
    "fidelity.detail_contrast_ratio": ("B/A", "median over 32 px tiles of medium-scale variation, B over A", "Texture contrast: shadow, exposure and haze lower it without removing detail.", "fidelity"),
    "fidelity.tiles_lost_pct": ("%", "textured tiles that kept under 80% of their fine detail", "Where detail went away locally.", "fidelity"),
    "fidelity.tiles_gained_pct": ("%", "textured tiles above 125% of their fine detail", "Noise, sharpening or detail; cannot tell which.", "fidelity"),
    "fidelity.tiles_softened_pct": ("%", "textured tiles that lost half their texture while brightness stayed", "Strong blur or lost texture, for example depth of field.", "fidelity"),
    "fidelity.tiles_faded_out_pct": ("%", "textured tiles of A too faint in B to judge", "Too dark, hazy or blurred to read the fine detail there.", "fidelity"),
    "fidelity.detail_direction": ("less, more, mixed, none, unknown", "rules over the figures above", "The answer to whether fine detail changed.", "fidelity"),
    "edge.edge_density_pct": ("%", "thin edge pixels / usable pixels", "How much of the frame is edges; texture, noise and text count.", "detail"),
    "edge.edge_width_px_median": ("px", "half-peak gradient width across edges (heuristic)", "Higher = softer edges at this analysis resolution.", "sharpness"),
    "edge.axis_aligned_pct": ("%", "edge pixels within 11.25 deg of horizontal or vertical", "High in UI and architecture.", "detail"),
    "edge.retained_pct": ("%", "reference edges with a candidate edge within 1 px", "Share of A's edges still present in B.", "fidelity"),
    "edge.added_pct": ("%", "candidate edges with no reference edge within 1 px", "Share of B's edges that are new; noise and halos add edges.", "fidelity"),
    "frequency.high_share_pct": ("%", "share of luma variance at 0.25 cycles/px or finer (Hann FFT)", "Fine variation: detail, noise, aliasing or compression.", "detail"),
    "frequency.rolloff_95_cpp": ("cycles/px", "radius holding 95% of the spectral energy", "Lower = energy concentrated in coarse structure.", "sharpness"),
    "frequency.spectral_slope": ("slope", "log-log fit of radial mean power", "Steeper (more negative) = less fine detail relative to coarse.", "detail"),
    "frequency.high_power_ratio": ("B/A", "high-band power of candidate / reference", "Below 1 = B has less fine variation; not a quality score.", "detail"),
    "tone.contrast_p95_p05": ("0-1", "P95 - P05 of encoded luma", "Global tonal spread; a narrow one can be intended.", "tone"),
    "tone.local_contrast_median": ("0-1", "median luma standard deviation of 16 px tiles", "Contrast inside small areas, apart from the global spread.", "tone"),
    "tone.flat_tiles_pct": ("%", "16 px tiles with luma deviation below 0.02", None, "tone"),
    "tone.shadow_pct": ("%", "luma below 0.25", None, "tone"),
    "tone.highlight_pct": ("%", "luma above 0.75", None, "tone"),
    "tone.median_delta": ("0-1", "candidate median luma minus reference", "Positive: B is encoded brighter.", "tone"),
    "tone.local_contrast_delta": ("0-1", "candidate minus reference local contrast", None, "tone"),
    "tone.histogram_distance": ("0-1", "Hellinger distance of luma histograms", "0 = same tonal distribution.", "tone"),
    "vignette.corner_to_center_ratio": ("ratio", "median luma of four corners / median luma of the centre", "Below 1 = corners darker than the centre; the content or a vignette can do it.", "tone"),
    "vignette.ratio_delta": ("ratio", "candidate minus reference corner-to-centre ratio", "Negative: corners got darker relative to the centre.", "tone"),
    "vignette.border_change_pct": ("%", "median brightness change of the four corners, candidate over reference", "With a steady centre: a vignette or exposure that moved between the captures.", "tone"),
    "look.key": ("0-1", "median encoded luma on a 512 px canvas", "How bright the picture is overall.", "tone"),
    "look.black_floor": ("0-1", "5th percentile of encoded luma", "How dark the darkest areas get.", "tone"),
    "look.light_range_stops": ("log2 ratio", "P90 - P10 of smoothed log2 pixel luminance", "Distance between bright and dark areas, small objects ignored.", "tone"),
    "look.warmth_b": ("CIE b*", "mean Lab b*", "Positive = yellower on average, objects included.", "color"),
    "look.tone_split_b": ("CIE b*", "b* of the brightest third minus the darkest third", "Positive = bright areas warmer than dark ones.", "color"),
    "look.chroma_mean": ("CIE C*", "mean Lab chroma", None, "color"),
    "look.accent_pct": ("% of pixels", "bright spots a stop or more above their surroundings", "Highlights on material, lamps, foam or snow.", "tone"),
    "look.warm_pool_pct": ("% of pixels", "bright areas with smoothed b* above 18", "Possible fire or lamps; warm objects count too.", "color"),
    "look.plain_tiles_pct": ("%", "16 px tiles with deviation below 6% of their mean", "Areas with little variation, on purpose or not.", "tone"),
    "look.contrast_fine": ("ratio", "RMS of the 0.7-1.5 px band / mean luma", None, "detail"),
    "look.contrast_medium": ("ratio", "RMS of the 2.5-6 px band / mean luma", None, "tone"),
    "look.contrast_broad": ("ratio", "RMS of the 12-24 px band / mean luma", None, "tone"),
    "look.mass_dark_pct": ("%", "encoded luma below 0.2", None, "tone"),
    "look.mass_light_pct": ("%", "encoded luma at or above 0.55", None, "tone"),
    "look.focus_x_pct": ("% of width", "peak of smoothed Lab contrast", "Place of strongest contrast, not the character.", "tone"),
    "look.focus_y_pct": ("% of height", "peak of smoothed Lab contrast", None, "tone"),
    "look.rival_count": ("count", "other peaks at 80% or more of the strongest", "Spots with similar contrast.", "tone"),
    "look_change.change_e76": ("CIE76", "mean color difference of the same pixels", "Size of the change from A to B.", "tone"),
    "look_change.grade_share_pct": ("% of the change", "one rising curve per channel plus one saturation, scored on blocks it was not fitted on", "Part a color grade reproduces in this scene.", "tone"),
    "look_change.grade_saturation": ("x", "saturation fitted together with the curves; 1 when it does not clear enough error", "Above 1 = more colorful than A.", "color"),
    "look_change.light_share_pct": ("% of the change", "smooth brightness ratio read off B", "Ceiling for what light placed by area could reproduce.", "tone"),
    "look_change.remaining_share_pct": ("% of the change", "error left after both layers", "Material, fine shadow, reflection, motion and compression together.", "tone"),
    "look_change.shadows_lightness": ("L*", "candidate minus reference on A's darkest third", None, "tone"),
    "look_change.highlights_lightness": ("L*", "candidate minus reference on A's brightest third", None, "tone"),
    "look_change.shadows_blue_yellow": ("CIE b*", "candidate minus reference on A's darkest third", "Positive = warmer.", "color"),
    "look_change.highlights_blue_yellow": ("CIE b*", "candidate minus reference on A's brightest third", "Positive = warmer.", "color"),
    "look_change.contrast_medium_ratio": ("B/A", "medium-band contrast of B over A", "Above 1 = more variation inside surfaces.", "tone"),
    "integrity.resampled": ("boolean", "periodic interpolation trace or repeated pixels on both axes", "True = probably resampled at least once; false does not rule out 2x or earlier resizes.", "preconditions"),
    "integrity.levels_used_pct": ("%", "share of the available levels used between the darkest and brightest values", "Low = posterized, quantized or flat art.", "preconditions"),
    "integrity.hard_step_pct": ("%", "slanted strong edges that jump in one pixel", "High = no anti-aliasing: aliasing, pixel art or text.", "detail"),
    "integrity.overlay_count": ("count", "text-like bright marks near the border", "Candidates for HUD or captions; not read, not excluded.", "preconditions"),
    "structure.noise_median": ("0-1 luma", "median of the per-tile Immerkaer estimate", "Fine texture raises it too.", "noise"),
    "structure.noise_p90": ("0-1 luma", "90th percentile of the per-tile estimate", None, "noise"),
    "structure.complexity_mean": ("0-1", "mean gradient-magnitude entropy of 32 px tiles", "Variety of local structure, not quality.", "detail"),
    "structure.isolated_pct": ("% of edge pixels", "short edges with no dense neighbourhood", "Often grain or sparks.", "detail"),
    "structure.texture_pct": ("% of edge pixels", "short edges packed together", None, "detail"),
    "structure.gap_count": ("count", "contour ends 2-7 px apart pointing at each other", "Can be real breaks in the content.", "detail"),
    "chroma.saturation_mean": ("0-1", "mean HSV saturation", None, "color"),
    "chroma.dominant_hue": ("category", "most frequent of 12 hue ranges among saturated pixels", None, "color"),
    "chroma.chroma_mean": ("CIE C*", "mean Lab chroma", None, "color"),
    "chroma.palette_distance_e76": ("CIE76", "nearest-color distance between the two palettes", "Larger = more different sets of colors.", "color"),
    "chroma.saturation_delta": ("0-1", "candidate minus reference mean saturation", None, "color"),
    "chroma.delta_e76_mean": ("CIE76", "mean per-pixel Lab distance of an aligned pair", "Average color change of the same pixels.", "color"),
    "ssim.luma_mean": ("-1..1", "mean windowed luminance SSIM of the aligned pair", "1 = same structure; small local changes barely move it.", "fidelity"),
    "ssim.luma_p05": ("-1..1", "5th percentile of the SSIM map", "The most changed windows.", "fidelity"),
    "registration.scale": ("x", "similarity registration", "Content size in B relative to A.", "metadata"),
    "registration.rotation_deg": ("deg", "similarity registration, clockwise on screen", "Rotation of B relative to A.", "metadata"),
    "registration.applied": ("bool", "similarity registration", "True = B was resampled before comparison, which lowers fine detail.", "metadata"),
    "registration.ncc": ("-1 to 1", "correlation of local contrast after alignment", "Match quality; not a probability.", "metadata"),
}

_REGISTRY.update({
    f"look_change.zone_{row}_{col}": ("log2 ratio", "smoothed luminance of B over A in this ninth of the frame", None, "tone")
    for row in ("top", "middle", "bottom") for col in ("left", "centre", "right")
})

_REGION_METRICS = {
    "area_pct": ("%", "tone"), "luma_mean": ("0-1", "tone"), "contrast_p95_p05": ("0-1", "tone"),
    "saturation_mean": ("0-1", "color"), "detail_gradient_mean": ("luma/px", "detail"),
    "surround.luma_delta": ("0-1", "tone"), "surround.color_delta_e76": ("CIE76", "color"),
    "weak_boundary_pct": ("%", "tone"), "change_vs_ref.mae_0_255": ("0-255", "fidelity"),
}

_CATEGORY_BY_SECTION = {
    "spatial": "detail", "photometric": "tone", "sharpness": "sharpness", "color": "color",
    "roi": "detail", "fidelity": "fidelity", "hdr": "hdr", "neutral_sample": "color",
    "camera_exif": "metadata", "tone": "tone", "chroma": "color", "ssim": "fidelity", "vignette": "tone", "look": "tone", "look_change": "tone", "integrity": "preconditions", "structure": "detail", "local_noise": "noise", "edge": "detail", "frequency": "detail", "registration": "metadata", "preconditions": "metadata", "geometry": "metadata", "input": "metadata", "capture": "preconditions",
}

_SECTION_SOURCE = {
    "sharpness": "oversharpening", "photometric": "tonal_and_light", "fidelity": "pixel_diff_vs_ref",
    "roi": "roi", "color": "color", "hdr": "hdr", "neutral_sample": "neutral_sample",
    "camera_exif": "camera_exif", "edge": "edges", "integrity": "integrity", "structure": "structure", "local_noise": "local_noise", "capture": "capture",
    "frequency": "frequency", "registration": "registration", "tone": "tone", "chroma": "chroma", "ssim": "ssim", "vignette": "vignette", "look": "look", "look_change": "look_change",
}

_ARTIFACTS = {
    "spatial": ("heatmap", "keypoints"), "photometric": ("clipping", "luminance", "light_flow", "binary_entropy"),
    "sharpness": ("sharpness", "zoom_check"), "roi": ("roi",), "fidelity": ("diff", "before_after"),
    "edge": ("edges", "edge_diff"),
    "frequency": ("spectrum", "radial_spectrum", "frequency_grid"), "registration": ("registration",),
    "tone": ("tone_histogram", "local_contrast"), "chroma": ("palette", "hue", "saturation", "color_diff"),
    "ssim": ("ssim_map",), "look": ("value_study",), "look_change": ("look_layers",),
    "structure": ("noise_map", "complexity_map", "edge_types"),
}

# Ids the diagnostics use to mean "this whole analyzer".
_COMPOSITES = {
    "spatial.grid_and_harris", "photometric.histogram_and_color", "sharpness.directional_and_noise",
    "color.unique_palette_banding", "hdr.verified_eotf", "fidelity.pixel_diff_and_ssim",
}


def reliability_for(category: str, quality: dict[str, Any], comparability: dict[str, Any] | None) -> dict[str, Any]:
    """Return {level: normal|reduced|insufficient, reasons} for one metric category."""
    level, reasons = 0, []

    def cap(new: int, reason: str) -> None:
        nonlocal level
        level = max(level, new)
        reasons.append(reason)

    compressed = quality.get("lossy_compression") or quality.get("suspected_prior_compression")
    if category in ("sharpness", "noise", "detail", "banding", "color", "fidelity") and compressed:
        cap(1, "compression_may_alter_this_metric")
    if category in ("sharpness", "noise", "detail") and quality.get("low_high_frequency_content"):
        cap(1, "little_high_frequency_content")
    if category in ("sharpness", "noise") and quality.get("downsampled_for_analysis"):
        cap(1, "downsampled_for_analysis")
    if category in ("sharpness", "noise", "detail") and quality.get("small_image"):
        cap(2, "image_too_small_for_micro_detail")
    if category == "fidelity" and comparability is not None and not comparability.get("per_pixel_metrics_reliable"):
        cap(2, f"pair_{comparability.get('verdict')}")
    return {"level": ("normal", "reduced", "insufficient")[level], "reasons": reasons}


def _lookup(metrics: dict[str, Any], section: str, key: str) -> tuple[bool, Any]:
    objective = metrics.get("diagnostics", {}).get("objective_measurements", {})
    sources = [objective.get(section), metrics.get(_SECTION_SOURCE.get(section, ""))]
    if section == "spatial":
        sources.append(metrics)
    for source in sources:
        if isinstance(source, dict) and key in source:
            return True, source[key]
    return False, None


def _measured_region(metrics: dict[str, Any]) -> str:
    """Which part of the file a whole-image figure describes."""
    parts = []
    crop = metrics.get("applied_crop_pct")
    if crop:
        parts.append("cropped, % removed from " + ", ".join(f"{side} {value:g}" for side, value in crop.items() if value))
    if metrics.get("auto_trimmed_bars_px"):
        parts.append("black bars trimmed")
    if metrics.get("exclude_rects_pct"):
        parts.append(f"minus excluded % {metrics['exclude_rects_pct']}")
    return "; ".join(["frame", *parts]) if parts else "full frame"


def _measurement(
    image_id: str, evidence_id: str, value: Any, metrics: dict[str, Any], quality: dict[str, Any]
) -> dict[str, Any]:
    section, key = evidence_id.split(".", 1)
    unit, method, _, category = _REGISTRY.get(
        evidence_id, ("see method", f"{section} analyzer (references/metrics.md)", None, _CATEGORY_BY_SECTION.get(section, "other"))
    )
    comparability = (metrics.get("pixel_diff_vs_ref") or metrics.get("edges") or {}).get("comparability")
    reliability = reliability_for(category, quality, comparability)
    if value is None:
        reliability = {"level": "insufficient", "reasons": reliability["reasons"] + ["not_measurable"]}
    if section == "roi":
        region = f"box % {(metrics.get('roi') or {}).get('box_pct')}"
    else:
        region = _measured_region(metrics)
    params = {"analysis_resolution": metrics.get("analysis_resolution")}
    if section == "spatial":
        params["grid"] = metrics.get("grid")
    artifacts = metrics.get("artifacts", {})
    return {
        "id": f"{image_id}:{evidence_id}",
        "level": "L1",
        "name": key,
        "value": value,
        "unit": unit,
        "method": method,
        "region": region,
        "parameters": params,
        "input": image_id,
        "reliability": reliability,
        "limitations": quality.get("limitations", []) if reliability["reasons"] else [],
        "artifact": next((artifacts[n] for n in _ARTIFACTS.get(section, ()) if n in artifacts), None),
    }


_TIME_ONLY_KEYS = ("time_source", "log_span_s", "slowest_frame_at_s")


def add_fps_evidence(
    report: dict[str, Any], measured: dict[str, dict[str, Any]], limitations: list[str], payload: dict[str, Any],
    sources: dict[str, dict[str, Any]] | None,
) -> None:
    """Measurements and diagnoses of a frametime log, for the image report and for the media report."""
    fps = payload.get("fps")
    if not fps:
        return
    if (sources or {}).get("fps"):
        report["input"].append({"id": "fps", "kind": "frametime_log", **sources["fps"]})
    for kind, path in (fps.get("artifacts") or {}).items():
        report["artifacts"].append({"input": "fps", "kind": kind, "path": path})
    fps_diag = payload.get("fps_diagnostics") or {}
    window = None
    if fps.get("log_span_s") is not None:
        window = {"clock": "log", "start_s": 0.0, "end_s": fps["log_span_s"]}
    for key, value in fps.items():
        if key in _TIME_ONLY_KEYS or not (isinstance(value, (int, float, str)) or value is None):
            continue
        entry = {
            "id": f"fps:{key}", "level": "L1", "name": key, "value": value,
            "unit": "ms" if key.endswith("_ms") else "fps" if "fps" in key else "see method",
            "method": "frametime CSV statistics (references/metrics.md)", "region": "capture log",
            "parameters": {}, "input": "fps",
            "reliability": {"level": "insufficient" if value is None else "normal", "reasons": []},
            "limitations": fps.get("warnings", []), "artifact": None,
        }
        if window and key != "status":
            entry["time"] = dict(window)
            if key == "stutter_count":
                entry["time"]["at_s"] = [event["at_s"] for event in fps.get("stutter_events", [])]
                if value and value > len(entry["time"]["at_s"]):
                    entry["time"]["only_the_slowest_listed"] = True
            elif key == "max_frametime_ms":
                entry["time"]["at_s"] = [fps["slowest_frame_at_s"]]
        measured[entry["id"]] = entry
    from via.analyzers.fps import recording_cadence  # lazy: only reports with a log load it

    cadence = recording_cadence(fps.get("warnings") or [])
    if cadence:
        measured["fps:recording_cadence"] = {
            "id": "fps:recording_cadence", "level": "L1", "name": "recording_cadence", "value": cadence,
            "unit": "category", "method": "declared source or constant cadence (references/evidence_model.md)",
            "region": "capture log", "parameters": {}, "input": "fps",
            "reliability": {"level": "normal", "reasons": []}, "limitations": [], "artifact": None,
        }
    limitations.append("A frametime log is not visual temporal evidence.")
    by_diag = {}
    for diag in fps_diag.get("probable_diagnoses", []):
        evidence = []
        for evidence_id in diag.get("supporting_evidence", []):
            full = "fps:" + evidence_id.split(".", 1)[-1]
            if full in measured:
                evidence.append(full)
            else:
                report["unresolved_evidence"].append(f"fps:{evidence_id}")
        by_diag[diag["id"]] = evidence
        report["diagnostics"].append(
            {
                "id": f"fps:{diag['id']}", "level": "L4", "severity": diag.get("severity"),
                "category": diag.get("category"), "hypothesis": diag.get("hypothesis"), "evidence": evidence,
                "alternatives": diag.get("alternative_explanations", []), "status": diag.get("epistemic_status"),
                "heuristic_score": diag.get("confidence", {}).get("score"), "applied_limits": [],
            }
        )
    for rec in fps_diag.get("correction_recommendations", []):
        report["recommendations"].append(
            {
                "diagnosis_id": f"fps:{rec['diagnosis_id']}", "level": "L5", "action": rec.get("action"),
                "verification": rec.get("verification_step"), "evidence": by_diag.get(rec["diagnosis_id"], []),
            }
        )


def build_report(
    payload: dict[str, Any], environment: dict[str, Any] | None = None,
    sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Turn the analyzer payload into the v3 evidence report. Pure function of its inputs."""
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": "",
        "summary": {},  # filled at the end: what a reader needs first
        "generator": {"version": payload.get("version"), "algorithms": {"input_quality": 1, "comparability": 1, "evidence": 1}},
        "input": [],
        "measurements": [],
        "interpretations": [],
        "inferences": [],
        "diagnostics": [],
        "recommendations": [],
        "comparisons": [],
        "limitations": [],
        "artifacts": [],
        "unresolved_evidence": [],
        "confidence": {
            "value": None,
            "type": "heuristic",
            "explanation": "Rule-based limits only. No independent human calibration set exists yet.",
        },
    }
    if environment:
        report["environment"] = environment
    limitations: list[str] = []
    measured: dict[str, dict[str, Any]] = {}

    for index, metrics in enumerate(payload.get("results", []), start=1):
        image_id = f"img{index}"
        quality = metrics.get("input_quality", {})
        report["input"].append({"id": image_id, "name": metrics.get("name"), **quality})
        limitations.extend(quality.get("limitations", []))
        diagnostics = metrics.get("diagnostics", {})

        def add(evidence_id: str, value: Any) -> str:
            full = f"{image_id}:{evidence_id}"
            if full not in measured:
                measured[full] = _measurement(image_id, evidence_id, value, metrics, quality)
            return full

        for evidence_id in _REGISTRY:
            found, value = _lookup(metrics, *evidence_id.split(".", 1))
            if found:
                add(evidence_id, value)

        if metrics.get("hdr"):
            from via.analyzers.hdr import hdr_state

            add("hdr.state", hdr_state(metrics["hdr"]))
            measured[f"{image_id}:hdr.state"].update(
                unit="state", method="declared tags and decoding result (hdr analyzer)",
            )

        for region in (metrics.get("regions") or {}).get("items", []):
            slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in region["name"])
            for path, (unit, category) in _REGION_METRICS.items():
                value: Any = region
                for key in path.split("."):
                    value = value.get(key) if isinstance(value, dict) else None
                if value is None:
                    continue
                full = f"{image_id}:region.{slug}.{path}"
                measured[full] = _measurement(image_id, f"region.{slug}.{path}", value, metrics, quality)
                measured[full].update(
                    unit=unit, region=f"annotation '{region['name']}'",
                    method="pixels of a user-supplied region (references/frequency_registration_regions.md)",
                    reliability=reliability_for(category, quality, (metrics.get("regions") or {}).get("comparability")),
                    artifact=(metrics.get("artifacts") or {}).get("regions"),
                )

        def resolve(ids: list[str]) -> list[str]:
            out: list[str] = []
            for evidence_id in ids:
                section, _, key = evidence_id.partition(".")
                if evidence_id in _COMPOSITES or section == "roi" and key in ("auto", "manual", "thirds"):
                    out.extend(i for i in measured if i.startswith(f"{image_id}:{section}."))
                    continue
                found, value = _lookup(metrics, section, key)
                if found:
                    out.append(add(evidence_id, value))
                else:
                    report["unresolved_evidence"].append(f"{image_id}:{evidence_id}")
            return out

        for inference in diagnostics.get("perceptual_inferences", []):
            report["inferences"].append(
                {
                    "id": f"{image_id}:{inference['id']}", "level": "L3", "statement": inference["statement"],
                    "evidence": resolve(inference.get("confidence", {}).get("evidence", [])),
                    "status": inference.get("epistemic_status"),
                    "heuristic_score": inference.get("confidence", {}).get("score"),
                }
            )
        size = quality.get("analysis_resolution") or [0, 0]
        too_small = 0 < min(size) < 32
        by_diag: dict[str, list[str]] = {}
        for diag in diagnostics.get("probable_diagnoses", []):
            evidence = resolve(diag.get("supporting_evidence", []))
            by_diag[diag["id"]] = evidence
            report["diagnostics"].append(
                {
                    "id": f"{image_id}:{diag['id']}", "level": "L4", "severity": diag.get("severity"),
                    "category": diag.get("category"), "hypothesis": diag.get("hypothesis"),
                    "evidence": evidence, "alternatives": diag.get("alternative_explanations", []),
                    "status": "insufficient_data" if too_small else diag.get("epistemic_status"),
                    "heuristic_score": diag.get("confidence", {}).get("score"),
                    "applied_limits": [c["reason"] for c in diag.get("confidence", {}).get("applied_caps", [])],
                }
            )
        for rec in diagnostics.get("correction_recommendations", []):
            report["recommendations"].append(
                {
                    "diagnosis_id": f"{image_id}:{rec['diagnosis_id']}", "level": "L5", "action": rec.get("action"),
                    "verification": rec.get("verification_step"), "evidence": by_diag.get(rec["diagnosis_id"], []),
                }
            )
        limitations.extend(diagnostics.get("confidence", {}).get("limitations", []))
        diff = metrics.get("pixel_diff_vs_ref")
        if diff and diff.get("comparability"):
            report["comparisons"].append(
                {
                    "reference": "img1", "candidate": image_id, "comparability": diff["comparability"],
                    "most_different_regions": diff.get("region_differences", [])[:3],
                    **({"same_camera_declared": True} if payload.get("same_camera") else {}),
                }
            )
        if metrics.get("scene"):
            report["input"][-1]["declared_scene"] = metrics["scene"]
        if metrics.get("goals"):
            report.setdefault("goals", []).append({"input": image_id, **metrics["goals"]})
        for kind, path in (metrics.get("artifacts") or {}).items():
            report["artifacts"].append({"input": image_id, "kind": kind, "path": path})

    add_fps_evidence(report, measured, limitations, payload, sources)
    for key in ("radiograph", "multiscene", "gpu_passes"):
        if key in payload:
            report[key] = payload[key]

    report["measurements"] = list(measured.values())
    for entry in report["measurements"]:
        evidence_id = entry["id"].split(":", 1)[1]
        meaning = _REGISTRY.get(evidence_id, (None, None, None, None))[2]
        if meaning and entry["reliability"]["level"] != "insufficient":
            report["interpretations"].append(
                {"id": f"L2-{entry['id']}", "level": "L2", "statement": meaning, "evidence": [entry["id"]]}
            )
    report["limitations"] = list(dict.fromkeys(limitations))
    sizes = [min(i.get("analysis_resolution") or [0, 0]) for i in report["input"] if i["id"].startswith("img")]
    enough = bool(report["measurements"]) and not (sizes and max(sizes) < 32)
    report["data_status"] = "ok" if enough else "insufficient_data"
    seed = json.dumps(
        [
            payload.get("version"), payload.get("style"), payload.get("analyzers"), payload.get("analysis_resolution"),
            [(i.get("sha256"), i.get("analysis_resolution")) for i in report["input"]],
            [(m["id"], m["value"]) for m in report["measurements"]],
        ],
        sort_keys=True, default=str,
    )
    report["analysis_id"] = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    report["summary"] = _top_summary(report)
    return report


def _top_summary(report: dict[str, Any]) -> dict[str, Any]:
    short = summarize(report)
    levels = [m["reliability"]["level"] for m in report["measurements"]]
    return {
        "data_status": short["data_status"],
        "measurements_by_reliability": {level: levels.count(level) for level in ("normal", "reduced", "insufficient")},
        "input_flags": {i["id"]: i["flags"] for i in short["inputs"]},
        "comparability": {c["candidate"]: c["verdict"] for c in short["comparisons"]},
        "diagnostics": [f"{d['id']} ({d['severity']})" for d in short["diagnostics"]],
        "key_measurements": short["key_measurements"],
    }


KEY_MEASUREMENTS = (
    "photometric.crushed_blacks_pct", "photometric.blown_highlights_pct", "photometric.effective_contrast_p99_p01",
    "photometric.mean_saturation", "photometric.normalized_warmth_index", "photometric.entropy_bits",
    "sharpness.blur_score", "color.banding_region_pct",
    # video, audio and frame logs
    "duration_s", "average_fps", "frame_count", "duplicates.count", "duplicates.unique_content_fps", "cuts.count",
    "instability.max_outlier_pct", "flashes.max_general_flashes_in_1s", "events.offset_ms", "events.drift_ms_per_min",
    "loudness.integrated_lkfs", "clipping.runs", "silence.total_s", "levels.ch1.peak_dbfs", "spectrum.highest_content_hz",
    "sample_count", "avg_fps", "fps_1_pct_low", "stutter_count", "uneven_pacing_pct", "frame_delta_p95_ms",
)
# A video report has one input, "video"; its measurements are filed by the part of the file they come from.
_VIDEO_PARTS = ("video", "media", "seq", "av", "hdr", "scan")


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Small view for agents: verdicts and diagnoses without the measurement list."""
    return {
        "schema_version": report["schema_version"],
        "analysis_id": report["analysis_id"],
        "data_status": report["data_status"],
        **({"coverage": report["coverage"]} if report.get("coverage") else {}),
        "inputs": [
            {
                "id": i["id"], "name": i.get("name"),
                "flags": [k for k in ("lossy_compression", "suspected_prior_compression", "low_high_frequency_content", "almost_black", "small_image", "downsampled_for_analysis") if i.get(k)],
            }
            for i in report["input"]
        ],
        "comparisons": [
            {"candidate": c["candidate"], "verdict": c["comparability"]["verdict"], "reasons": c["comparability"]["reasons"]}
            for c in report["comparisons"]
        ],
        "diagnostics": [
            {k: d[k] for k in ("id", "severity", "status", "heuristic_score", "hypothesis")} for d in report["diagnostics"]
        ],
        "key_measurements": {
            i["id"]: {
                m["name"]: m["value"] for m in report["measurements"]
                if (m["input"] in _VIDEO_PARTS if i["id"] == "video" else m["input"] == i["id"])
                and m["id"].split(":", 1)[1] in KEY_MEASUREMENTS
            }
            for i in report["input"]
        },
        "measurement_count": len(report["measurements"]),
    }


def query(report: dict[str, Any], patterns: list[str]) -> list[dict[str, Any]]:
    """Measurements whose id matches any glob; a pattern without 'imgN:' matches every image."""
    wanted = [p if ":" in p else f"*:{p}" for p in patterns]
    return [m for m in report["measurements"] if any(fnmatch.fnmatchcase(m["id"], p) for p in wanted)]
