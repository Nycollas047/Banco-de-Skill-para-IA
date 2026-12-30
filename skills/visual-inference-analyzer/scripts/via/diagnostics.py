"""5-layer structured diagnostics, style-aware triage, and hard-capped confidence engine."""

from __future__ import annotations

from typing import Any

from via.input_quality import _SMALL_SIDE

SUPPORTED_STYLES = (
    "auto",
    "photorealistic",
    "painterly",
    "cel_npr",
    "pixel_art",
    "low_poly",
    "photo",
    "ui",
)

# Styles where drawn outlines, pixel grids, or painterly strokes regularly mimic edge overshoot
# and must ALWAYS require native 3x zoom confirmation before attributing to oversharpening.
ZOOM_REQUIRED_HALO_STYLES = frozenset({"pixel_art", "cel_npr", "painterly"})

# Share of the overshoot on two-tone areas from which a single frame only asks for a zoom check.
# Text art measured 41-100, game frames 0-17 (sharpened or not); thin bare branches also pass it.
HALO_TWO_TONE_PCT = 30.0

EPISTEMIC_LABELS: dict[str, dict[str, str]] = {
    "measured": {"pt": "medido", "en": "measured"},
    "probable": {"pt": "provável", "en": "probable"},
    "unmeasurable": {"pt": "não deu para medir", "en": "unmeasurable"},
}


def _epistemic_fields(status: str, lang: str = "pt") -> dict[str, str]:
    key = status if status in EPISTEMIC_LABELS else "probable"
    loc = "en" if lang == "en" else "pt"
    return {
        "epistemic_status": key,
        "epistemic_label": EPISTEMIC_LABELS[key][loc],
    }


def _format_shutter_speed(exposure_time_s: float) -> str:
    if exposure_time_s >= 1.0:
        return f"{exposure_time_s:.2f}s"
    inv = round(1.0 / max(exposure_time_s, 1e-6))
    return f"1/{inv}s ({exposure_time_s:.4f}s)"


def _score_to_level(score: float) -> str:
    if score >= 0.75:
        return "High"
    if score >= 0.40:
        return "Medium"
    return "Low"


def _apply_cap(
    score: float,
    cap_value: float,
    reason: str,
    caps_applied: list[dict[str, Any]],
) -> float:
    caps_applied.append({"cap": round(cap_value, 2), "reason": reason})
    return min(score, cap_value)


def _make_confidence(
    base_score: float,
    evidence: list[str],
    limitations: list[str],
    caps: list[tuple[float, str]],
) -> dict[str, Any]:
    # High (>=0.75) requires >= 2 corroborating orthogonal cues AND no active hard cap
    score = base_score
    if len(evidence) < 2 and score >= 0.75:
        score = 0.68
    applied: list[dict[str, Any]] = []
    for cap_val, reason in caps:
        score = _apply_cap(score, cap_val, reason, applied)
    score = round(max(0.0, min(1.0, score)), 2)
    return {
        "level": _score_to_level(score),
        "score": score,
        "evidence": evidence,
        "limitations": limitations,
        "applied_caps": applied,
    }


def build_diagnostics(
    metrics: dict[str, Any],
    *,
    style: str = "auto",
    mode: str = "single",
    lang: str = "pt",
) -> dict[str, Any]:
    """Generate the 5-layer structured diagnostic report and rule-based confidence summary."""
    nr = metrics["native_resolution"]
    vp = metrics.get("effective_viewport", nr)
    ar = metrics["analysis_resolution"]

    vp_w, vp_h = int(vp["width"]), int(vp["height"])
    an_w, an_h = int(ar["width"]), int(ar["height"])
    downsampled = (an_w < vp_w) or (an_h < vp_h)
    lossy_input = bool(metrics.get("lossy_input", metrics.get("lossy_jpeg_input", False)))
    tiny_image = min(an_w, an_h) < 128

    tonal = metrics.get("tonal_and_light")
    sharp = metrics.get("oversharpening")
    roi = metrics.get("roi")
    diff = metrics.get("pixel_diff_vs_ref")
    color = metrics.get("color")
    hdr = metrics.get("hdr")
    neutral_sample = metrics.get("neutral_sample")
    camera_exif = metrics.get("camera_exif") if isinstance(metrics.get("camera_exif"), dict) else None
    has_spatial = "weighted_detail_macro_pct" in metrics

    few_edges = bool(
        sharp is not None
        and sharp.get("strong_edge_count", 0) < 50
        and not sharp.get("blur_detected", False)
    )
    geometric_mismatch_invalid = bool(
        diff is not None and diff.get("geometric_mismatch") and not diff.get("pixel_diff_valid", True)
    )

    # EXIF context flags for photo / camera-captured imagery
    exif_iso: int | None = camera_exif.get("iso") if camera_exif else None
    exif_exposure_s: float | None = camera_exif.get("exposure_time_s") if camera_exif else None
    exif_f_number: float | None = camera_exif.get("f_number") if camera_exif else None
    exif_focal_mm: float | None = camera_exif.get("focal_length_mm") if camera_exif else None
    exif_model: str | None = camera_exif.get("camera_model") if camera_exif else None
    exif_high_iso = bool(exif_iso is not None and exif_iso >= 1600)
    handheld_shutter_limit = 1.0 / max(float(exif_focal_mm or 30.0), 30.0)
    exif_slow_shutter = bool(
        exif_exposure_s is not None and exif_exposure_s >= max(0.033, handheld_shutter_limit)
    )
    has_photo_context = bool(style == "photo" or camera_exif is not None)

    # ------------------------------------------------------------------
    # Layer 1: Objective Measurements (raw numbers, units, scale, preconditions only)
    # ------------------------------------------------------------------
    objective_measurements: dict[str, Any] = {
        "preconditions": {
            "format": metrics.get("format"),
            "color_mode": metrics.get("color_mode"),
            "lossy_input": lossy_input,
            "has_alpha": bool(metrics.get("has_alpha", False)),
            "bit_depth_scaled": bool(metrics.get("bit_depth_scaled", False)),
            "exif_transposed": bool(metrics.get("exif_transposed", False)),
            "has_camera_exif": camera_exif is not None,
            "excluded_area_pct": float(metrics.get("excluded_area_pct", 0.0)),
            "exclude_rects_pct": metrics.get("exclude_rects_pct", []),
            "style_prior": style,
            "mode": mode,
            "temporal_frames_analyzed": 1,
            "downsampled_for_analysis": downsampled,
        },
        "geometry": {
            "native_px": [nr["width"], nr["height"]],
            "viewport_px": [vp_w, vp_h],
            "analysis_px": [an_w, an_h],
        },
    }
    if camera_exif is not None:
        objective_measurements["camera_exif"] = dict(camera_exif)
    if has_spatial:
        objective_measurements["spatial"] = {
            "scale": "analysis",
            "grid": metrics.get("grid"),
            "total_detail_trackers": metrics.get("total_detail_trackers"),
            "ultra_alto_weighted_pct": metrics["weighted_detail_macro_pct"]["Ultra / Alto"],
            "sparse_cells_pct": metrics.get("sparse_cells_pct"),
            "detail_gini": metrics.get("detail_gini"),
            "center_periphery_ratio": metrics.get("center_periphery_ratio"),
            "interest_points": metrics.get("interest_points"),
            "interest_points_per_mp": metrics.get("interest_points_per_mp"),
        }
    if tonal is not None:
        objective_measurements["photometric"] = {
            "scale": "analysis",
            "entropy_bits": tonal["entropy_bits"],
            "otsu_threshold_u8": tonal["otsu_threshold"],
            "otsu_uniform": tonal["otsu_uniform"],
            "otsu_bimodality_eta": tonal["otsu_bimodality_eta"],
            "binary_bright_pct": tonal["binary_bright_pct"],
            "effective_contrast_p95_p05": tonal["effective_contrast_p95_p05"],
            "effective_contrast_p99_p01": tonal.get("effective_contrast_p99_p01"),
            "p99_minus_p50": tonal.get("p99_minus_p50"),
            "bright_accent_pct": tonal.get("bright_accent_pct"),
            "dark_silhouette_candidate": bool(tonal.get("dark_silhouette_candidate", False)),
            "key_type": tonal["key_type"],
            "light_flow_zones_pct": tonal["light_flow_zones_pct"],
            "crushed_blacks_pct": tonal["crushed_blacks_pct"],
            "blown_highlights_pct": tonal["blown_highlights_pct"],
            "channel_highlight_clip_any_pct": tonal["channel_highlight_clip_pct"]["any"],
            "normalized_warmth_index": tonal["normalized_warmth_index"],
            "warm_cool_spread": tonal["warm_cool_spread"],
            "mean_saturation": tonal["mean_saturation"],
            "chroma_weighted_saturation": tonal["chroma_weighted_saturation"],
        }
    if sharp is not None:
        objective_measurements["sharpness"] = {
            "scale": "analysis",
            "oversharpening_score_0_100": sharp["score"],
            "hf_gradient_ratio": sharp["hf_gradient_ratio"],
            "overshoot_edge_pct": sharp["overshoot_edge_pct"],
            "edge_clip_pct": sharp["edge_clip_pct"],
            "strong_edge_count": sharp["strong_edge_count"],
            "estimated_noise_sigma": sharp["estimated_noise_sigma"],
            "noise_sigma_255": sharp.get("noise_sigma_255", sharp.get("estimated_noise_sigma_255")),
            "isotropic_noise_sigma_255": sharp.get("isotropic_noise_sigma_255"),
            "non_edge_coherence": sharp.get("non_edge_coherence"),
            "noise_level": sharp.get("noise_level"),
            "noise_detected": bool(sharp.get("noise_detected", False)),
            "edge_coherence": sharp["edge_coherence"],
            "noise_dominated": sharp["noise_dominated"],
            "blur_score": sharp.get("blur_score"),
            "blur_level": sharp.get("blur_level"),
            "blur_detected": bool(sharp.get("blur_detected", False)),
            "blur_measurable": sharp.get("blur_measurable"),
            "local_sharpness": sharp.get("local_sharpness"),
            "hf_energy_ratio": sharp.get("hf_energy_ratio"),
            "edge_transition_width_px": sharp.get("edge_transition_width_px"),
            "edge_laplacian_variance": sharp.get("edge_laplacian_variance"),
            "blur_edge_count": sharp.get("blur_edge_count"),
        }
    if roi is not None:
        d = roi["roi_vs_bg_deltas"]
        objective_measurements["roi"] = {
            "scale": "analysis",
            "mode": roi["mode"],
            "box_pct": roi["box_pct"],
            "area_pct": roi["area_pct"],
            "bg_area_pct": roi.get("bg_area_pct", round(100.0 - float(roi["area_pct"]), 2)),
            "roi_status": roi.get("roi_status", "valid"),
            "roi_vs_bg_valid": roi.get("roi_vs_bg_valid", d.get("detail_density_ratio") is not None),
            "detail_density_ratio": d.get("detail_density_ratio"),
            "suspected_hud_or_overlay_contamination": roi["suspected_hud_or_overlay_contamination"],
        }
        if roi.get("roi_inconclusive_reason"):
            objective_measurements["roi"]["roi_inconclusive_reason"] = roi["roi_inconclusive_reason"]
    if diff is not None:
        align_info = diff.get("alignment") if isinstance(diff.get("alignment"), dict) else None
        objective_measurements["fidelity"] = {
            "scale": "native" if diff.get("native_pixel_exact") else "analysis",
            "pixel_diff_valid": diff.get("pixel_diff_valid", True),
            "geometric_mismatch": diff.get("geometric_mismatch", False),
            "native_pixel_exact": diff.get("native_pixel_exact", False),
            "mae_0_255": diff.get("mae_0_255"),
            "mae_luma_0_255": diff.get("mae_luma_0_255"),
            "mae_chroma_0_255": diff.get("mae_chroma_0_255"),
            "psnr_db": diff.get("psnr_db"),
            "psnr_infinite": diff.get("psnr_infinite", False),
            "ssim_lite": diff.get("ssim_lite"),
            "changed_pixels_over_5pct": diff.get("changed_pixels_over_5pct"),
        }
        if align_info is not None:
            objective_measurements["fidelity"]["alignment"] = align_info
        if diff.get("ssim_refused_reason") is not None:
            objective_measurements["fidelity"]["ssim_refused_reason"] = diff.get("ssim_refused_reason")
    if neutral_sample is not None:
        objective_measurements["neutral_sample"] = {
            "sample_mode": neutral_sample.get("sample_mode"),
            "box_pct": neutral_sample.get("box_pct"),
            "sample_pixel_count": neutral_sample.get("sample_pixel_count"),
            "neutral_rgb_mean": neutral_sample.get("neutral_rgb_mean"),
            "neutral_warmth_index": neutral_sample.get("neutral_warmth_index"),
            "neutral_tint_gm": neutral_sample.get("neutral_tint_gm"),
            "neutral_temperature_label": neutral_sample.get("neutral_temperature_label"),
            "neutral_tint_label": neutral_sample.get("neutral_tint_label"),
            "sample_reliable": bool(neutral_sample.get("sample_reliable", False)),
            "unreliable_reasons": neutral_sample.get("unreliable_reasons", []),
        }
    if color is not None:
        objective_measurements["color"] = {
            "scale": "analysis" if downsampled else "native",
            "unique_colors_count": color.get("unique_colors_count"),
            "dominant_palette": color.get("dominant_palette", []),
            "banding_score": color.get("banding_score"),
            "banding_detected": bool(color.get("banding_detected", False)),
            "banding_region_pct": color.get("banding_region_pct"),
            "banding_staircase_pct": color.get("banding_staircase_pct"),
            "banding_staircase_step": color.get("banding_staircase_step"),
            "banding_step_edges_pct": color.get("banding_step_edges_pct"),
            "lossy_source_warning": bool(color.get("lossy_source_warning", False)),
        }
    if hdr is not None:
        objective_measurements["hdr"] = {
            "hdr_status": hdr.get("hdr_status"),
            "format": hdr.get("format"),
            "bit_depth": hdr.get("bit_depth"),
            "transfer_function": hdr.get("transfer_function"),
            "color_primaries": hdr.get("color_primaries"),
            "peak_nits": hdr.get("peak_nits"),
            "p99_nits": hdr.get("p99_nits"),
            "above_reference_white_pct": hdr.get("above_reference_white_pct"),
            "wide_gamut_outside_srgb_pct": hdr.get("wide_gamut_outside_srgb_pct"),
            "max_cll": hdr.get("max_cll"),
            "max_fall": hdr.get("max_fall"),
        }

    # ------------------------------------------------------------------
    # Layer 2: Mathematical Interpretations (domain-neutral signal statements)
    # ------------------------------------------------------------------
    math_interp: list[str] = []
    if has_spatial:
        gini = metrics.get("detail_gini", 0.0)
        sp = metrics.get("sparse_cells_pct", 0.0)
        cpr = metrics.get("center_periphery_ratio", 1.0)
        dist_desc = (
            "highly clustered spatial detail"
            if gini >= 0.45
            else "moderately varied spatial distribution"
            if gini >= 0.22
            else "spatially uniform gradient activity"
        )
        math_interp.append(
            f"Spatial tracker grid shows {dist_desc} (Gini={gini:.2f}, sparse_cells={sp:.1f}%, "
            f"center/periphery_ratio={cpr:.2f})."
        )
    if tonal is not None:
        ent = tonal["entropy_bits"]
        eta = tonal["otsu_bimodality_eta"]
        ent_desc = "wide" if ent >= 6.8 else "moderate" if ent >= 6.0 else "narrow" if ent >= 5.2 else "severely narrow"
        p99_p01 = tonal.get("effective_contrast_p99_p01")
        p99_str = f", P99-P01={p99_p01:.3f}" if p99_p01 is not None else ""
        math_interp.append(
            f"Luminance histogram exhibits {ent_desc} dispersion ({ent:.2f} bits, "
            f"P95-P05={tonal['effective_contrast_p95_p05']:.3f}{p99_str}, key={tonal['key_type']})."
        )
        if tonal.get("dark_silhouette_candidate"):
            math_interp.append(
                f"Dark-silhouette luminance profile detected: strong tail contrast "
                f"(P99-P01={tonal.get('effective_contrast_p99_p01', 0.0):.3f}, "
                f"bright_accent={tonal.get('bright_accent_pct', 0.0):.2f}%) over low-key dark mass."
            )
        if tonal["otsu_uniform"]:
            math_interp.append("Luminance variance is zero (uniform field); Otsu split is degenerate.")
        else:
            bim_desc = "strongly bimodal" if eta >= 0.65 else "moderately bimodal" if eta >= 0.40 else "multimodal/unimodal"
            math_interp.append(
                f"Global Otsu cut at {tonal['otsu_threshold']} ({tonal['binary_bright_pct']:.1f}% > t) "
                f"has bimodality ratio eta={eta:.2f} ({bim_desc})."
            )
    if sharp is not None:
        iso_sig = sharp.get("isotropic_noise_sigma_255", sharp.get("estimated_noise_sigma_255", 0.0))
        n_lvl = sharp.get("noise_level", "high" if sharp["noise_dominated"] else "none")
        if sharp["noise_dominated"]:
            math_interp.append(
                f"High-frequency signal is isotropic and noise-dominated "
                f"(Immerkaer sigma={sharp['estimated_noise_sigma']:.4f}, isotropic_sigma={iso_sig:.2f}/255, "
                f"noise_level={n_lvl}, structure-tensor coherence={sharp['edge_coherence']:.2f})."
            )
        else:
            math_interp.append(
                f"Edge structure shows directional coherence={sharp['edge_coherence']:.2f}, "
                f"noise sigma={sharp['estimated_noise_sigma']:.4f} (isotropic={iso_sig:.2f}/255, level={n_lvl}), "
                f"HF/grad={sharp['hf_gradient_ratio']:.3f}, directional overshoot={sharp['overshoot_edge_pct']:.2f}%."
            )
        if sharp.get("blur_measurable") is True:
            math_interp.append(
                f"Blur/defocus measurement: blur_score={sharp.get('blur_score', 0.0):.1f}/100 "
                f"(level={sharp.get('blur_level', 'none')}), local_sharpness={sharp.get('local_sharpness', 0.0):.3f}, "
                f"edge_width={sharp.get('edge_transition_width_px', 0.0):.2f}px, "
                f"hf_energy_ratio={sharp.get('hf_energy_ratio', 0.0):.3f}."
            )
        elif sharp.get("blur_measurable") is False:
            math_interp.append(
                "Blur/defocus could not be measured reliably (insufficient structured edges; flat/minimalist region)."
            )
    if roi is not None:
        d = roi["roi_vs_bg_deltas"]
        if roi.get("roi_status") == "inconclusive" or d.get("detail_density_ratio") is None:
            reason = roi.get("roi_inconclusive_reason", "insufficient_background_area")
            bg_pct = roi.get("bg_area_pct", round(100.0 - float(roi["area_pct"]), 2))
            math_interp.append(
                f"ROI ({roi['mode']}, {roi['area_pct']:.1f}% area, bg={bg_pct:.1f}%) comparison vs background "
                f"is inconclusive ({reason}); comparative ratios omitted."
            )
        else:
            math_interp.append(
                f"ROI ({roi['mode']}, {roi['area_pct']:.1f}% area) vs background shows "
                f"detail_ratio={d['detail_density_ratio']:.2f}x, luma_std_delta={d['luma_contrast_delta']:+.3f}, "
                f"sat_delta={d['saturation_delta']:+.3f}."
            )
    if diff is not None:
        if not diff.get("pixel_diff_valid", True):
            math_interp.append(
                "A/B pixel difference refused due to aspect-ratio mismatch exceeding 2% tolerance."
            )
        elif diff.get("psnr_infinite"):
            math_interp.append("Pixel arrays are bit-identical on the analysis canvas (MSE=0.0, PSNR=inf, SSIM=1.0).")
        else:
            align_note = ""
            align_info = diff.get("alignment") if isinstance(diff.get("alignment"), dict) else None
            if align_info and align_info.get("enabled"):
                if align_info.get("succeeded"):
                    sx, sy = align_info.get("shift_xy", [0, 0])
                    align_note = (
                        f" [auto-aligned shift=({sx},{sy})px, corr={align_info.get('correlation')}, "
                        f"overlap={align_info.get('overlap_pct')}%]"
                    )
                else:
                    align_note = (
                        f" [auto-alignment FAILED: corr={align_info.get('correlation')}, "
                        f"SSIM refused ({diff.get('ssim_refused_reason')})]"
                    )
            math_interp.append(
                f"A/B pixel delta: MAE={diff['mae_0_255']} (luma={diff['mae_luma_0_255']}, chroma={diff['mae_chroma_0_255']}), "
                f"PSNR={diff['psnr_db']} dB, SSIM-lite={diff['ssim_lite']}, changed(>5%)={diff['changed_pixels_over_5pct']}%.{align_note}"
            )
    if neutral_sample is not None:
        if neutral_sample.get("sample_reliable"):
            math_interp.append(
                f"Neutral reference sample ({neutral_sample.get('sample_mode')}, {neutral_sample.get('sample_pixel_count')} px): "
                f"temperature={neutral_sample.get('neutral_temperature_label')} (warmth={neutral_sample.get('neutral_warmth_index'):+.3f}), "
                f"tint={neutral_sample.get('neutral_tint_label')} (gm={neutral_sample.get('neutral_tint_gm'):+.3f})."
            )
        else:
            math_interp.append(
                f"Neutral reference sample unreliable ({', '.join(neutral_sample.get('unreliable_reasons', [])) or 'invalid patch'}); "
                "light temperature from sample cannot be trusted."
            )

    if color is not None:
        pal = color.get("dominant_palette", [])
        top_hex = ", ".join(f"{c['hex']}({c['pct']:.1f}%)" for c in pal[:3])
        math_interp.append(
            f"Color inventory counts {color.get('unique_colors_count', 0):,} unique RGB values"
            + (f" (top palette: {top_hex})" if top_hex else "")
            + f"; gradient banding score={color.get('banding_score', 0.0):.3f} "
            f"(detected={bool(color.get('banding_detected', False))}, region={color.get('banding_region_pct', 0.0):.2f}%)."
        )
    if hdr is not None:
        if hdr.get("hdr_status") == "verified_hdr":
            math_interp.append(
                f"Verified HDR ({hdr.get('transfer_function')}, {hdr.get('bit_depth')}-bit, "
                f"primaries={hdr.get('color_primaries')}): peak={hdr.get('peak_nits')} nits, "
                f"p99={hdr.get('p99_nits')} nits, >203 nits={hdr.get('above_reference_white_pct')}%, "
                f"wide-gamut outside sRGB={hdr.get('wide_gamut_outside_srgb_pct')}%."
            )
        else:
            math_interp.append(
                f"HDR check returned status='{hdr.get('hdr_status')}' ({hdr.get('status_message', 'unverifiable')}); "
                "luminance in nits cannot be verified from this input."
            )

    if camera_exif is not None:
        exif_parts: list[str] = []
        if exif_model:
            exif_parts.append(f"camera={exif_model}")
        if exif_iso is not None:
            exif_parts.append(f"ISO={exif_iso}")
        if exif_exposure_s is not None:
            exif_parts.append(f"shutter={_format_shutter_speed(exif_exposure_s)}")
        if exif_f_number is not None:
            exif_parts.append(f"f/{exif_f_number:.2g}")
        if exif_focal_mm is not None:
            exif_parts.append(f"{exif_focal_mm:.1f}mm")
        if exif_parts:
            math_interp.append(f"Camera EXIF metadata present: {', '.join(exif_parts)}.")
    if float(metrics.get("excluded_area_pct", 0.0)) > 0.0:
        math_interp.append(
            f"User-defined exclude rectangles masked {metrics['excluded_area_pct']:.2f}% of canvas pixels."
        )
    # ------------------------------------------------------------------
    # Global limitations & reusable hard caps
    # ------------------------------------------------------------------
    global_limitations: list[str] = [
        "Single static frame: temporal phenomena (FPS, shimmer, TAA smearing, stutter) cannot be measured (temporal confidence = 0.0 / Low)."
    ]
    global_caps: list[tuple[float, str]] = []

    if sharp is not None and sharp.get("blur_borderline"):
        global_limitations.append(
            f"Blur score {float(sharp.get('blur_score', 0.0)):.1f}/100 is borderline (15-22): "
            "insufficient data to tell a soft original from mild blur; no blur diagnosis emitted."
        )

    if lossy_input:
        msg = f"Lossy input format ({metrics.get('format')}) introduces compression/ringing artifacts (hard cap <= 0.65 Medium)."
        global_limitations.append(msg)
        global_caps.append((0.65, "lossy_input"))
    if downsampled:
        msg = f"Downsampled analysis ({an_w}x{an_h} < viewport {vp_w}x{vp_h}) attenuates 1:1 micro-detail/halos (hard cap <= 0.65 Medium)."
        global_limitations.append(msg)
        global_caps.append((0.65, "downsampled_analysis"))
    if tiny_image:
        msg = f"Small analysis dimensions ({an_w}x{an_h} < 128px min side) restrict statistical reliability (hard cap <= 0.35 Low)."
        global_limitations.append(msg)
        global_caps.append((0.35, "tiny_image"))
    elif few_edges:
        msg = "Fewer than 50 strong edge pixels detected; edge/sharpness confidence capped (hard cap <= 0.35 Low)."
        global_limitations.append(msg)
        global_caps.append((0.35, "few_edges"))

    # ------------------------------------------------------------------
    # Layers 3, 4, 5: Perceptual Inferences, Probable Diagnoses, Recommendations
    # ------------------------------------------------------------------
    perceptual_inferences: list[dict[str, Any]] = []
    probable_diagnoses: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []

    stylized_styles = {"pixel_art", "cel_npr", "painterly", "low_poly", "ui"}
    is_stylized_explicit = style in stylized_styles

    def _add_inference(
        inf_id: str,
        statement: str,
        confidence: dict[str, Any],
        *,
        epistemic_status: str = "probable",
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        entry: dict[str, Any] = {
            "id": inf_id,
            "statement": statement,
            "confidence": confidence,
            **_epistemic_fields(epistemic_status, lang),
        }
        if extra_fields:
            entry.update(extra_fields)
        perceptual_inferences.append(entry)

    def _add_diag(
        diag_id: str,
        severity: str,
        category: str,
        hypothesis: str,
        evidence_ids: list[str],
        alternatives: list[str],
        base_conf: float,
        extra_caps: list[tuple[float, str]],
        extra_limits: list[str],
        rec_domain: str,
        rec_action: str,
        rec_verify: str,
        *,
        epistemic_status: str = "probable",
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        caps = list(global_caps) + extra_caps
        limits = list(global_limitations) + extra_limits
        if category.startswith("sharpness") and min(vp_w, vp_h) < _SMALL_SIDE:
            # The same line the input check draws: below it there is not enough data for micro-detail.
            caps.append((0.35, "small_image"))
            limits.append(f"Shortest side under {_SMALL_SIDE} px: not enough data for micro-detail conclusions (hard cap <= 0.35 Low).")
        quality = metrics.get("input_quality") or {}
        if quality.get("almost_black") and category not in ("input", "fidelity", "hdr"):
            return  # halo, blur or contrast of a black frame mean nothing
        if category.startswith("sharpness") or category == "color":
            if quality.get("suspected_prior_compression"):
                caps.append((0.45, "suspected_prior_compression"))
                limits.append("Pixels show a compression block grid: this diagnosis may be a capture artifact.")
            if quality.get("low_high_frequency_content"):
                caps.append((0.45, "low_high_frequency_content"))
                limits.append("Very little high-frequency content: upscaling, blur and compression cannot be told apart.")
        comparability = (diff or {}).get("comparability") or {}
        if category == "fidelity" and comparability and not comparability.get("per_pixel_metrics_reliable"):
            if diag_id != "FID-COMPARABILITY":
                caps.append((0.20, "pair_not_comparable"))
        conf = _make_confidence(base_conf, evidence_ids, limits, caps)
        entry: dict[str, Any] = {
            "id": diag_id,
            "severity": severity,
            "category": category,
            "hypothesis": hypothesis,
            "supporting_evidence": evidence_ids,
            "alternative_explanations": alternatives,
            "confidence": conf,
            **_epistemic_fields(epistemic_status, lang),
        }
        if extra_fields:
            entry.update(extra_fields)
        probable_diagnoses.append(entry)
        recommendations.append(
            {
                "diagnosis_id": diag_id,
                "target_domain": rec_domain,
                "action": rec_action,
                "verification_step": rec_verify,
            }
        )

    if (metrics.get("input_quality") or {}).get("almost_black"):
        _add_diag(
            diag_id="IMG-BLACK",
            severity="P2",
            category="input",
            hypothesis="Practically the whole picture is black. Nothing else was judged in it.",
            evidence_ids=[],
            alternatives=["A fade or loading screen caught at that instant.", "A capture that failed.", "A scene that did not render."],
            base_conf=0.60,
            extra_caps=[],
            extra_limits=[],
            rec_domain="capture",
            rec_action="Capture again at another moment. If it is always like this, check whether the scene renders at all.",
            rec_verify="Open the picture and confirm that the scene is visible before measuring.",
            epistemic_status="measured",
        )

    quality = metrics.get("input_quality") or {}
    if quality.get("mostly_one_color") and style not in ("ui", "pixel_art"):
        _add_diag(
            diag_id="IMG-FLAT",
            severity="P2",
            category="input",
            hypothesis=(f"{quality['dominant_color_pct']:.0f}% of the picture is a single color: it may be a loading screen, "
                        "a menu, or a camera stuck inside an object. Check the capture before reading other figures."),
            evidence_ids=["capture.one_color_pct"],
            alternatives=["A plain sky, fog, a wall seen up close or an intentional flat design."],
            base_conf=0.40,
            extra_caps=[],
            extra_limits=["The 80% line is uncalibrated."],
            rec_domain="capture",
            rec_action="Open the picture. If it is not the scene you meant, capture it again.",
            rec_verify="The scene is visible and fills the frame.",
        )

    # 0. Pair does not support per-pixel comparison (v3)
    pair = (diff or {}).get("comparability") or {}
    if pair and pair.get("verdict") != "comparable":
        _add_diag(
            diag_id="FID-COMPARABILITY",
            severity="P2" if pair["verdict"] == "insufficient_data" or pair.get("still_geometry") else "P1",
            category="fidelity",
            hypothesis=(
                f"Per-pixel A/B numbers are not reliable for this pair ({pair['verdict']}): "
                + " ".join(pair.get("reasons", []))
            ),
            evidence_ids=["fidelity.comparability"],
            alternatives=["A very large intentional visual change (new renderer or lighting) can also break the match."],
            base_conf=0.60,
            extra_caps=[],
            extra_limits=[],
            rec_domain="capture_hygiene",
            rec_action=(
                "If the camera did not move, declare it with --same-camera and compare whole-frame figures; per-pixel numbers then "
                "describe the change of content." if pair.get("still_geometry") else
                "Capture both frames from the same camera position, FOV and resolution; use --auto-align for pure shifts."
            ),
            rec_verify="Re-run and confirm comparability.verdict is 'comparable'.",
        )

    # 1. A/B Geometric Mismatch (P0)
    if geometric_mismatch_invalid:
        _add_diag(
            diag_id="FID-001",
            severity="P0",
            category="fidelity",
            hypothesis="A/B pixel comparison is invalid because candidate and reference aspect ratios differ by >2%.",
            evidence_ids=["fidelity.geometric_mismatch", "fidelity.pixel_diff_valid"],
            alternatives=["Different crop/HUD bars between captures; run with matching --crop or --auto-trim-bars."],
            base_conf=0.0,
            extra_caps=[(0.0, "ab_geometric_mismatch")],
            extra_limits=["A/B pixel metrics cannot be computed across mismatched aspect ratios without explicit alignment."],
            rec_domain="capture_hygiene",
            rec_action="Crop/trim both captures to identical viewport aspect ratio, or explicitly specify --align-mode letterbox.",
            rec_verify="Re-run Mode B and confirm geometric_mismatch=false and pixel_diff_valid=true.",
            epistemic_status="unmeasurable",
        )

    # 1b. Mode B Auto-alignment failure (SSIM refused)
    if (
        diff is not None
        and isinstance(diff.get("alignment"), dict)
        and diff["alignment"].get("enabled")
        and not diff["alignment"].get("succeeded")
    ):
        _add_diag(
            diag_id="FID-ALIGN-FAIL",
            severity="P1",
            category="fidelity",
            hypothesis=(
                f"Mode B translational auto-alignment failed (corr={diff['alignment'].get('correlation')}, "
                f"overlap={diff['alignment'].get('overlap_pct')}%); SSIM was refused to avoid invalid misalignment scores."
            ),
            evidence_ids=["fidelity.alignment", "fidelity.ssim_refused_reason"],
            alternatives=[
                "Camera angle/FOV/rotation changed between captures, or frames depict different scenes.",
                "Large non-rigid shift or heavy lighting/geometry change exceeding translational phase correlation.",
            ],
            base_conf=0.0,
            extra_caps=[(0.0, "ab_alignment_failed")],
            extra_limits=["SSIM-lite cannot be reliably computed when frame alignment fails."],
            rec_domain="capture_hygiene",
            rec_action="Re-capture A/B frames from identical camera pose/FOV, or evaluate single-frame metrics separately instead of pixel diff/SSIM.",
            rec_verify="Re-run with --auto-align and confirm alignment.succeeded=true and ssim_lite is finite.",
            epistemic_status="unmeasurable",
        )

    # 2. Isotropic noise / grain (weak, moderate, high / noise-dominated) (1.4)
    if sharp is not None and (sharp["noise_dominated"] or sharp.get("noise_detected")):
        noise_level = str(sharp.get("noise_level") or ("high" if sharp["noise_dominated"] else "low"))
        iso_sig = float(
            sharp.get("isotropic_noise_sigma_255", sharp.get("estimated_noise_sigma_255", 0.0))
        )
        noise_sev = "P1" if (sharp["noise_dominated"] or noise_level in ("moderate", "high")) else "P2"
        noise_ev = [
            "sharpness.estimated_noise_sigma",
            "sharpness.isotropic_noise_sigma_255",
            "sharpness.noise_level",
            "sharpness.edge_coherence",
        ]
        if sharp["noise_dominated"]:
            noise_ev.append("sharpness.noise_dominated")
            noise_hyp = (
                f"Scene high-frequency activity is dominated by high isotropic noise/grain "
                f"(level={noise_level}, isotropic sigma={iso_sig:.2f}/255) rather than structured edges."
            )
        else:
            noise_hyp = (
                f"{noise_level.capitalize()} isotropic noise/grain detected "
                f"(isotropic sigma={iso_sig:.2f}/255, non-edge coherence={sharp.get('non_edge_coherence', 0.0):.2f}); "
                "noise was discounted before halo evaluation."
            )
        noise_alts = (
            ["Intentional film grain, retro dithering, or stippled art texture."]
            if style in ("auto", "photo", "pixel_art")
            else ["ISO sensor noise, under-sampled raytracing/GI, or film-grain post-processing."]
        )
        noise_rec = (
            "Inspect native 3x zoom crop; reduce film grain / increase path-tracing samples or apply "
            "edge-preserving denoise if unintentional."
        )
        if has_photo_context and exif_high_iso:
            noise_ev.append("camera_exif.iso")
            noise_hyp = (
                f"Measured {noise_level} isotropic sensor noise (isotropic sigma={iso_sig:.2f}/255) "
                f"consistent with high camera ISO ({exif_iso})."
            )
            noise_alts.insert(0, f"Expected high-ISO sensor readout/shot noise at ISO {exif_iso} in low light.")
            noise_rec = (
                f"Lower camera ISO below {exif_iso} (add light, widen aperture, or use tripod/slower shutter) "
                "or apply luminance-preserving RAW denoise."
            )
        _add_inference(
            "INF-NOISE",
            (
                f"Indicates {noise_level} isotropic noise/grain (sigma={iso_sig:.2f}/255) separated from "
                "directional fine textures and excluded from sharpening halo scoring."
            ),
            _make_confidence(
                0.82 if noise_level in ("moderate", "high") else 0.74,
                ["sharpness.isotropic_noise_sigma_255", "sharpness.noise_level"],
                global_limitations,
                global_caps,
            ),
            epistemic_status="probable",
        )
        _add_diag(
            diag_id="SHP-NOISE",
            severity=noise_sev,
            category="sharpness_noise",
            hypothesis=noise_hyp,
            evidence_ids=noise_ev,
            alternatives=noise_alts,
            base_conf=0.82 if (has_photo_context and exif_high_iso) else (0.80 if noise_level in ("moderate", "high") else 0.72),
            extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
            extra_limits=["Style prior is 'auto'; verify whether grain/dithering is intentional."] if style == "auto" else [],
            rec_domain="denoising_or_capture",
            rec_action=noise_rec,
            rec_verify="Re-run with --analysis-width 0 and confirm isotropic_noise_sigma_255 drops below 2.8/255.",
            epistemic_status="probable",
            extra_fields={"noise_level": noise_level},
        )

    local = metrics.get("local_noise") or {}
    if local.get("detected") and not (sharp or {}).get("noise_detected"):
        _add_diag(
            diag_id="SHP-NOISE-LOCAL",
            severity="P2",
            category="sharpness_noise",
            hypothesis=(
                f"Pixel-scale noise in part of the frame ({local['noisy_tiles_pct']:.1f}% of tiles, area x,y,w,h % = {local['box_pct']}; "
                f"{local['lone_bright_px_per_mp']:.0f} lone bright pixels per megapixel). The frame-wide figure misses it."
            ),
            evidence_ids=["local_noise.noisy_tiles_pct", "local_noise.lone_bright_px_per_mp"],
            alternatives=["Fine dithering, starry sky, snow, sand or grain painted into the texture."],
            base_conf=0.55,
            extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
            extra_limits=["Noise already smoothed by a denoiser is not seen in a single frame."],
            rec_domain="ray_tracing_or_capture",
            rec_action="Zoom into that area. If it is ray-traced shadow, reflection or GI, check samples per pixel and the denoiser inputs before touching sharpness.",
            rec_verify="Capture the same camera again and compare that area, still and in motion.",
            epistemic_status="probable",
        )

    # 2b. Blur / Defocus Diagnosis (1.3: with mandatory alternative explanations — fog, DoF, motion blur)
    if sharp is not None and sharp.get("blur_detected"):
        b_level = str(sharp.get("blur_level", "mild"))
        b_score = float(sharp.get("blur_score", 0.0))
        b_width = float(sharp.get("edge_transition_width_px", 0.0))
        b_sharp = float(sharp.get("local_sharpness", 0.0))
        b_sev = "P1" if b_level in ("moderate", "severe") and not (metrics.get("input_quality") or {}).get("declared_lossy_source") else "P2"
        b_ev = [
            "sharpness.blur_score",
            "sharpness.blur_level",
            "sharpness.edge_transition_width_px",
            "sharpness.local_sharpness",
        ]
        b_alts = [
            "Intentional atmospheric fog, mist, or volumetric haze softening edge transitions.",
            "Optical or cinematic Depth of Field (DoF) / bokeh focus falloff.",
            "Camera or subject motion blur during exposure or fast panning.",
            "Two frames blended by the recorder or editor (sped-up video, frame rate conversion): look for a double image.",
            "Aggressive temporal anti-aliasing (TAA), low internal render resolution, or soft upscaler pass.",
        ]
        b_hyp = (
            f"Detected {b_level} blur/defocus (blur_score={b_score:.1f}/100, "
            f"median edge width={b_width:.2f}px, local sharpness={b_sharp:.3f})."
        )
        b_rec = (
            "Check optical focus / render scale / TAA sharpness and inspect native 3x zoom crop to separate "
            "unintentional defocus or soft upscaling from intentional DoF, fog, or motion blur."
        )
        if has_photo_context and exif_slow_shutter and exif_exposure_s is not None:
            b_ev.append("camera_exif.exposure_time_s")
            focal_note = f" at {exif_focal_mm:.0f}mm" if exif_focal_mm is not None else ""
            b_hyp = (
                f"Detected {b_level} blur/defocus (blur_score={b_score:.1f}/100, edge width={b_width:.2f}px) "
                f"paired with slow shutter {_format_shutter_speed(exif_exposure_s)}{focal_note} — "
                "consistent with handheld camera shake or motion blur."
            )
            b_alts.insert(
                0,
                f"Handheld camera shake or subject motion blur caused by slow shutter {_format_shutter_speed(exif_exposure_s)}{focal_note}.",
            )
            b_rec = (
                f"Use a faster shutter speed than {_format_shutter_speed(exif_exposure_s)}, enable OIS/IBIS, "
                "or stabilize on a tripod; verify autofocus accuracy."
            )
        _add_inference(
            "INF-BLUR",
            (
                f"Suggests {b_level} image blur/defocus across structured edges "
                f"(blur_score={b_score:.1f}/100, edge transition width={b_width:.2f}px)."
            ),
            _make_confidence(
                0.80 if b_level in ("moderate", "severe") else 0.72,
                ["sharpness.blur_score", "sharpness.edge_transition_width_px"],
                global_limitations,
                global_caps + ([(0.60, "style_auto_intent")] if style == "auto" else []),
            ),
            epistemic_status="probable",
            extra_fields={"blur_level": b_level},
        )
        _add_diag(
            diag_id="SHP-BLUR",
            severity=b_sev,
            category="sharpness_blur",
            hypothesis=b_hyp,
            evidence_ids=b_ev,
            alternatives=b_alts,
            base_conf=0.82 if b_level in ("moderate", "severe") else 0.72,
            extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
            extra_limits=["Static frame cannot separate unintentional defocus from intentional DoF, fog, or motion blur without scene context."],
            rec_domain="focus_or_anti_aliasing",
            rec_action=b_rec,
            rec_verify="Inspect native 3x zoom_check on focal subject and re-run to confirm blur_score < 15 (blur_level='none').",
            epistemic_status="probable",
            extra_fields={"blur_level": b_level},
        )

    # 3. Oversharpening / Halo Risk (Style-aware: pixel_art/cel_npr/painterly ALWAYS require 3x zoom confirmation!)
    if sharp is not None and not sharp["noise_dominated"]:
        os_en = sharp["risk_level_en"]
        if os_en in ("Moderate", "High"):
            is_zoom_required_style = style in ZOOM_REQUIRED_HALO_STYLES
            codec_grid = bool((metrics.get("input_quality") or {}).get("suspected_prior_compression"))
            # An 8 px codec grid makes ringing look like sharpening halos: same downgrade as stylized art.
            why = f"under stylized '{style}' prior" if is_zoom_required_style else "next to an 8 px compression grid"
            mostly_dense = (sharp.get("overshoot_in_dense_texture_pct") or 0.0) >= 60.0
            # One frame cannot tell leaf cutouts from sharpening, so only the caller's declaration lowers it.
            dense = (
                mostly_dense and bool(metrics.get("declared_foliage"))
                and not metrics.get("oversharpening_inflation_warning")
            )
            if dense and not (is_zoom_required_style or codec_grid):
                why = "concentrated in dense fine texture (foliage cutouts, pixel textures)"
            # Letters and panel edges raise the measure with no sharpening. A rise against a reference is
            # evidence of its own, so it keeps the full severity.
            two_tone = (
                (sharp.get("overshoot_in_two_tone_areas_pct") or 0.0) >= HALO_TWO_TONE_PCT
                and not metrics.get("oversharpening_inflation_warning")
                and not metrics.get("halo_rose_vs_reference")
            )
            if two_tone and not (is_zoom_required_style or codec_grid or dense):
                why = "mostly on flat two-tone areas (text, HUD, panels, or thin shapes against a plain background)"
            if is_zoom_required_style or codec_grid or dense or two_tone:
                # 1.2: Never emit automatic P0/P1 oversharpening defect verdict for pixel_art/cel_npr/painterly;
                # downgrade to verification prompt requiring native 3x zoom confirmation.
                _add_inference(
                    "INF-HALO",
                    (
                        f"Measured {os_en.lower()} edge overshoot signal ({sharp['overshoot_edge_pct']:.1f}% of strong edges) "
                        f"{why} — requires native 3x zoom confirmation before attributing to artificial oversharpening."
                    ),
                    _make_confidence(
                        0.50,
                        ["sharpness.overshoot_edge_pct", "sharpness.oversharpening_score_0_100"],
                        global_limitations
                        + [
                            f"Stylized '{style}' edges (drawn outlines, pixel-art steps, brush strokes) and video/JPEG compression frequently trigger false halo cues; native 3x zoom confirmation is mandatory."
                        ],
                        global_caps + [(0.50, "stylized_zoom_verification_required")],
                    ),
                    epistemic_status="probable",
                    extra_fields={"zoom_verification_required": True},
                )
                _add_diag(
                    diag_id="SHP-HALO",
                    severity="P2",
                    category="sharpness",
                    hypothesis=(
                        f"Elevated edge overshoot signal {why} — do NOT treat as an automatic oversharpening defect; "
                        "confirm visually on native 3x zoom first."
                    ),
                    evidence_ids=[
                        "sharpness.overshoot_edge_pct",
                        "sharpness.edge_clip_pct",
                        "sharpness.hf_gradient_ratio",
                    ],
                    alternatives=(
                        ["Text, HUD or panel edges: thin strokes raise this measure with no sharpening at all. "
                         "In a game capture, leave the HUD out with --exclude-rect and run again."]
                        if two_tone else []
                    ) + [
                        f"Intentional drawn/ink outlines, pixel-art step edges, or high-contrast brush strokes inherent to '{style}'.",
                        "Video compression (YouTube/stream H.264/VP9) or JPEG ringing baked into the capture source.",
                        "Stylized rim lighting or cel-shaded specular transitions along silhouette borders.",
                    ],
                    base_conf=0.50,
                    extra_caps=[(0.50, "stylized_zoom_verification_required" if is_zoom_required_style
                                 else "compression_grid_zoom_verification_required" if codec_grid
                                 else "dense_texture_zoom_verification_required" if dense
                                 else "two_tone_zoom_verification_required"), (0.65, "unverified_edge_triage")],
                    extra_limits=[
                        f"Automatic P1 oversharpening verdict suppressed {why}: inspect native 3x zoom_check to separate drawn/pixel edges and video compression from real sharpening halos."
                    ],
                    rec_domain="visual_verification",
                    rec_action=(
                        "Inspect the native 3x zoom_check crop BEFORE changing any sharpening setting; if it is a game, "
                        "capture the same shot with sharpening at 0 and compare. "
                        "only reduce sharpening/CAS if artificial double-edge bright/dark halos appear outside drawn or pixel-grid borders."
                    ),
                    rec_verify="Inspect native 3x zoom_check PNG at 100% scale to confirm or rule out sharpening halos.",
                    epistemic_status="probable",
                    extra_fields={
                        "zoom_verification_required": True,
                        "verdict_status": "verification_required",
                    },
                )
            else:
                sev = "P0" if (os_en == "High" or metrics.get("oversharpening_inflation_warning")) else "P1"
                _add_inference(
                    "INF-HALO",
                    (
                        f"Suggests {os_en.lower()} edge haloing/overshoot ({sharp['overshoot_edge_pct']:.1f}% of strong edges), "
                        "consistent with aggressive sharpening filters (e.g., CAS/UnsharpMask/driver sharpening)."
                    ),
                    _make_confidence(
                        0.80,
                        ["sharpness.overshoot_edge_pct", "sharpness.oversharpening_score_0_100"],
                        global_limitations + ["Unverified 4-cause edge triage before human inspection of native 3x zoom_check."],
                        global_caps + [(0.65, "unverified_edge_triage")],
                    ),
                    epistemic_status="probable",
                    extra_fields={"zoom_verification_required": True},
                )
                _add_diag(
                    diag_id="SHP-HALO",
                    severity=sev,
                    category="sharpness",
                    hypothesis="Artificial edge sharpening/overshoot halos detected along directional edge profiles.",
                    evidence_ids=[
                        "sharpness.overshoot_edge_pct",
                        "sharpness.edge_clip_pct",
                        "sharpness.hf_gradient_ratio",
                    ],
                    alternatives=(["Most of the signal sits in dense fine texture (foliage cutouts, pixel textures): "
                                   "compare with sharpening off, or declare --foliage if that is what the frame shows."]
                                  if mostly_dense else []) + [
                        "Bright rim lighting or specular highlights aligned with silhouette edges.",
                        "Pre-existing sharpening or video compression ringing baked into compressed source.",
                    ],
                    base_conf=0.80,
                    extra_caps=[(0.65, "unverified_edge_triage")],
                    extra_limits=["Confirm halo ringing visually on native 3x zoom_check before final attribution."],
                    rec_domain="post_processing",
                    rec_action="Lower CAS/UnsharpMask strength or disable GPU driver sharpening; check upscaler sharpening slider.",
                    rec_verify="Inspect native 3x zoom_check PNG and re-run to confirm overshoot_edge_pct < 8%.",
                    epistemic_status="probable",
                    extra_fields={"zoom_verification_required": True},
                )
        elif sharp["hf_gradient_ratio"] >= 0.85 and sharp["edge_clip_pct"] < 1.5 and style == "auto":
            _add_inference(
                "INF-CRISP-EDGE",
                (
                    "Suggests crisp step edges without directional halo overshoot — typical of pixel art, "
                    "UI graphics, cel-shaded ink outlines, or sharp native rendering."
                ),
                _make_confidence(
                    0.72,
                    ["sharpness.hf_gradient_ratio", "sharpness.overshoot_edge_pct"],
                    global_limitations + ["Style is 'auto'; verify edge origin on native 3x zoom crop."],
                    global_caps + [(0.60, "style_auto_intent"), (0.65, "unverified_edge_triage")],
                ),
                epistemic_status="probable",
                extra_fields={"zoom_verification_required": True},
            )

    # 3b. Camera EXIF contextual cues (high ISO / slow shutter in photos)
    if has_photo_context and camera_exif is not None:
        if exif_slow_shutter and exif_exposure_s is not None:
            focal_note = f" at {exif_focal_mm:.0f}mm" if exif_focal_mm is not None else ""
            _add_inference(
                "INF-EXIF-SHUTTER",
                (
                    f"Camera EXIF reports slow shutter {_format_shutter_speed(exif_exposure_s)}{focal_note}, "
                    "which increases handheld camera-shake or subject motion-blur risk."
                ),
                _make_confidence(
                    0.75,
                    ["camera_exif.exposure_time_s"] + (["camera_exif.focal_length_mm"] if exif_focal_mm is not None else []),
                    global_limitations,
                    global_caps,
                ),
                epistemic_status="measured",
            )
        if exif_high_iso and exif_iso is not None and not (sharp is not None and sharp.get("noise_dominated")):
            _add_inference(
                "INF-EXIF-ISO",
                (
                    f"Camera EXIF reports elevated sensitivity (ISO {exif_iso}); expect elevated photon/readout noise "
                    "or aggressive in-camera noise reduction smoothing fine detail."
                ),
                _make_confidence(
                    0.75,
                    ["camera_exif.iso", "sharpness.estimated_noise_sigma"] if sharp is not None else ["camera_exif.iso"],
                    global_limitations,
                    global_caps,
                ),
                epistemic_status="measured",
            )

    # 4. Mode B Upscaled Oversharpening or Detail Inflation
    if metrics.get("oversharpening_inflation_warning"):
        inf_sev = "P2" if style in ZOOM_REQUIRED_HALO_STYLES else "P0"
        _add_diag(
            diag_id="FID-INFLATE",
            severity=inf_sev,
            category="fidelity",
            hypothesis="Candidate beats reference detail/interest-point score despite equal/lower viewport pixels while showing elevated oversharpening.",
            evidence_ids=["oversharpening_inflation_warning", "sharpness.overshoot_edge_pct"],
            alternatives=[
                "Added high-frequency scene texture absent in reference.",
                "Drawn/pixel edges or video compression artifacts mimicking halos (verify on 3x zoom).",
            ],
            base_conf=0.50 if style in ZOOM_REQUIRED_HALO_STYLES else 0.82,
            extra_caps=(
                [(0.50, "stylized_zoom_verification_required"), (0.65, "unverified_edge_triage")]
                if style in ZOOM_REQUIRED_HALO_STYLES
                else [(0.65, "unverified_edge_triage")]
            ),
            extra_limits=["Visually verify native 3x zoom_check side-by-side with reference."],
            rec_domain="upscaling_or_sharpening",
            rec_action="Do not accept higher tracker/point count as genuine detail recovery; inspect native 3x zoom and reduce sharpening pass if halos confirmed.",
            rec_verify="Inspect native zoom_check and A/B diff map for dark/bright edge halos.",
            epistemic_status="probable",
            extra_fields={"zoom_verification_required": True},
        )
    elif metrics.get("upscaled_oversharpening_warning"):
        up_sev = "P2" if style in ZOOM_REQUIRED_HALO_STYLES else "P1"
        _add_diag(
            diag_id="FID-UPSCALE-HALO",
            severity=up_sev,
            category="fidelity",
            hypothesis="Upscaled candidate viewport exceeds reference pixel count while exhibiting elevated oversharpening halos.",
            evidence_ids=["upscaled_oversharpening_warning", "sharpness.overshoot_edge_pct"],
            alternatives=[
                "Intentional crisp remaster texture detail with bright edge rim lighting.",
                "Drawn/pixel-art edges or video compression ringing (confirm on native 3x zoom).",
            ],
            base_conf=0.50 if style in ZOOM_REQUIRED_HALO_STYLES else 0.78,
            extra_caps=(
                [(0.50, "stylized_zoom_verification_required"), (0.65, "unverified_edge_triage")]
                if style in ZOOM_REQUIRED_HALO_STYLES
                else [(0.65, "unverified_edge_triage")]
            ),
            extra_limits=["Visually inspect native 3x zoom_check to confirm upscaler ringing."],
            rec_domain="upscaler_qa",
            rec_action="Reduce FSR/DLSS/AI-upscaler sharpening parameter to avoid synthetic haloing after confirming on 3x zoom.",
            rec_verify="Re-run Mode B at --analysis-width 0 and inspect native zoom_check.",
            epistemic_status="probable",
            extra_fields={"zoom_verification_required": True},
        )

    # 5. Photometric / Tonal & Clipping Diagnoses (Style, Key-Type & Dark-Silhouette Aware!)
    if tonal is not None:
        flags = set(tonal.get("flags", []))
        key_type = tonal["key_type"]
        dark_silhouette = bool(tonal.get("dark_silhouette_candidate", False))
        p99_p01 = tonal.get("effective_contrast_p99_p01")

        if dark_silhouette:
            _add_inference(
                "INF-DARK-SILHOUETTE",
                (
                    f"Suggests intentional dark-silhouette lighting (low-key background with strong P99-P01="
                    f"{p99_p01 if p99_p01 is not None else 0.0:.3f} tail contrast and "
                    f"{tonal.get('bright_accent_pct', 0.0):.2f}% bright focal accents) rather than flat broken gamma."
                ),
                _make_confidence(
                    0.76,
                    ["photometric.effective_contrast_p99_p01", "photometric.bright_accent_pct", "photometric.dark_silhouette_candidate"],
                    global_limitations,
                    global_caps + ([(0.60, "style_auto_intent")] if style == "auto" else []),
                ),
                epistemic_status="probable",
            )

        # Crushed blacks (key-aware + dark-silhouette aware!)
        if "crushed_blacks" in flags and style != "ui":
            if dark_silhouette:
                _add_diag(
                    diag_id="PHO-CRUSH",
                    severity="P2",
                    category="photometric",
                    hypothesis=(
                        f"Large near-black mass ({tonal['crushed_blacks_pct']:.1f}% < 3% luma) paired with crisp bright focal accents "
                        f"(P99-P01={p99_p01 if p99_p01 is not None else 0.0:.3f}) — likely intentional dark-silhouette art direction; "
                        "check dark shadow detail only if unintentional."
                    ),
                    evidence_ids=[
                        "photometric.crushed_blacks_pct",
                        "photometric.effective_contrast_p99_p01",
                        "photometric.dark_silhouette_candidate",
                    ],
                    alternatives=[
                        "Intentional dark-silhouette / atmospheric night aesthetic (e.g., Hollow Knight / noir backlit framing).",
                        "Unintentional black-level crush if dark foreground/environment detail was meant to remain readable.",
                    ],
                    base_conf=0.50,
                    extra_caps=[(0.50, "dark_silhouette_intent")] + ([(0.60, "style_auto_intent")] if style == "auto" else []),
                    extra_limits=["Dark-silhouette profile detected (high P99-P01 with crisp bright accents); do not condemn as broken gamma without confirming art intent."],
                    rec_domain="art_direction_check",
                    rec_action="Preserve dark silhouette framing if intentional; lift shadow floor gently only if critical gameplay geometry is unreadable.",
                    rec_verify="Inspect shadow areas at target display gamma and confirm gameplay silhouettes remain legible.",
                    epistemic_status="probable",
                    extra_fields={"dark_silhouette_candidate": True},
                )
            else:
                sev = "P2" if key_type == "low_key" else "P1"
                alts = ["Intentional low-key/noir/night lighting or dark menu background."]
                if is_stylized_explicit:
                    sev = "P2"
                    alts.append(f"Intentional dark palette under '{style}' art direction.")
                _add_diag(
                    diag_id="PHO-CRUSH",
                    severity=sev,
                    category="photometric",
                    hypothesis=f"Substantial near-black clipping ({tonal['crushed_blacks_pct']:.1f}% of pixels < 3% luma) may conceal shadow detail.",
                    evidence_ids=["photometric.crushed_blacks_pct", "photometric.light_flow_zones_pct"],
                    alternatives=alts,
                    base_conf=0.78 if style in ("photorealistic", "photo") else 0.70,
                    extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
                    extra_limits=["Low-key scenes legitimately allocate large shadow area."] if key_type == "low_key" else [],
                    rec_domain="lighting_and_tonemapping",
                    rec_action="Check black-level gamma/exposure and verify shadow detail visibility in dark regions.",
                    rec_verify="Confirm crushed_blacks_pct drops below 12% or validate intentional low-key mood.",
                    epistemic_status="probable",
                )

        # Blown highlights or single-channel highlight clipping
        if ("blown_highlights" in flags or "channel_highlight_clipping" in flags) and style != "ui":
            only_channel = "blown_highlights" not in flags
            sev = "P2" if key_type == "high_key" or only_channel else "P1"
            ev = ["photometric.blown_highlights_pct", "photometric.channel_highlight_clip_any_pct"]
            _add_diag(
                diag_id="PHO-BLOWN",
                severity=sev,
                category="photometric",
                hypothesis=(
                    ("One color channel is at its maximum, but brightness is not clipped" if only_channel else "Highlight clipping detected")
                    + f" (luma >97%: {tonal['blown_highlights_pct']:.1f}%, "
                    f"per-channel >=254: {tonal['channel_highlight_clip_pct']['any']:.1f}%)."
                ),
                evidence_ids=ev,
                alternatives=["Intentional high-key/snow/sky backdrop, emissive bloom, or UI white background."],
                base_conf=0.80 if style in ("photorealistic", "photo") else 0.70,
                extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
                extra_limits=[],
                rec_domain="exposure_and_tonemapping",
                rec_action="Apply highlight roll-off (e.g., ACES/AgX shoulder) or lower exposure/bloom intensity.",
                rec_verify="Check light_flow map and verify blown_highlights_pct < 6%.",
                epistemic_status="probable",
            )

        # Low/moderate tonal entropy & flat contrast (strictly style-aware & dark-silhouette safe!)
        if (
            ("low_tonal_entropy" in flags or "low_contrast_flat" in flags)
            and not dark_silhouette
            and style not in ("pixel_art", "cel_npr", "low_poly", "ui")
        ):
            # One frame cannot tell fog, snow or a cave from bad lighting; P1 needs a declared realistic style.
            both = "low_tonal_entropy" in flags and "low_contrast_flat" in flags
            sev = "P1" if both and style in ("photorealistic", "photo") else "P2"
            ev = ["photometric.entropy_bits", "photometric.effective_contrast_p95_p05"]
            if p99_p01 is not None:
                ev.append("photometric.effective_contrast_p99_p01")
            p99_note = f", P99-P01={p99_p01:.3f}" if p99_p01 is not None else ""
            _add_diag(
                diag_id="PHO-FLAT",
                severity=sev,
                category="photometric",
                hypothesis=(
                    f"Narrow luminance distribution (entropy={tonal['entropy_bits']:.2f} bits, "
                    f"P95-P05={tonal['effective_contrast_p95_p05']:.3f}{p99_note}): intended in fog, snow, night or minimal scenes, or lighting that lacks separation."
                ),
                evidence_ids=ev,
                alternatives=[
                    "Intentional fog, atmospheric haze, pastel/minimalist art direction, or stylized cel/flat shading.",
                ],
                base_conf=0.78 if style in ("photorealistic", "photo") else 0.65,
                extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
                extra_limits=["Cannot distinguish intentional minimalist/fog aesthetic from flat lighting without --style prior."] if style == "auto" else [],
                rec_domain="lighting_and_grading",
                rec_action="Ask what the scene should feel like first. Only if the flat look is not intended, separate subject from background with light, not with a global contrast curve.",
                rec_verify="Compare the same shot with the intended look and check that the subject and the path read clearly. Do not tune the scene to reach an entropy or contrast number.",
                epistemic_status="probable",
            )
        elif "moderate_tonal_entropy" in flags and style in ("photorealistic", "photo"):
            _add_inference(
                "INF-MOD-ENTROPY",
                (
                    f"Suggests moderate tonal spread ({tonal['entropy_bits']:.2f} bits, below ~6.0-bit photorealistic lighting target); "
                    "scene lighting may benefit from stronger directional key-to-shadow separation."
                ),
                _make_confidence(
                    0.72,
                    ["photometric.entropy_bits", "photometric.effective_contrast_p95_p05"],
                    global_limitations,
                    global_caps,
                ),
                epistemic_status="probable",
            )

        # Unbalanced light flow
        if "unbalanced_light_flow" in flags and style not in ("ui", "pixel_art"):
            lz = tonal["light_flow_zones_pct"]
            _add_inference(
                "INF-LIGHTFLOW",
                (
                    f"Indicates concentrated luminance mass (S:{lz['shadows']:.1f}% M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%), "
                    f"consistent with {key_type} exposure or limited tonal anchor range."
                ),
                _make_confidence(
                    0.70,
                    ["photometric.light_flow_zones_pct", "photometric.key_type"],
                    global_limitations,
                    global_caps + ([(0.60, "style_auto_intent")] if style == "auto" else []),
                ),
                epistemic_status="probable",
            )

    # 6. ROI & Border HUD Contamination
    if roi is not None:
        roi_caps = [(0.65, "auto_roi_proxy")] if roi["mode"] in ("auto", "thirds") else []
        roi_limits = (
            ["Auto/thirds ROI is a lightweight bottom-up saliency proxy, not semantic segmentation (hard cap <= 0.65 Medium)."]
            if roi["mode"] in ("auto", "thirds")
            else []
        )
        d = roi["roi_vs_bg_deltas"]
        if roi.get("roi_status") == "inconclusive" or d.get("detail_density_ratio") is None:
            _add_inference(
                "INF-ROI",
                (
                    f"ROI ({roi['mode']}, {roi['area_pct']:.1f}% area) leaves insufficient background (<10%) for reliable "
                    "ROI-vs-background ratio comparison; comparative ratios omitted."
                ),
                _make_confidence(
                    0.35,
                    ["roi.area_pct"],
                    global_limitations + roi_limits + ["ROI vs background comparison inconclusive due to <10% background area."],
                    global_caps + roi_caps + [(0.35, "roi_inconclusive")],
                ),
                epistemic_status="unmeasurable",
            )
        else:
            _add_inference(
                "INF-ROI",
                (
                    f"ROI ({roi['mode']}) shows {d['detail_density_ratio']:.2f}x detail density relative to background "
                    f"(contrast delta {d['luma_contrast_delta']:+.3f}, saturation delta {d['saturation_delta']:+.3f})."
                ),
                _make_confidence(
                    0.75,
                    ["roi.detail_density_ratio", "roi.box_pct"],
                    global_limitations + roi_limits,
                    global_caps + roi_caps,
                ),
                epistemic_status="probable",
            )
        if roi.get("suspected_hud_or_overlay_contamination"):
            _add_diag(
                diag_id="ROI-HUD",
                severity="P1",
                category="capture_hygiene",
                hypothesis="Top/bottom border strips exhibit disproportionately sharp/clipped high-frequency signal consistent with HUD, subtitles, or browser chrome.",
                evidence_ids=["roi.suspected_hud_or_overlay_contamination", "roi.border_hf_ratio"],
                alternatives=["High-contrast architectural trim, foliage canopy, or text graphics near frame edges."],
                base_conf=0.72,
                extra_caps=roi_caps,
                extra_limits=roi_limits,
                rec_domain="capture_hygiene",
                rec_action="Re-run analysis with --crop T,R,B,L, --exclude-rect x,y,w,h, and/or --auto-trim-bars to exclude HUD/chrome overlays.",
                rec_verify="Inspect heatmap/ROI overlay and confirm suspected_hud_or_overlay_contamination=false.",
                epistemic_status="probable",
            )

    # 7. Color Count, Palette & Gradient Banding (2.1)
    if color is not None:
        if color.get("lossy_source_warning"):
            _add_inference(
                "INF-COLOR-LOSSY",
                (
                    "Lossy compressed input alters exact unique color count and can introduce chroma/gradient "
                    "quantization banding; treat exact color count as source-affected."
                ),
                _make_confidence(
                    0.75,
                    ["color.lossy_source_warning", "preconditions.lossy_input"],
                    global_limitations,
                    global_caps,
                ),
                epistemic_status="measured",
            )
        # One level of 255 is a relative step of about 1% in bright areas and several % in dark ones: only there is it worth an alert.
        faint = float(color.get("banding_staircase_step") or 0.0) < 2.0 and float(color.get("banding_staircase_level") or 0.0) >= 64.0
        if color.get("banding_detected") and not faint:
            b_score = float(color.get("banding_score", 0.0))
            b_pct = float(color.get("banding_region_pct", 0.0))
            stair_pct = float(color.get("banding_staircase_pct") or 0.0)
            stair_step = float(color.get("banding_staircase_step") or 0.0)
            b_sev = (
                "P2"
                if style in ("pixel_art", "cel_npr", "ui")
                else ("P1" if stair_step >= 2.0 and stair_pct >= 8.0 else "P2")
            )
            quality = metrics.get("input_quality") or {}
            compressed = bool(
                quality.get("lossy_compression") or quality.get("suspected_prior_compression")
                or color.get("lossy_source_warning")
            )
            lowered = compressed and b_sev == "P1"
            if lowered:
                b_sev = "P2"  # compression draws steps of its own
            _add_inference(
                "INF-BANDING",
                (
                    f"Gradient stair-stepping/banding detected across ~{b_pct:.1f}% of pixels "
                    f"(banding_score={b_score:.3f})."
                ),
                _make_confidence(
                    0.80,
                    ["color.banding_score", "color.banding_region_pct"],
                    global_limitations,
                    global_caps + ([(0.60, "style_auto_intent")] if style == "auto" else []),
                ),
                epistemic_status="probable",
            )
            _add_diag(
                diag_id="COL-BANDING",
                severity=b_sev,
                category="color",
                hypothesis=(
                    f"Gradient banding / posterization: {stair_pct:.0f}% of the frame climbs in even steps of about "
                    f"{stair_step:g} level(s) of 255 (score={b_score:.3f}, affected region={b_pct:.1f}%)."
                    + (" A one-level step is the finest 8 bits can do; look for it in dark fog and skies before acting." if stair_step < 2.0 else "")
                ),
                evidence_ids=["color.banding_score", "color.banding_detected", "color.banding_region_pct"],
                alternatives=[
                    "Intentional posterized shading, limited retro palette, or cel-shaded quantized steps.",
                    "8-bit render/export quantization or lossy video/JPEG compression in smooth skies/gradients.",
                ],
                base_conf=0.80 if style in ("photorealistic", "photo") else 0.70,
                extra_caps=(
                    ([(0.60, "style_auto_intent")] if style == "auto" else [])
                    + ([(0.45, "compressed_source")] if compressed else [])
                ),
                extra_limits=(
                    (["Lossy compression can add or exaggerate gradient banding."] if compressed else [])
                    + (["Severity lowered from P1 to P2 because the source is compressed."] if lowered else [])
                ),
                rec_domain="color_pipeline",
                rec_action="Add subtle triangular/blue-noise dithering before 8-bit quantization or render/export gradients in 10/16-bit.",
                rec_verify="Re-run with --analyzers color on lossless PNG and confirm banding_detected=false.",
                epistemic_status="probable",
            )

    # 7b. Small spots of a color the scene does not have
    stray = (color or {}).get("stray") or {}
    if stray.get("detected"):
        where = "; ".join(f"x {p['x_pct']}% y {p['y_pct']}%" for p in stray["places"])
        _add_diag(
            diag_id="COL-STRAY",
            severity="P2",
            category="color",
            hypothesis=(
                f"Small saturated spots of a color foreign to the scene (about rgb{tuple(stray['rgb'])}, "
                f"{stray['area_pct']:.2f}% of the frame). Look at: {where}."
            ),
            evidence_ids=["color.stray_area_pct"],
            alternatives=["Fire, lamps, flowers, items, magic, stained glass or HUD icons meant to stand out."],
            base_conf=0.45,
            extra_caps=[(0.45, "uncalibrated_rule")],
            extra_limits=["Size and hue only: it does not say what the spots are."],
            rec_domain="color_pipeline",
            rec_action="Look at the places listed. If they are particles or effects that skip the grading, tint them like the rest.",
            rec_verify="Capture the same shot again and compare color.stray_area_pct.",
        )

    # 7c. The border changed and the centre did not
    border = (metrics.get("vignette") or {}).get("border") or {}
    if border.get("detected"):
        _add_diag(
            diag_id="FID-BORDER",
            severity="P2",
            category="capture",
            hypothesis=(
                f"The border changed {border['border_change_pct']:+.0f}% in brightness while the centre stayed "
                f"({border['centre_change_pct']:+.0f}%): a vignette differs between the captures. Black share, contrast "
                "and mean brightness carry that change."
            ),
            evidence_ids=["vignette.border_change_pct"],
            alternatives=["The vignette was edited on purpose.", "The game fades its own vignette or exposure in and out."],
            base_conf=0.55,
            extra_caps=[(0.55, "uncalibrated_rule")],
            extra_limits=[],
            rec_domain="capture_hygiene",
            rec_action="Turn the game's vignette off or wait for it to settle, then capture both again.",
            rec_verify="Compare two captures of the same version: the border must not change.",
        )

    # 8. HDR Verification (2.3)
    if hdr is not None:
        hdr_status = hdr.get("hdr_status", "unverifiable")
        if hdr_status == "verified_hdr":
            peak = hdr.get("peak_nits")
            above_ref = hdr.get("above_reference_white_pct")
            wide_pct = hdr.get("wide_gamut_outside_srgb_pct")
            _add_inference(
                "INF-HDR-VERIFIED",
                (
                    f"Verified {hdr.get('transfer_function')} HDR signal: peak={peak} nits, "
                    f">{hdr.get('reference_white_nits', 203.0):.0f} nits={above_ref}%, "
                    f"wide-gamut outside sRGB={wide_pct}%."
                ),
                _make_confidence(
                    0.90,
                    ["hdr.transfer_function", "hdr.peak_nits", "hdr.above_reference_white_pct"],
                    global_limitations,
                    [],
                ),
                epistemic_status="measured",
            )
            if peak is not None and peak <= 203.0 and (above_ref is None or above_ref <= 0.0):
                _add_diag(
                    diag_id="HDR-SDR-CONTAINER",
                    severity="P2",
                    category="hdr",
                    hypothesis=(
                        f"HDR {hdr.get('transfer_function')} metadata is present, but measured luminance peaks at "
                        f"{peak} nits (0% above 203-nit SDR reference white — SDR-in-HDR container)."
                    ),
                    evidence_ids=["hdr.transfer_function", "hdr.peak_nits", "hdr.above_reference_white_pct"],
                    alternatives=["Intentionally dark/low-key HDR scene without specular highlights above 203 nits."],
                    base_conf=0.85,
                    extra_caps=[],
                    extra_limits=[],
                    rec_domain="hdr_mastering",
                    rec_action="Verify HDR tonemapper peak luminance target and specular highlight headroom if bright highlights were expected.",
                    rec_verify="Re-run with --check-hdr on a bright/specular frame and confirm peak_nits > 203 and above_reference_white_pct > 0.",
                    epistemic_status="measured",
                )
        else:
            _add_inference(
                "INF-HDR-UNVERIFIABLE",
                (
                    f"HDR luminance could not be verified ({hdr_status}): "
                    f"{hdr.get('status_message', '8-bit SDR or missing PQ/HLG transfer metadata')}."
                ),
                _make_confidence(
                    0.0,
                    ["hdr.hdr_status"],
                    global_limitations + ["HDR nits cannot be measured without verified PQ/HLG HDR transfer metadata."],
                    [(0.0, "hdr_unverifiable")],
                ),
                epistemic_status="unmeasurable",
            )
            if metrics.get("hdr_requested"):
                hdr_msg = str(hdr.get("status_message", "SDR 8-bit or missing PQ/HLG metadata")).rstrip(".")
                _add_diag(
                    diag_id="HDR-UNVERIFIABLE",
                    severity="P2",
                    category="hdr",
                    hypothesis=(
                        f"HDR is unverifiable from this file (status='{hdr_status}'): "
                        f"{hdr_msg}."
                    ),
                    evidence_ids=["hdr.hdr_status", "hdr.transfer_function"],
                    alternatives=["Capture was tonemapped to 8-bit SDR PNG/JPEG or stripped of cICP/iCCP HDR metadata."],
                    base_conf=0.0,
                    extra_caps=[(0.0, "hdr_unverifiable")],
                    extra_limits=["True HDR nits & wide gamut cannot be measured from 8-bit SDR or untagged captures."],
                    rec_domain="capture_hygiene",
                    rec_action="Capture native 16-bit PNG with cICP (PQ/HLG) metadata, or HDR AVIF/JXR with transfer tags preserved.",
                    rec_verify="Re-run with --check-hdr and confirm hdr_status='verified_hdr' with finite peak_nits.",
                    epistemic_status="unmeasurable",
                )

    # 9. Neutral reference sample light temperature (3.2)
    if neutral_sample is not None:
        if neutral_sample.get("sample_reliable"):
            _add_inference(
                "INF-NEUTRAL-TEMP",
                (
                    f"Neutral reference sample measures {neutral_sample.get('neutral_temperature_label')} light "
                    f"(warmth={neutral_sample.get('neutral_warmth_index'):+.3f}, "
                    f"tint={neutral_sample.get('neutral_tint_label')} {neutral_sample.get('neutral_tint_gm'):+.3f})."
                ),
                _make_confidence(
                    0.85,
                    ["neutral_sample.neutral_warmth_index", "neutral_sample.neutral_tint_gm"],
                    global_limitations,
                    global_caps,
                ),
                epistemic_status="measured",
            )
        else:
            reasons = ", ".join(neutral_sample.get("unreliable_reasons", [])) or "invalid_patch"
            _add_diag(
                diag_id="PHO-NEUTRAL-UNRELIABLE",
                severity="P2",
                category="photometric",
                hypothesis=f"Neutral reference sample is unreliable ({reasons}); light temperature cannot be measured from this patch.",
                evidence_ids=["neutral_sample.sample_reliable", "neutral_sample.unreliable_reasons"],
                alternatives=["Selected coordinates landed on clipped highlights, deep shadow, colored object, or excluded region."],
                base_conf=0.35,
                extra_caps=[(0.35, "unreliable_neutral_sample")],
                extra_limits=[f"Neutral reference patch failed reliability checks: {reasons}."],
                rec_domain="white_balance_check",
                rec_action="Reselect --neutral-sample on an unclipped, midtone neutral gray/white/stone surface.",
                rec_verify="Re-run with updated --neutral-sample coordinates and confirm sample_reliable=true.",
                epistemic_status="unmeasurable",
            )

    # ------------------------------------------------------------------
    # Overall Confidence Summary
    # ------------------------------------------------------------------
    overall_evidence: list[str] = []
    if has_spatial:
        overall_evidence.append("spatial.grid_and_harris")
    if tonal is not None:
        overall_evidence.append("photometric.histogram_and_color")
    if sharp is not None:
        overall_evidence.append("sharpness.directional_and_noise")
    if roi is not None:
        overall_evidence.append(f"roi.{roi['mode']}")
    if color is not None:
        overall_evidence.append("color.unique_palette_banding")
    if hdr is not None and hdr.get("hdr_status") == "verified_hdr":
        overall_evidence.append("hdr.verified_eotf")
    if diff is not None and diff.get("pixel_diff_valid", True):
        overall_evidence.append("fidelity.pixel_diff_and_ssim")

    overall_caps = list(global_caps)
    if style == "auto":
        overall_caps.append((0.60, "style_auto_intent"))
        global_limitations.append(
            "Style prior is 'auto': stylistic intent vs technical defect attribution is capped at <= 0.60 (Medium)."
        )
    if roi is not None and roi["mode"] in ("auto", "thirds"):
        overall_caps.append((0.65, "auto_roi_proxy"))
    if geometric_mismatch_invalid:
        overall_caps.append((0.0, "ab_geometric_mismatch"))
    if sharp is not None and sharp["risk_level_en"] in ("Moderate", "High"):
        overall_caps.append((0.65, "unverified_edge_triage"))

    base_overall = 0.85 if len(overall_evidence) >= 2 else 0.65
    overall_confidence = _make_confidence(
        base_overall,
        overall_evidence,
        global_limitations,
        overall_caps,
    )

    return {
        "objective_measurements": objective_measurements,
        "mathematical_interpretations": math_interp,
        "perceptual_inferences": perceptual_inferences,
        "probable_diagnoses": probable_diagnoses,
        "correction_recommendations": recommendations,
        "confidence": overall_confidence,
    }


def build_fps_diagnostics(
    fps_data: dict[str, Any],
    *,
    lang: str = "pt",
) -> dict[str, Any]:
    """Generate 5-layer structured diagnostics for an FPS/frametime CSV log analysis."""
    measurable = bool(fps_data.get("measurable", False)) and fps_data.get("status") == "ok"
    warnings_list = list(fps_data.get("warnings", []))
    video_caveat = any("video" in w.lower() or "youtube" in w.lower() or "container" in w.lower() for w in warnings_list)

    objective_measurements: dict[str, Any] = {
        "preconditions": {
            "mode": "fps_csv",
            "detected_format": fps_data.get("detected_format"),
            "value_column": fps_data.get("value_column"),
            "derived_from_fps": bool(fps_data.get("derived_from_fps", False)),
            "sample_count": int(fps_data.get("sample_count", 0)),
            "dropped_invalid_rows": int(fps_data.get("dropped_invalid_rows", 0)),
            "measurable": measurable,
        },
        "fps": {
            "duration_s": fps_data.get("duration_s"),
            "avg_fps": fps_data.get("avg_fps"),
            "median_fps": fps_data.get("median_fps"),
            "fps_1_pct_low": fps_data.get("fps_1_pct_low"),
            "fps_0_1_pct_low": fps_data.get("fps_0_1_pct_low"),
            "fps_1_pct_low_mean_worst": fps_data.get("fps_1_pct_low_mean_worst"),
            "fps_0_1_pct_low_mean_worst": fps_data.get("fps_0_1_pct_low_mean_worst"),
            "avg_frametime_ms": fps_data.get("avg_frametime_ms"),
            "median_frametime_ms": fps_data.get("median_frametime_ms"),
            "frametime_p99_ms": fps_data.get("frametime_p99_ms"),
            "frametime_p999_ms": fps_data.get("frametime_p999_ms"),
            "min_frametime_ms": fps_data.get("min_frametime_ms"),
            "max_frametime_ms": fps_data.get("max_frametime_ms"),
            "frame_pacing_cv": fps_data.get("frame_pacing_cv"),
            "frame_delta_p95_ms": fps_data.get("frame_delta_p95_ms"),
            "frame_delta_p99_ms": fps_data.get("frame_delta_p99_ms"),
            "uneven_pacing_pct": fps_data.get("uneven_pacing_pct"),
            "stutter_count": fps_data.get("stutter_count"),
            "stutter_pct": fps_data.get("stutter_pct"),
            "stutter_threshold_ms": fps_data.get("stutter_threshold_ms"),
        },
    }

    math_interp: list[str] = []
    perceptual_inferences: list[dict[str, Any]] = []
    probable_diagnoses: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    limitations: list[str] = list(warnings_list)
    caps: list[tuple[float, str]] = []

    if video_caveat:
        caps.append((0.50, "video_container_fps_caveat"))

    def _add_fps_diag(
        diag_id: str,
        severity: str,
        hypothesis: str,
        evidence_ids: list[str],
        alternatives: list[str],
        base_conf: float,
        extra_caps: list[tuple[float, str]],
        rec_domain: str,
        rec_action: str,
        rec_verify: str,
        *,
        epistemic_status: str,
    ) -> None:
        probable_diagnoses.append(
            {
                "id": diag_id,
                "severity": severity,
                "category": "performance_fps",
                "hypothesis": hypothesis,
                "supporting_evidence": evidence_ids,
                "alternative_explanations": alternatives,
                "confidence": _make_confidence(base_conf, evidence_ids, limitations, caps + extra_caps),
                **_epistemic_fields(epistemic_status, lang),
            }
        )
        recommendations.append(
            {
                "diagnosis_id": diag_id,
                "target_domain": rec_domain,
                "action": rec_action,
                "verification_step": rec_verify,
            }
        )

    if not measurable:
        err_msg = fps_data.get("error") or "CSV contained no valid frametime/FPS samples."
        math_interp.append(f"Frametime CSV could not be measured (status={fps_data.get('status')}): {err_msg}")
        _add_fps_diag(
            diag_id="FPS-UNMEASURABLE",
            severity="P1",
            hypothesis=f"Framerate and frame pacing could not be measured from the supplied CSV: {err_msg}",
            evidence_ids=["fps.status", "fps.sample_count"],
            alternatives=["Wrong file path, unsupported delimiter/header, or empty capture log."],
            base_conf=0.0,
            extra_caps=[(0.0, "fps_csv_unmeasurable")],
            rec_domain="telemetry_hygiene",
            rec_action="Export a valid frametime CSV from PresentMon, CapFrameX, or MangoHud containing MsBetweenPresents or frametime_ms.",
            rec_verify="Re-run with --fps-csv and confirm status='ok' and sample_count >= 100.",
            epistemic_status="unmeasurable",
        )
        return {
            "objective_measurements": objective_measurements,
            "mathematical_interpretations": math_interp,
            "perceptual_inferences": perceptual_inferences,
            "probable_diagnoses": probable_diagnoses,
            "correction_recommendations": recommendations,
            "confidence": _make_confidence(0.0, ["fps.status"], limitations, [(0.0, "fps_csv_unmeasurable")]),
        }

    avg_fps = float(fps_data["avg_fps"])
    low_1 = float(fps_data["fps_1_pct_low"])
    low_01 = float(fps_data["fps_0_1_pct_low"])
    stutter_cnt = int(fps_data.get("stutter_count") or 0)
    stutter_pct = float(fps_data.get("stutter_pct") or 0.0)
    max_ft = float(fps_data.get("max_frametime_ms") or 0.0)
    med_ft = float(fps_data.get("median_frametime_ms") or 1.0)
    cv = float(fps_data.get("frame_pacing_cv") or 0.0)

    math_interp.append(
        f"Parsed {fps_data['sample_count']} frames ({fps_data.get('detected_format')}, {fps_data.get('duration_s')}s): "
        f"avg={avg_fps:.1f} FPS, 1% low={low_1:.1f} FPS, 0.1% low={low_01:.1f} FPS, "
        f"stutters={stutter_cnt} ({stutter_pct:.2f}%), max_ft={max_ft:.2f} ms, pacing_cv={cv:.3f}."
    )

    if video_caveat:
        _add_fps_diag(
            diag_id="FPS-VIDEO-CAVEAT",
            severity="P2",
            hypothesis="Frametime log appears to reflect a fixed video/stream container cadence rather than true game/engine present timings.",
            evidence_ids=["fps.frame_pacing_cv", "fps.warnings"],
            alternatives=["Strict hardware V-Sync / frame-limiter lock with near-zero jitter."],
            base_conf=0.50,
            extra_caps=[(0.50, "video_container_fps_caveat")],
            rec_domain="telemetry_hygiene",
            rec_action="Capture frametimes directly from the game process using PresentMon, CapFrameX, or MangoHud rather than video playback.",
            rec_verify="Re-run with direct PresentMon/CapFrameX/MangoHud CSV capture.",
            epistemic_status="probable",
        )

    if stutter_pct >= 1.0 or stutter_cnt >= 3 or (max_ft >= 50.0 and max_ft >= 2.0 * med_ft):
        sev = "P0" if (stutter_pct >= 5.0 or max_ft >= 100.0) else "P1"
        perceptual_inferences.append(
            {
                "id": "INF-FPS-STUTTER",
                "statement": (
                    f"Measured {stutter_cnt} frametime spikes ({stutter_pct:.2f}%, worst frame {max_ft:.1f} ms), "
                    "which translates to perceptible hitches/micro-stutters during motion."
                ),
                "confidence": _make_confidence(0.88, ["fps.stutter_count", "fps.max_frametime_ms"], limitations, caps),
                **_epistemic_fields("measured", lang),
            }
        )
        _add_fps_diag(
            diag_id="FPS-STUTTER",
            severity=sev,
            hypothesis=(
                f"Measured frametime stutters: {stutter_cnt} spikes ({stutter_pct:.2f}% of frames, "
                f"max={max_ft:.1f} ms vs median={med_ft:.1f} ms)."
            ),
            evidence_ids=["fps.stutter_count", "fps.stutter_pct", "fps.max_frametime_ms", "fps.fps_0_1_pct_low"],
            alternatives=[
                "One-time shader compilation, asset streaming/level load, background OS task, or alt-tab during capture.",
                "VRAM oversubscription, garbage-collection pauses, or CPU main-thread stalls.",
            ],
            base_conf=0.88,
            extra_caps=[],
            rec_domain="frame_pacing_and_perf",
            rec_action="Profile worst-frame spikes (shader prewarming, async streaming, GC/CPU stalls, VRAM budget) and cap FPS below GPU 99% saturation.",
            rec_verify="Re-capture frametime CSV and confirm stutter_pct < 0.5% and 0.1% low within 35% of avg FPS.",
            epistemic_status="measured",
        )

    uneven = float(fps_data.get("uneven_pacing_pct") or 0.0)
    delta_p95 = float(fps_data.get("frame_delta_p95_ms") or 0.0)
    if uneven >= 10.0 and delta_p95 >= 4.0:
        _add_fps_diag(
            diag_id="FPS-UNEVEN-PACING",
            severity="P1",
            hypothesis=(
                f"Frames do not arrive evenly: {uneven:.1f}% differ by more than 25% from the frames just before them, "
                f"and 5% of neighbouring frames differ by {delta_p95:.1f} ms or more. The average of {avg_fps:.1f} FPS "
                "does not show this."
            ),
            evidence_ids=["fps.uneven_pacing_pct", "fps.frame_delta_p95_ms", "fps.avg_fps"],
            alternatives=[
                "VSync with a frame cost close to the refresh interval, a frame limiter fighting VSync, or generated "
                "frames presented without pacing.",
                "A capture tool that stamps frames unevenly.",
            ],
            base_conf=0.85,
            extra_caps=[],
            rec_domain="frame_pacing_and_perf",
            rec_action="Cap the frame rate at a value the slower frames can keep, or check the VSync, VRR and frame pacing settings.",
            rec_verify="Re-capture and confirm uneven_pacing_pct < 5 and frame_delta_p95_ms < 4.",
            epistemic_status="measured",
        )

    if avg_fps > 0.0 and low_1 < 0.65 * avg_fps:
        _add_fps_diag(
            diag_id="FPS-LOW-DROPS",
            severity="P1",
            hypothesis=f"1% low framerate ({low_1:.1f} FPS) drops >35% below average ({avg_fps:.1f} FPS), indicating uneven frame pacing.",
            evidence_ids=["fps.avg_fps", "fps.fps_1_pct_low", "fps.frame_pacing_cv"],
            alternatives=["Camera cut, heavy transient particle/physics burst, or CPU/GPU bottleneck transition."],
            base_conf=0.85,
            extra_caps=[],
            rec_domain="frame_pacing_and_perf",
            rec_action="Apply an in-engine frame rate cap or optimize CPU/draw-call spikes to narrow the gap between avg and 1% low FPS.",
            rec_verify="Re-capture frametime CSV and confirm fps_1_pct_low >= 0.70 * avg_fps.",
            epistemic_status="measured",
        )

    if avg_fps < 30.0:
        _add_fps_diag(
            diag_id="FPS-LOW-AVG",
            severity="P1",
            hypothesis=f"Measured average framerate ({avg_fps:.1f} FPS) is below 30 FPS.",
            evidence_ids=["fps.avg_fps", "fps.avg_frametime_ms"],
            alternatives=["Intentional 24/25 FPS cinematic playback or deliberate low-FPS power-saving cap."],
            base_conf=0.90,
            extra_caps=[],
            rec_domain="rendering_performance",
            rec_action="Reduce render resolution/upscaler input scale, shadow/RT cost, or shader/draw-call load to reach target frame budget.",
            rec_verify="Re-capture frametime CSV and confirm avg_fps meets target (e.g., >= 60 FPS).",
            epistemic_status="measured",
        )

    overall_conf = _make_confidence(
        0.90 if int(fps_data["sample_count"]) >= 100 else 0.70,
        ["fps.avg_fps", "fps.fps_1_pct_low", "fps.stutter_pct"],
        limitations,
        caps,
    )
    return {
        "objective_measurements": objective_measurements,
        "mathematical_interpretations": math_interp,
        "perceptual_inferences": perceptual_inferences,
        "probable_diagnoses": probable_diagnoses,
        "correction_recommendations": recommendations,
        "confidence": overall_conf,
    }
