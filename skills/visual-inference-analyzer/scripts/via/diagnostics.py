"""5-layer structured diagnostics, style-aware triage, and hard-capped confidence engine."""

from __future__ import annotations

from typing import Any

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
) -> dict[str, Any]:
    """Generate the 5-layer structured diagnostic report and calibrated confidence summary."""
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
    has_spatial = "weighted_detail_macro_pct" in metrics

    few_edges = bool(sharp is not None and sharp.get("strong_edge_count", 0) < 50)
    geometric_mismatch_invalid = bool(
        diff is not None and diff.get("geometric_mismatch") and not diff.get("pixel_diff_valid", True)
    )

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
            "edge_coherence": sharp["edge_coherence"],
            "noise_dominated": sharp["noise_dominated"],
        }
    if roi is not None:
        objective_measurements["roi"] = {
            "scale": "analysis",
            "mode": roi["mode"],
            "box_pct": roi["box_pct"],
            "area_pct": roi["area_pct"],
            "detail_density_ratio": roi["roi_vs_bg_deltas"]["detail_density_ratio"],
            "suspected_hud_or_overlay_contamination": roi["suspected_hud_or_overlay_contamination"],
        }
    if diff is not None:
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
        math_interp.append(
            f"Luminance histogram exhibits {ent_desc} dispersion ({ent:.2f} bits, "
            f"P95-P05={tonal['effective_contrast_p95_p05']:.3f}, key={tonal['key_type']})."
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
        if sharp["noise_dominated"]:
            math_interp.append(
                f"High-frequency signal is isotropic and noise-dominated "
                f"(Immerkaer sigma={sharp['estimated_noise_sigma']:.4f}, structure-tensor coherence={sharp['edge_coherence']:.2f})."
            )
        else:
            math_interp.append(
                f"Edge structure shows directional coherence={sharp['edge_coherence']:.2f}, "
                f"noise sigma={sharp['estimated_noise_sigma']:.4f}, HF/grad={sharp['hf_gradient_ratio']:.3f}, "
                f"directional overshoot={sharp['overshoot_edge_pct']:.2f}%."
            )
    if roi is not None:
        d = roi["roi_vs_bg_deltas"]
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
            math_interp.append(
                f"A/B pixel delta: MAE={diff['mae_0_255']} (luma={diff['mae_luma_0_255']}, chroma={diff['mae_chroma_0_255']}), "
                f"PSNR={diff['psnr_db']} dB, SSIM-lite={diff['ssim_lite']}, changed(>5%)={diff['changed_pixels_over_5pct']}%."
            )

    # ------------------------------------------------------------------
    # Global limitations & reusable hard caps
    # ------------------------------------------------------------------
    global_limitations: list[str] = [
        "Single static frame: temporal phenomena (FPS, shimmer, TAA smearing, stutter) cannot be measured (temporal confidence = 0.0 / Low)."
    ]
    global_caps: list[tuple[float, str]] = []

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
    ) -> None:
        caps = list(global_caps) + extra_caps
        limits = list(global_limitations) + extra_limits
        conf = _make_confidence(base_conf, evidence_ids, limits, caps)
        probable_diagnoses.append(
            {
                "id": diag_id,
                "severity": severity,
                "category": category,
                "hypothesis": hypothesis,
                "supporting_evidence": evidence_ids,
                "alternative_explanations": alternatives,
                "confidence": conf,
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
        )

    # 2. Noise-dominated high-frequency signal (P1)
    if sharp is not None and sharp["noise_dominated"]:
        perceptual_inferences.append(
            {
                "id": "INF-NOISE",
                "statement": (
                    "Indicates that elevated high-frequency tracker/gradient energy stems from random sensor/render noise "
                    "or grain rather than coherent scene detail."
                ),
                "confidence": _make_confidence(
                    0.82,
                    ["sharpness.estimated_noise_sigma", "sharpness.edge_coherence"],
                    global_limitations,
                    global_caps,
                ),
            }
        )
        _add_diag(
            diag_id="SHP-NOISE",
            severity="P1",
            category="sharpness_noise",
            hypothesis="Scene high-frequency activity is dominated by isotropic noise/grain rather than structured edges.",
            evidence_ids=["sharpness.estimated_noise_sigma", "sharpness.edge_coherence", "sharpness.noise_dominated"],
            alternatives=(
                ["Intentional film grain, retro dithering, or stippled art texture."]
                if style in ("auto", "photo", "pixel_art")
                else ["Heavy ISO noise, under-sampled raytracing, or aggressive film-grain post-processing."]
            ),
            base_conf=0.80,
            extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
            extra_limits=["Style prior is 'auto'; verify whether grain/dithering is intentional."] if style == "auto" else [],
            rec_domain="denoising_or_capture",
            rec_action="Inspect native 3x zoom crop; reduce film grain / increase path-tracing samples or apply edge-preserving denoise if unintentional.",
            rec_verify="Re-run with --analysis-width 0 and confirm estimated_noise_sigma drops while edge_coherence rises.",
        )

    # 3. Oversharpening / Halo Risk (P0/P1)
    if sharp is not None and not sharp["noise_dominated"]:
        os_en = sharp["risk_level_en"]
        if os_en in ("Moderate", "High"):
            sev = "P0" if (os_en == "High" or metrics.get("oversharpening_inflation_warning")) else "P1"
            perceptual_inferences.append(
                {
                    "id": "INF-HALO",
                    "statement": (
                        f"Suggests {os_en.lower()} edge haloing/overshoot ({sharp['overshoot_edge_pct']:.1f}% of strong edges), "
                        "consistent with aggressive sharpening filters (e.g., CAS/UnsharpMask/driver sharpening)."
                    ),
                    "confidence": _make_confidence(
                        0.80,
                        ["sharpness.overshoot_edge_pct", "sharpness.oversharpening_score_0_100"],
                        global_limitations + ["Unverified 4-cause edge triage before human inspection of native 3x zoom_check."],
                        global_caps + [(0.65, "unverified_edge_triage")],
                    ),
                }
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
                alternatives=[
                    "Bright rim lighting or specular highlights aligned with silhouette edges.",
                    "Pre-existing sharpening baked into compressed video/screenshot source.",
                ],
                base_conf=0.80,
                extra_caps=[(0.65, "unverified_edge_triage")],
                extra_limits=["Confirm halo ringing visually on native 3x zoom_check before final attribution."],
                rec_domain="post_processing",
                rec_action="Lower CAS/UnsharpMask strength or disable GPU driver sharpening; check upscaler sharpening slider.",
                rec_verify="Inspect native 3x zoom_check PNG and re-run to confirm overshoot_edge_pct < 8%.",
            )
        elif sharp["hf_gradient_ratio"] >= 0.85 and sharp["edge_clip_pct"] < 1.5 and style == "auto":
            perceptual_inferences.append(
                {
                    "id": "INF-CRISP-EDGE",
                    "statement": (
                        "Suggests crisp step edges without directional halo overshoot — typical of pixel art, "
                        "UI graphics, cel-shaded ink outlines, or sharp native rendering."
                    ),
                    "confidence": _make_confidence(
                        0.72,
                        ["sharpness.hf_gradient_ratio", "sharpness.overshoot_edge_pct"],
                        global_limitations + ["Style is 'auto'; verify edge origin on native 3x zoom crop."],
                        global_caps + [(0.60, "style_auto_intent"), (0.65, "unverified_edge_triage")],
                    ),
                }
            )

    # 4. Mode B Upscaled Oversharpening or Detail Inflation
    if metrics.get("oversharpening_inflation_warning"):
        _add_diag(
            diag_id="FID-INFLATE",
            severity="P0",
            category="fidelity",
            hypothesis="Candidate beats reference detail/interest-point score despite equal/lower viewport pixels while showing elevated oversharpening.",
            evidence_ids=["oversharpening_inflation_warning", "sharpness.overshoot_edge_pct"],
            alternatives=["Added high-frequency scene texture absent in reference."],
            base_conf=0.82,
            extra_caps=[(0.65, "unverified_edge_triage")],
            extra_limits=["Visually verify native 3x zoom_check side-by-side with reference."],
            rec_domain="upscaling_or_sharpening",
            rec_action="Do not accept higher tracker/point count as genuine detail recovery; reduce sharpening pass.",
            rec_verify="Inspect native zoom_check and A/B diff map for dark/bright edge halos.",
        )
    elif metrics.get("upscaled_oversharpening_warning"):
        _add_diag(
            diag_id="FID-UPSCALE-HALO",
            severity="P1",
            category="fidelity",
            hypothesis="Upscaled candidate viewport exceeds reference pixel count while exhibiting elevated oversharpening halos.",
            evidence_ids=["upscaled_oversharpening_warning", "sharpness.overshoot_edge_pct"],
            alternatives=["Intentional crisp remaster texture detail with bright edge rim lighting."],
            base_conf=0.78,
            extra_caps=[(0.65, "unverified_edge_triage")],
            extra_limits=["Visually inspect native 3x zoom_check to confirm upscaler ringing."],
            rec_domain="upscaler_qa",
            rec_action="Reduce FSR/DLSS/AI-upscaler sharpening parameter to avoid synthetic haloing.",
            rec_verify="Re-run Mode B at --analysis-width 0 and inspect native zoom_check.",
        )

    # 5. Photometric / Tonal & Clipping Diagnoses (Style & Key-Type Aware!)
    if tonal is not None:
        flags = set(tonal.get("flags", []))
        key_type = tonal["key_type"]

        # Crushed blacks (key-aware: low_key scenes naturally have dark shadow mass)
        if "crushed_blacks" in flags and style != "ui":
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
            )

        # Blown highlights or single-channel highlight clipping
        if ("blown_highlights" in flags or "channel_highlight_clipping" in flags) and style != "ui":
            sev = "P2" if key_type == "high_key" else "P1"
            ev = ["photometric.blown_highlights_pct", "photometric.channel_highlight_clip_any_pct"]
            _add_diag(
                diag_id="PHO-BLOWN",
                severity=sev,
                category="photometric",
                hypothesis=(
                    f"Highlight clipping detected (luma >97%: {tonal['blown_highlights_pct']:.1f}%, "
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
            )

        # Low/moderate tonal entropy & flat contrast (strictly style-aware!)
        if ("low_tonal_entropy" in flags or "low_contrast_flat" in flags) and style not in ("pixel_art", "cel_npr", "low_poly", "ui"):
            sev = "P1" if ("low_tonal_entropy" in flags and "low_contrast_flat" in flags) else "P2"
            ev = ["photometric.entropy_bits", "photometric.effective_contrast_p95_p05"]
            _add_diag(
                diag_id="PHO-FLAT",
                severity=sev,
                category="photometric",
                hypothesis=(
                    f"Narrow luminance distribution (entropy={tonal['entropy_bits']:.2f} bits, "
                    f"contrast={tonal['effective_contrast_p95_p05']:.3f}) suggests flat/under-lit tonal separation."
                ),
                evidence_ids=ev,
                alternatives=[
                    "Intentional fog, atmospheric haze, pastel/minimalist art direction, or stylized cel/flat shading.",
                ],
                base_conf=0.78 if style in ("photorealistic", "photo") else 0.65,
                extra_caps=[(0.60, "style_auto_intent")] if style == "auto" else [],
                extra_limits=["Cannot distinguish intentional minimalist/fog aesthetic from flat lighting without --style prior."] if style == "auto" else [],
                rec_domain="lighting_and_grading",
                rec_action="Introduce key/fill lighting ratio or widen midtone/highlight contrast curve if flat look is unintentional.",
                rec_verify="Generate light_flow & binary_entropy maps and verify entropy >= 6.0 bits and contrast >= 0.35.",
            )
        elif "moderate_tonal_entropy" in flags and style in ("photorealistic", "photo"):
            perceptual_inferences.append(
                {
                    "id": "INF-MOD-ENTROPY",
                    "statement": (
                        f"Suggests moderate tonal spread ({tonal['entropy_bits']:.2f} bits, below ~6.0-bit photorealistic lighting target); "
                        "scene lighting may benefit from stronger directional key-to-shadow separation."
                    ),
                    "confidence": _make_confidence(
                        0.72,
                        ["photometric.entropy_bits", "photometric.effective_contrast_p95_p05"],
                        global_limitations,
                        global_caps,
                    ),
                }
            )

        # Unbalanced light flow
        if "unbalanced_light_flow" in flags and style not in ("ui", "pixel_art"):
            lz = tonal["light_flow_zones_pct"]
            perceptual_inferences.append(
                {
                    "id": "INF-LIGHTFLOW",
                    "statement": (
                        f"Indicates concentrated luminance mass (S:{lz['shadows']:.1f}% M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%), "
                        f"consistent with {key_type} exposure or limited tonal anchor range."
                    ),
                    "confidence": _make_confidence(
                        0.70,
                        ["photometric.light_flow_zones_pct", "photometric.key_type"],
                        global_limitations,
                        global_caps + ([(0.60, "style_auto_intent")] if style == "auto" else []),
                    ),
                }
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
        perceptual_inferences.append(
            {
                "id": "INF-ROI",
                "statement": (
                    f"ROI ({roi['mode']}) shows {d['detail_density_ratio']:.2f}x detail density relative to background "
                    f"(contrast delta {d['luma_contrast_delta']:+.3f}, saturation delta {d['saturation_delta']:+.3f})."
                ),
                "confidence": _make_confidence(
                    0.75,
                    ["roi.detail_density_ratio", "roi.box_pct"],
                    global_limitations + roi_limits,
                    global_caps + roi_caps,
                ),
            }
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
                rec_action="Re-run analysis with --crop T,R,B,L (and/or --auto-trim-bars) to exclude HUD/chrome overlays.",
                rec_verify="Inspect heatmap/ROI overlay and confirm suspected_hud_or_overlay_contamination=false.",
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
