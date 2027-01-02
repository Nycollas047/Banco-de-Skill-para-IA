"""How a result is meant to be read, kept in one place for every output.

A number is easy to misread, above all by an agent that copies it into an answer. So each headline
measurement says what it is and what it is not, each claim carries the sentence that must never be
said, and the answer contract built from them comes before any number.
"""

from __future__ import annotations

from typing import Any

# Neutral names: none of them sounds like a verdict. The verifier keeps ``status`` for compatibility.
STATUS_READING = {
    "evidence_available": "has_usable_measurements",
    "blocked": "blocked_by_condition",
    "insufficient_evidence": "missing_input",
    "not_verifiable": "no_instrument",
}

# measurement id without its input prefix: (reads as, do not read as)
READING: dict[str, tuple[str, str]] = {
    "sharpness.blur_score": (
        "softness heuristic, 0-100, higher is softer",
        "a diagnosis of blur; 15-22 says nothing, and depth of field, fog and art style raise it",
    ),
    "sharpness.oversharpening_score_0_100": (
        "halo and edge overshoot heuristic, 0-100",
        "proof that a sharpening filter was applied; on-screen text and HUD alone can raise it",
    ),
    "sharpness.estimated_noise_sigma": ("high-frequency residue in flat areas", "identified film grain or sensor noise"),
    "local_noise.noisy_tiles_pct": ("areas that look like pixel grain", "proof of ray tracing noise; dithering does the same"),
    "local_noise.lone_bright_px_per_mp": ("lone bright pixels", "confirmed fireflies; stars and glints count too"),
    "color.banding_score": ("stair steps inside smooth gradients, 0-1", "confirmed bit-depth banding"),
    "color.banding_region_pct": ("share of pixels that are flat with a small step beside them, low-poly faces included", "banding confirmed in that area"),
    "color.banding_staircase_pct": ("share of the frame where a gradient climbs in even steps", "visible banding: a 1-level step is often invisible"),
    "photometric.crushed_blacks_pct": ("pixels at or below the black clipping limit", "lost shadow detail by itself; night scenes and black bars raise it"),
    "photometric.blown_highlights_pct": ("pixels at or above the white clipping limit", "bad exposure; lamps, sky and HUD text raise it"),
    "photometric.effective_contrast_p99_p01": ("tonal range without the 1% extremes", "good or bad contrast"),
    "photometric.mean_saturation": ("average colorfulness of pixels", "color accuracy"),
    "tone.contrast_p95_p05": ("spread of encoded brightness", "good or bad lighting"),
    "tone.local_contrast_median": ("typical contrast inside small areas", "legibility of a character or object"),
    "tone.median_delta": ("change of typical encoded brightness", "a change of light in the game scene by itself"),
    "tone.histogram_distance": ("how much the tonal distribution differs, 0 to 1", "a percentage of pixels changed"),
    "chroma.saturation_mean": ("average color saturation", "color accuracy"),
    "chroma.palette_distance_e76": ("distance between the main colors of the two images", "the error of the same pixels"),
    "chroma.delta_e76_mean": ("average color change of corresponding pixels", "a visibility threshold that was validated here"),
    "ssim.luma_mean": ("structural similarity of the same pixels", "a percentage of quality"),
    "ssim.luma_p05": ("similarity of the most changed 5% of windows", "the size of the changed area"),
    "fidelity.psnr_db": ("pixel error on a log scale", "perceived quality"),
    "fidelity.ssim_lite": ("structural similarity of luma, 1 is identical", "the percentage of quality kept"),
    "fidelity.fine_structure_ratio": ("fine detail kept once light is cancelled out", "image quality; noise and sharpening raise it"),
    "fidelity.detail_contrast_ratio": ("how strong the same texture looks", "lost detail; shadow, exposure and fog lower it on purpose"),
    "fidelity.tiles_softened_pct": ("areas whose texture went away under the same light", "a defect; depth of field does it on purpose"),
    "fidelity.tiles_faded_out_pct": ("areas too faint to judge fine detail", "areas that lost detail"),
    "edge.retained_pct": ("reference edges still strong enough to be found", "the share of detail that survived; a darker or hazier picture lowers it with all detail present"),
    "edge.added_pct": ("candidate edges absent from the reference", "new real detail; noise and halos add edges"),
    "frequency.high_share_pct": ("share of luma variation at the finest scales", "a percentage of real detail; adding a soft shadow lowers it with no detail lost"),
    "frequency.high_power_ratio": ("fine-scale variance, candidate over reference", "lost or gained detail; a brightness or contrast gain moves it too (about gain squared)"),
    "registration.applied": ("the candidate was resampled to align it", "a property of the captured image"),
    "frame_count": ("frames that were analyzed", "frames the file or program has"),
    "duplicates.count": ("frames nearly identical to the one before", "dropped frames; a still scene counts too"),
    "duplicates.unique_content_fps": ("new content per second of the recording", "the frame rate of the game or program"),
    "average_fps": ("frame rate the container declares", "the frame rate of the game or program"),
    "timing.median_ms": ("typical interval between recorded frames", "the frame time of the game or program"),
    "timing.long_gaps": ("recorded intervals above 1.5 times the median", "game stutter"),
    "ghosting.frames_with_candidate": ("frames holding a trail-like mixture", "confirmed ghosting"),
    "ghosting.alpha_median": ("weight of the old position in that mixture", "a renderer setting"),
    "instability.compensated_edge_alternation_pct": ("edge changes that reverse after motion compensation", "shimmering; moving objects and zoom raise it too"),
    "vignette.corner_to_center_ratio": ("corner brightness over centre brightness", "proof of a vignette effect; dark content in the corners does the same"),
    "look.key": ("typical brightness of the picture", "good or bad exposure"),
    "look.light_range_stops": ("distance between bright and dark areas of the picture", "light ratios in the game scene"),
    "look.focus_x_pct": ("horizontal place of the strongest contrast", "where people look, or where the character is"),
    "look.focus_y_pct": ("vertical place of the strongest contrast", "where people look, or where the character is"),
    "look.warm_pool_pct": ("bright warm areas", "identified fire or lamps"),
    "look_change.grade_share_pct": ("part of the change a global color grade reproduces in this scene", "a grade that works in other scenes"),
    "look_change.grade_saturation": ("saturation of the fitted grade; 1 means none was needed or none was clear", "the slider value used by the game or the artist"),
    "look_change.light_share_pct": ("ceiling for smooth light by area", "what lights placed by hand will reach"),
    "look_change.remaining_share_pct": ("what neither layer explains, compression included", "the part made by materials or by AI"),
    "integrity.resampled": ("a periodic trace left by interpolation", "which upscaler or filter was used"),
    "instability.mean_outlier_pct": ("pixels unlike both motion-compensated neighbours", "a percentage of artifacts or shimmering"),
    "instability.edge_alternation_pct": ("edge pixels that change and change back while still", "confirmed shimmering"),
    "cuts.count": ("probable hard cuts", "every scene change; fades are missed"),
    "instability.static_flicker_mean_pct": ("changes that reverse on the next frame while still", "confirmed flicker"),
    "clipping.runs": ("stretches stuck at full scale", "zero does not mean the source was never clipped"),
    "loudness.integrated_lkfs": ("gated loudness of the analyzed window", "sound pressure in dB or how loud it will be played"),
    "spectrum.highest_content_hz": ("highest frequency with content", "proof of lossy compression"),
    "events.offset_ms": ("delay between paired visual and sound events", "causality, or the latency of a system"),
    "streams.audio_start_minus_video_start_ms": ("start offset the file declares", "the offset a viewer perceives"),
    "hdr.peak_nits": ("luminance encoded in the file", "what a screen shows"),
    "hdr.solid_peak_nits": ("brightest 0.1% of the brightest sampled frame, as encoded in the file", "what a screen shows, or the peak of the master"),
    "hdr.brightest_frame_average_nits": ("average of the brightest sampled frame, as encoded", "what a screen shows"),
    "hdr.over_203_pct": ("area brighter than SDR white, in the sampled frames", "how good the HDR is"),
    "hdr.black_pct": ("area coded under 0.05 nits", "how black a screen gets"),
    "hdr.outside_srgb_pct": ("colors past sRGB, in the sampled frames", "color accuracy; under 0.2% it may be compression"),
    "hdr.state": ("identified, indicated, sdr_identified or not_verifiable, from the file alone", "how the game rendered"),
    "status": ("whether the frametime log could be read", "a result about performance"),
    "avg_fps": ("average rate of the frame times in the log", "a rate measured by VIA on the screen"),
    "fps_1_pct_low": ("99th percentile frame time, as a rate", "the same figure other tools call 1% low"),
    "stutter_count": ("frames far above the median in the log", "the cause of a stutter"),
    "frame_delta_p95_ms": ("difference between neighbouring frame times, 95th percentile", "the size of the worst hitch"),
    "uneven_pacing_pct": ("frames far from the average of the ten before them", "proof that a player notices it"),
    "flashes.max_general_flashes_in_1s": ("most flashes in one second (screening after WCAG 2.3.1)", "a certified photosensitivity test or a medical judgement"),
    "recording_cadence": ("the log may describe a recording", "a property of the program"),
}

# claim: what no result of this tool can justify saying
NEVER_SAY = {
    "ghosting": "That there is ghosting, or that there is none.",
    "flicker": "That flicker is confirmed or absent, or what causes it.",
    "shimmering": "That a number confirms or rules out shimmering.",
    "stutter": "What causes a stutter, or that a video shows the stutter of the program.",
    "frame_rate": "A frame rate taken from a video, a screenshot or an on-screen counter, as if VIA measured it.",
    "dropped_frames": "That a repeated frame was a dropped frame.",
    "pixel_difference": "That pixel error equals visible or perceived quality loss.",
    "detail_loss": "Which setting or technique caused a change, or that the candidate is worse.",
    "quality_better": "Which one is better.",
    "color_change": "Which setting caused a color change, or that one palette is better or more accurate.",
    "lighting_change": "That the lighting of the renderer is right or wrong.",
    "blur": "That the image is out of focus or badly rendered because of the score.",
    "hdr_brightness": "How bright any screen is.",
    "physical_temperature": "Any temperature.",
    "shader_cost": "Anything about GPU or shader cost.",
    "upscaler": "Which upscaler, mode or frame generation produced the pixels.",
    "audio_clipping": "That the source was never clipped.",
    "loudness": "How loud it will sound on a given system.",
    "sound_source": "What made the sound.",
    "av_offset": "That one event caused the other, or the latency of a system.",
    "av_causality": "That the visual event caused the sound.",
    "medical_diagnosis": "Any diagnosis.",
}

# reliability reason codes, in words a reader can repeat
REASONS = {
    "compression_may_alter_this_metric": "compression may have altered this measurement",
    "little_high_frequency_content": "the picture holds little fine detail, which weakens detail measurements",
    "downsampled_for_analysis": "it was measured on a downscaled copy; --analysis-width native keeps fine detail",
    "image_too_small_for_micro_detail": "the image is too small to judge fine detail",
    "non_finite_samples_replaced": "samples that were not numbers were replaced before measuring",
    "pair_not_matched": "the two images do not show the same content in the same place",
    "not_measurable": "it could not be measured on this input",
}

# diagnosis id: what commonly produces it besides the hypothesis, and how to check
CHECK_FIRST = {
    "SHP-HALO": "text, HUD, overlays and leaf cutouts can raise it: look at the zoom_check crop and rerun with --exclude-rect",
    "SHP-BLUR": (
        "depth of field, fog, motion blur, art style, a lower render resolution scaled up and strong noise "
        "reduction all soften a picture; these measurements cannot tell the last two apart"
    ),
    "COL-STRAY": "fire, lamps, flowers, items, magic and HUD icons are small and colorful too: look at the places listed",
    "FID-BORDER": "a vignette edited on purpose looks the same: capture the same version twice and compare",
    "TMP-GHOST": (
        "a video that was sped up or converted to another frame rate has frames blended two by two, which looks the same: "
        "open a flagged frame and look for a whole object drawn twice"
    ),
    "IMG-BLACK": "a fade or loading screen looks the same: capture at another moment",
    "COL-BANDING": "compression and flat art produce steps too: look at a native crop",
}

_MAX_NOT_MEASURED = 20


def in_words(reason: str) -> str:
    return REASONS.get(reason, reason.replace("_", " "))


def reading_of(evidence_id: str) -> tuple[str, str] | None:
    return READING.get(evidence_id.split(":", 1)[-1])


def reference_alerts(report: dict[str, Any]) -> set[str]:
    """Ids, without the input prefix, of the alerts raised on the reference image of a comparison."""
    return {d["id"].split(":", 1)[1] for d in report.get("diagnostics", []) if d["id"].startswith("img1:")}


def repeats_reference(diagnosis_id: str, in_reference: set[str]) -> bool:
    image, _, name = diagnosis_id.partition(":")
    return image.startswith("img") and image != "img1" and name in in_reference


def default_claims(report: dict[str, Any]) -> list[str]:
    """The questions people are likely to ask about these inputs, including the ones that mislead."""
    ids = [m["id"] for m in report.get("measurements", [])]
    inputs = [i["id"] for i in report.get("input", [])]
    images = sum(i.startswith("img") for i in inputs)
    claims: list[str] = []
    if images > 1:
        claims += ["pixel_difference", "detail_loss", "quality_better"]
        if any(":chroma." in i for i in ids):
            claims += ["color_change"]
        if any(":tone." in i for i in ids):
            claims += ["lighting_change"]
    if images:
        claims += ["blur", "upscaler", "shader_cost", "frame_rate"]
    if any(i.startswith("seq:") for i in ids):
        claims += ["flicker", "shimmering", "ghosting", "dropped_frames", "stutter", "frame_rate"]
    if any(i.startswith("fps:") for i in ids):
        claims += ["stutter", "frame_rate"]
    if any(i.startswith("audio") for i in ids):
        claims += ["audio_clipping", "loudness", "sound_source"]
    if any(i.startswith("video:hdr.") for i in ids):
        claims.append("hdr_brightness")
    if any(i.startswith("av:") for i in ids):
        claims += ["av_offset", "av_causality"]
    return list(dict.fromkeys(claims))


def _input_notes(report: dict[str, Any]) -> list[str]:
    notes = []
    inputs = report.get("input", [])
    seen, total = ((report.get("coverage") or {}).get(k) for k in ("analyzed_frames", "total_frames"))
    if (report.get("coverage") or {}).get("file_incomplete"):
        notes.append("The video file is cut off or damaged: the result covers only what could be read from it.")
    if seen is not None and total is not None and seen < total:
        notes.append(f"Only {seen} of {total} frames were analyzed: say so, and conclude nothing about the rest.")
    if any(i.get("lossy_compression") or i.get("suspected_prior_compression") for i in inputs):
        notes.append("An input is or looks lossy compressed, which alters fine detail and color by itself.")
    if any(i["id"].startswith(("img", "video", "frames")) for i in inputs):
        notes.append("VIA does not read on-screen text: labels, counters and watermarks are claims, not measurements.")
    if any(i["id"].startswith("img") for i in inputs):
        notes.append("HUD, captions and overlays are measured as part of the picture unless excluded with --exclude-rect.")
        notes.append("Out of reach of these figures: wrong or missing objects (houses without windows, odd shapes in water), stripes "
                     "or repeats in a texture, buttons covering text, seams between pieces. No alert does not mean none: open the "
                     "picture at full size and look for them.")
    for entry in report.get("measurements", []):
        ident, value = entry["id"], entry["value"]
        if ident.startswith("img") and ident.endswith("hdr.state") and value in ("identified", "indicated"):
            notes.append(f"{entry['input']} is HDR: its brightness, contrast, color, banding and halo figures were taken from the coded "
                         "values with limits made for SDR. Do not compare them with an SDR capture; for light, use the figures in nits.")
        if ident == "video:hdr.hdr_status" and value == "sdr_only":
            notes.append("This video is SDR. Labels such as HDR ON or HDR OFF in it, and any difference between the two halves, "
                         "come from how it was filmed or converted: they show nothing about HDR.")
        if ident == "video:hdr.sampled_frames":
            notes.append(f"HDR figures come from {value} frames spread over the file: a short flash between them would be missed.")
        if ident.endswith("integrity.resampled") and value:
            notes.append(f"{entry['input']} was probably resampled before this analysis: fine detail and sharpness "
                         "readings describe the resampled copy, not the original render.")
        if ident.endswith("integrity.levels_used_pct") and value is not None and value < 35.0:
            notes.append(f"{entry['input']} uses few tonal levels (posterized, quantized or flat art).")
        if ident.endswith("integrity.overlay_count") and value:
            notes.append(f"{entry['input']} has text-like marks near the border that may be HUD or captions.")
    for comparison in report.get("comparisons", []):
        verdict = comparison["comparability"]["verdict"]
        if verdict != "comparable":
            notes.append(f"{comparison['candidate']} is {verdict} against the reference: no per-pixel conclusion.")
    return notes


def contract(report: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, list[str]]:
    """What an answer may say, what it must not, what to say instead, and what to carry along."""
    can, cannot, instead, mention = [], [], [], list(_input_notes(report))
    measurements = {m["id"]: m for m in report.get("measurements", [])}
    for result in results:
        name = result["claim"]
        available = result["status"] == "evidence_available"
        (can if available else instead).append(f"{name}: {result['allowed_conclusion']}")
        cannot.append(f"{name}: {NEVER_SAY[name]}")
        mention += [c for c in result["caveats"] if c not in REASONS]  # codes are worded per measurement below
        for evidence in result["evidence"]:
            entry = measurements.get(evidence["id"])
            if entry and entry["reliability"]["level"] == "reduced":
                reasons = "; ".join(in_words(r) for r in entry["reliability"]["reasons"])
                mention.append(f"{entry['id']} is less reliable here: {reasons}.")
    unconfirmed = []
    in_reference = reference_alerts(report)
    for diagnosis in report.get("diagnostics", []):
        check = CHECK_FIRST.get(diagnosis["id"].split(":", 1)[-1])
        line = f"{diagnosis['id']} is a hypothesis raised by rules, not a finding" + (f"; {check}." if check else ".")
        if "small_image" in diagnosis.get("applied_limits", []):
            line += " The image is too small to judge fine detail: treat it as unknown until a larger capture is analyzed."
        if repeats_reference(diagnosis["id"], in_reference):
            line += " The reference raises the same alert, so its presence alone is not a difference between the images."
        unconfirmed.append(line)
    return {
        "can_state": list(dict.fromkeys(can)),
        "cannot_state": list(dict.fromkeys(cannot)),
        "say_instead": list(dict.fromkeys(instead)),
        "must_mention": list(dict.fromkeys(mention)),
        "unconfirmed": unconfirmed,
    }


def facts(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Headline measurements, each with its scope and how to read it."""
    names = {i["id"]: i.get("name") for i in report.get("input", [])}
    frames = next((m["value"] for m in report.get("measurements", []) if m["id"] == "seq:frame_count"), None)
    out = []
    for entry in report.get("measurements", []):
        meaning = reading_of(entry["id"])
        if meaning is None or entry["value"] is None or entry["reliability"]["level"] == "insufficient":
            continue
        scope: dict[str, Any] = {"input": names.get(entry["input"]) or entry["input"], "region": entry["region"]}
        resolution = (entry.get("parameters") or {}).get("analysis_resolution")
        if resolution:
            scope["analysis_resolution"] = resolution
        moment = entry.get("time") or {}
        if moment.get("at_s"):
            scope["clock"], scope["at_s"] = moment["clock"], moment["at_s"]
        if entry["input"] == "seq" and frames is not None:
            scope["frames"] = frames
        out.append(
            {
                "id": entry["id"], "value": entry["value"], "unit": entry["unit"], "scope": scope,
                "reads_as": meaning[0], "do_not_read_as": meaning[1], "reliability": entry["reliability"]["level"],
            }
        )
    return out


def not_measured(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Absence said out loud: a null with its reason, never a zero or a missing key."""
    out = list(report.get("not_measured", []))
    for entry in report.get("measurements", []):
        if entry["value"] is None or entry["reliability"]["level"] == "insufficient":
            reasons = "; ".join(in_words(r) for r in entry["reliability"]["reasons"]) or "not usable"
            out.append({"id": entry["id"], "value": None, "not_measured_because": reasons})
    if len(out) > _MAX_NOT_MEASURED:
        rest = len(out) - _MAX_NOT_MEASURED
        out = out[:_MAX_NOT_MEASURED] + [{"id": "...", "value": None, "not_measured_because": f"{rest} more in the full report"}]
    return out


def brief(shown: list[dict[str, Any]], results: list[dict[str, Any]]) -> dict[str, str]:
    """Three lines for a person: measured, not concluded, missing."""
    measured = [f"{f['id']} = {f['value']} ({f['reads_as']})" for f in shown[:5]]
    if len(shown) > 5:
        measured.append(f"and {len(shown) - 5} more under facts")
    blocked = [f"{r['claim']} ({STATUS_READING[r['status']]})" for r in results if r["status"] != "evidence_available"]
    missing = list(dict.fromkeys(m for r in results for m in r["missing_evidence"]))
    return {
        "measured": "; ".join(measured) or "nothing usable",
        "not_concluded": "; ".join(blocked) or "none of the questions checked",
        "missing": "; ".join(missing) or "nothing listed",
    }
