"""Gate between a question and a conclusion: is there usable evidence in this report for that claim?

The verifier never decides that a claim is true. It says whether measurements that bear on it exist and
are usable, what is missing, and the strongest wording they allow. Claims are a fixed catalogue; the
caller picks them, no free text is interpreted.

Statuses
    evidence_available      measurements exist; read them and stay inside ``allowed_conclusion``
    blocked                 measurements exist but a condition makes them unusable for this claim
    insufficient_evidence   a kind of input or measurement is missing
    not_verifiable          VIA has no instrument that can establish this
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from via import reading
from via.core import ValidationError

VERIFIER_VERSION = 1
_BLUR_INCONCLUSIVE = (15.0, 22.0)
# Rules of this verifier, not perceptual thresholds (references/evidence_model.md).
_MIN_LOG_SAMPLES = 10
# At or below these, two images did not measurably differ. Rules of this verifier, not perceptual thresholds.
_NO_CHANGE = {
    "tone.median_delta": 0.004, "tone.local_contrast_delta": 0.004, "tone.histogram_distance": 0.02,
    "chroma.palette_distance_e76": 1.0, "chroma.saturation_delta": 0.005, "chroma.delta_e76_mean": 1.0,
}
_REASON_TEXT = {
    "compression_may_alter_this_metric": "lossy or unidentified codec, the source may differ",
    "non_finite_samples_replaced": "samples that were not numbers were replaced before measuring",
}
_MAX_REPORT_BYTES = 20_000_000


def _well_formed(report: Any) -> bool:
    if not isinstance(report, dict):
        return False
    lists = ("input", "measurements", "comparisons", "diagnostics")
    if not all(isinstance(report.get(k), list) and all(isinstance(e, dict) for e in report[k]) for k in lists):
        return False
    environment = report.get("environment")
    if environment is not None and not (
        isinstance(environment, dict)
        and all(
            isinstance(environment.get(k, []), list) and all(isinstance(e, dict) for e in environment.get(k, []))
            for k in ("captures", "comparisons")
        )
    ):
        return False
    return (
        all(isinstance(i.get("id"), str) for i in report["input"])
        and all(
            isinstance(m.get("id"), str) and ":" in m["id"] and "value" in m
            and isinstance(m.get("reliability"), dict)
            and m["reliability"].get("level") in ("normal", "reduced", "insufficient")
            and isinstance(m["reliability"].get("reasons"), list)
            for m in report["measurements"]
        )
        and all(
            isinstance(c.get("candidate"), str) and isinstance(c.get("comparability"), dict)
            and isinstance(c["comparability"].get("verdict"), str)
            for c in report["comparisons"]
        )
        and all(isinstance(d.get("id"), str) and isinstance(d.get("evidence", []), list) for d in report["diagnostics"])
    )


def load_report(path: Path) -> dict[str, Any]:
    """Read a report written by ``--report``. Nothing in it is executed or re-measured."""
    try:
        if path.stat().st_size > _MAX_REPORT_BYTES:
            raise ValidationError("bad_report", f"{path.name} is larger than {_MAX_REPORT_BYTES} bytes.")
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError) as exc:
        raise ValidationError("bad_report", f"Cannot read {path.name}: {exc}") from exc
    if not _well_formed(report):
        raise ValidationError("bad_report", f"{path.name} is not a VIA evidence report (write one with --report).")
    return report


def parse_claims(text: str) -> list[str]:
    names = [n.strip().lower() for n in text.split(",") if n.strip()]
    unknown = [n for n in names if n not in CLAIMS]
    if unknown or not names:
        raise ValidationError(
            "unknown_claim", f"Unknown claim(s): {', '.join(unknown) or '(none given)'}. See --list-claims.",
            {"claims": list(CLAIMS)},
        )
    return list(dict.fromkeys(names))


def list_claims() -> list[dict[str, str]]:
    return [{"claim": name, "question": claim.question} for name, claim in CLAIMS.items()]


class Facts:
    """Read-only view of an evidence report (``None``: nothing was analyzed)."""

    def __init__(self, report: dict[str, Any] | None) -> None:
        report = report or {}
        self.report = report
        self.measurements: dict[str, dict[str, Any]] = {m["id"]: m for m in report.get("measurements", [])}
        self.inputs: list[dict[str, Any]] = report.get("input", [])
        self.images = [i["id"] for i in self.inputs if i["id"].startswith("img")]
        self.verdicts = {c["candidate"]: c["comparability"] for c in report.get("comparisons", [])}

    def value(self, evidence_id: str) -> Any:
        entry = self.measurements.get(evidence_id)
        return None if entry is None or entry["reliability"]["level"] == "insufficient" else entry["value"]

    def ids(self, *prefixes: str) -> list[str]:
        return [i for i in self.measurements if i.startswith(prefixes) and self.value(i) is not None]

    def named(self, name: str) -> list[str]:
        """Usable ids of one metric on any input, e.g. ``levels.ch1.peak_dbfs``."""
        return [i for i in self.measurements if i.split(":", 1)[1] == name and self.value(i) is not None]

    def available(self) -> list[str]:
        found = []
        if self.images:
            found.append("static_image")
        if len(self.images) > 1:
            found.append("image_pair")
        if (self.value("seq:frame_count") or 0) >= 3:
            found.append("frame_sequence")
        if self.value("seq:timing.median_ms") is not None:
            found.append("video_timestamps")
        if self.value("fps:status") == "ok":
            found.append("frametime_log")
        if any(i.startswith("audio") for i in self.measurements):
            found.append("audio_signal")
        if self.value("av:events.offset_ms") is not None or self.value("av:events.drift_ms_per_min") is not None:
            found.append("av_event_match")
        if self.report.get("environment"):
            found.append("capture_metadata")
        if "radiograph" in self.report:
            found.append("radiograph")
        return found

    def compressed(self, input_id: str) -> bool:
        flags = next((i for i in self.inputs if i["id"] == input_id), {})
        return bool(flags.get("lossy_compression") or flags.get("suspected_prior_compression"))


def _out(
    status: str, reason: str, allowed: str, *, missing: tuple[str, ...] = (), evidence: tuple[str, ...] | list[str] = (),
    caveats: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    return {
        "status": status, "reason": reason, "missing_evidence": list(missing), "evidence": list(evidence),
        "caveats": list(caveats), "allowed_conclusion": allowed,
    }


def _needs(missing: str, reason: str, allowed: str) -> dict[str, Any]:
    return _out("insufficient_evidence", reason, allowed, missing=(missing,))


# -- time -------------------------------------------------------------------------------------------


def _ghosting(f: Facts) -> dict[str, Any]:
    if "frame_sequence" not in f.available():
        return _needs("frame_sequence", "Temporal evidence is required.", "Ghosting cannot be verified.")
    assessed = f.value("seq:ghosting.assessed_frames")
    if not assessed:
        return _out(
            "blocked",
            "No frame had enough background uncovered by motion (still view, slow motion, zoom or rotation).",
            "Ghosting cannot be verified from this window.",
        )
    hits = f.value("seq:ghosting.frames_with_candidate") or 0
    allowed = (
        "Say there is a trail candidate and show the flagged frames; do not call it confirmed."
        if hits >= 2 else
        "Say no trail candidate was measured in this window; short, faint or slow trails can still exist."
    )
    return _out(
        "evidence_available", "The trail test ran on frames with uncovered background.", allowed,
        evidence=f.ids("seq:ghosting."),
        caveats=["Motion blur, transparency and particles give the same mixture as ghosting.",
                 "In synthetic tests on photos, 4 of 18 sequences without a trail still raised a candidate."],
    )


def _flicker(f: Facts) -> dict[str, Any]:
    if "frame_sequence" not in f.available():
        return _needs("frame_sequence", "Flicker is a change over time.", "Flicker cannot be assessed.")
    static = f.value("seq:instability.static_flicker_mean_pct")
    if static is None:
        return _out(
            "blocked",
            "No three consecutive frames had a confirmed still view (it was moving, or too little could be tracked "
            "to confirm that it was not), so reversing changes cannot be separated from motion.",
            "Temporal outliers can be reported with their location; calling them flicker is not supported.",
            evidence=f.ids("seq:instability."),
        )
    caveats = ["Particles, water, blinking lights and compression also reverse between frames."]
    if f.compressed("video"):
        caveats.append("Lossy video: confirm with a higher bitrate or a lossless capture.")
    return _out(
        "evidence_available", "Reversing changes were measured while the camera was still.",
        "State how much of the picture reverses between frames and where; the cause stays a hypothesis.",
        evidence=f.ids("seq:instability.", "seq:luminance."), caveats=caveats,
    )


def _shimmering(f: Facts) -> dict[str, Any]:
    if "frame_sequence" not in f.available():
        return _needs("frame_sequence", "Shimmering is a change over time.", "Shimmering cannot be assessed.")
    return _out(
        "evidence_available", "Temporal outliers, their share on edges and, with a still camera, edge versus flat alternation were "
        "measured; there is no shimmer detector.",
        "Report instability and whether it sits on edges; naming it shimmering needs visual inspection of the frames.",
        evidence=f.ids("seq:instability."),
        caveats=["Edge crawl of about one pixel is not counted, so a low figure does not rule shimmering out."],
    )


def _log_problem(f: Facts) -> tuple[str, str] | None:
    """Why a frametime log that was given cannot speak for the program: (reason, allowed conclusion)."""
    if f.value("fps:status") != "ok":
        return (
            "The frametime log could not be read or holds no valid samples.",
            "Nothing about frame times can be stated from this file.",
        )
    cadence = f.value("fps:recording_cadence")
    if cadence:
        cause = "it was declared to come from a video" if cadence == "declared_video_source" else "its intervals are nearly constant"
        return (
            f"The log may hold the cadence of a recording ({cause}).",
            "Quote the figures as the cadence of the file. Confirm it was captured from the running program "
            "before calling them its frame rate or ruling out stutter.",
        )
    if (f.value("fps:sample_count") or 0) < _MIN_LOG_SAMPLES:
        return (
            f"The log has fewer than {_MIN_LOG_SAMPLES} samples.",
            "List the recorded frame times; they do not describe how the program runs.",
        )
    return None


def _stutter(f: Facts) -> dict[str, Any]:
    found = f.available()
    if any(i.startswith("fps:") for i in f.measurements):
        if problem := _log_problem(f):
            return _out(
                "blocked", *problem,
                evidence=[i for i in ("fps:status", "fps:recording_cadence", "fps:sample_count") if f.value(i) is not None],
            )
        averaged = f.value("fps:derived_from_fps")
        sync = f.report.get("log_sync") or {}
        counts = (f.report.get("correlations") or {}).get("counts")
        if sync.get("status") == "synchronized" and counts:
            apart = [
                f"The log was aligned with the video from the marks given (+/-{sync['uncertainty_ms']:g} ms). Long "
                f"frames: {counts['supports']} seen in the recording, {counts['contradicts']} not seen, "
                f"{counts['missing']} undecided. Happening at the same time is not cause."
            ]
        else:
            apart = (
                ["The log and the video were not synchronized: a spike in the log is not tied to a moment of the video."]
                if "frame_sequence" in found else []
            )
        uneven = f.value("fps:uneven_pacing_pct")
        if uneven is not None and uneven >= 10.0:
            apart = [*apart, (
                f"Frame pacing is uneven ({uneven:g}% of frames differ by more than 25% from the frames before them): "
                "a low or zero stutter count does not mean the motion is smooth."
            )]
        return _out(
            "evidence_available", "A frametime log was analyzed.",
            "Report the spikes and pacing figures of the log; the log does not give their cause.",
            evidence=f.ids("fps:"),
            caveats=apart + (
                ["The log stores FPS values, not frame times; short stutters may be averaged away."] if averaged else []
            ),
        )
    if "video_timestamps" in found:
        return _out(
            "insufficient_evidence", "Video timestamps describe the recording, not the frames the program rendered.",
            "Only the recording's frame intervals and repeated frames can be reported.",
            missing=("frametime_log",), evidence=f.ids("seq:timing.", "seq:duplicates."),
        )
    return _needs("frametime_log", "Stutter needs frame times.", "Stutter cannot be assessed.")


def _frame_rate(f: Facts) -> dict[str, Any]:
    out = _stutter(f)
    if out["status"] != "evidence_available":
        out["allowed_conclusion"] = "The program's frame rate cannot be stated."
        if "video_timestamps" in f.available():
            out["allowed_conclusion"] += " The recording's frame rate and unique-content rate can."
    else:
        out["allowed_conclusion"] = "State the frame rate of the log and which low-percentile definition is quoted."
        if f.value("fps:generated_frame_count"):
            shown = f.value("fps:displayed_fps")
            rate = f"the displayed rate was {shown:g} FPS" if shown is not None else "the displayed rate is unknown"
            out["caveats"].append(
                f"Frames were generated: the figures count application frames and {rate}. Say which one is quoted, "
                "and do not compare a displayed rate with a run without frame generation."
            )
        else:
            out["caveats"].append("The log does not show whether frame generation was on; check the game and driver.")
    return out


def _dropped_frames(f: Facts) -> dict[str, Any]:
    if "video_timestamps" not in f.available():
        return _needs("video_timestamps", "Missing frames need a time reference.", "Dropped frames cannot be assessed.")
    return _out(
        "evidence_available", "Recorded intervals and repeated frames were measured.",
        "Long gaps show missing time in the recording; repeated frames are not by themselves dropped frames.",
        evidence=f.ids("seq:timing.", "seq:duplicates."),
    )


# -- image pairs ------------------------------------------------------------------------------------


def _pair_gate(f: Facts, what: str) -> dict[str, Any] | None:
    cannot = f"{what} cannot be concluded."
    if len(f.images) < 2:
        return _needs("image_pair", "A comparison needs two images.", cannot)
    if not f.verdicts and any(d["id"].endswith(":FID-001") for d in f.report.get("diagnostics", [])):
        return _out(
            "blocked", "The two images have different proportions, so their pixels do not correspond.",
            cannot + " Capture both at the same resolution, or cut the same area out of both with --crop.",
        )
    if not f.verdicts:
        return _needs("comparability_verdict", "Run the fidelity analyzer so the pair is checked.", cannot)
    bad = {k: v["verdict"] for k, v in f.verdicts.items() if v["verdict"] != "comparable"}
    if bad and len(bad) == len(f.verdicts):
        return _out(
            "blocked", "The pair is not comparable: " + ", ".join(f"{k} {v}" for k, v in bad.items()) + ".",
            cannot + " Capture again from the same position, or register the images if only geometry differs.",
        )
    return None


def _pair_caveats(f: Facts) -> list[str]:
    environment = f.report.get("environment") or {}
    return [
        f"{c['candidate']}: several capture variables changed, so do not attribute the difference to one."
        for c in environment.get("comparisons", [])
        if c.get("verdict") == "several_variables_changed"
    ]


def _comparable(f: Facts) -> list[str]:
    return [k for k, v in f.verdicts.items() if v["verdict"] == "comparable"]


def _pixel_difference(f: Facts) -> dict[str, Any]:
    if gate := _pair_gate(f, "A per-pixel difference"):
        return gate
    evidence = [i for c in _comparable(f) for i in f.ids(f"{c}:fidelity.")]
    if not evidence:
        return _needs("fidelity_metrics", "No difference metric is usable.", "The difference cannot be quantified.")
    return _out(
        "evidence_available", "The pair was judged comparable.",
        "Quote the difference metrics for " + ", ".join(_comparable(f)) + " as pixel error, not perceived quality.",
        evidence=evidence, caveats=_pair_caveats(f),
    )


_ADDED_EDGES_PCT = 10.0


def _edge_and_spectrum(f: Facts, candidate: str) -> tuple[list[str], list[str], set[str]]:
    """Edge and spectral figures as context: brightness, shadow and fog move them, so they decide nothing alone."""
    evidence, caveats, signals = [], [], set()
    shares = [f"img1:frequency.high_share_pct", f"{candidate}:frequency.high_share_pct"]
    before, after = f.value(shares[0]), f.value(shares[1])
    if before and after is not None:
        evidence += shares
        if abs(after / before - 1.0) > 0.05:
            signals.add("less" if after < before else "more")
    kept, added = f.value(f"{candidate}:edge.retained_pct"), f.value(f"{candidate}:edge.added_pct")
    if kept is not None:
        evidence.append(f"{candidate}:edge.retained_pct")
        if kept < 95.0:
            signals.add("less")
    if added is not None:
        evidence.append(f"{candidate}:edge.added_pct")
        if added > _ADDED_EDGES_PCT:
            caveats.append(f"{candidate}: {added:g}% of its edges are new. Noise, halos, sharpening or a brightness or contrast gain "
                           "add edges; new edges are not recovered detail.")
    return evidence, caveats, signals


def _detail_loss(f: Facts) -> dict[str, Any]:
    """Rests on fine / medium variation per tile. Edge counts, spectral share and blur score all move with
    brightness, shadow or fog, so they are quoted but never decide the direction."""
    if gate := _pair_gate(f, "Loss of detail"):
        return gate
    evidence: list[str] = []
    caveats: list[str] = _pair_caveats(f)
    directions: dict[str, str] = {}
    resampled: list[str] = []
    sentences: list[str] = []
    for c in _comparable(f):
        found = f.value(f"{c}:fidelity.detail_direction")
        context, notes, signals = _edge_and_spectrum(f, c)
        if found is None:
            if len(signals) > 1:
                return _out(
                    "insufficient_evidence", "Only edge and spectral figures are present.",
                    f"{c}: edge and spectral figures disagree, and either can move with light alone. Loss of detail cannot be concluded.",
                    evidence=context, caveats=["Signals disagree inside one image: run the fidelity analyzer again.", *notes],
                )
            continue
        evidence += context
        caveats += notes
        names = ("detail_direction", "fine_structure_ratio", "detail_contrast_ratio", "tiles_lost_pct", "tiles_gained_pct",
                 "tiles_softened_pct", "tiles_faded_out_pct")
        evidence += [i for n in names for i in f.ids(f"{c}:fidelity.{n}")]
        ratio, contrast = f.value(f"{c}:fidelity.fine_structure_ratio"), f.value(f"{c}:fidelity.detail_contrast_ratio")
        lost = f.value(f"{c}:fidelity.tiles_lost_pct") or 0.0
        gained = f.value(f"{c}:fidelity.tiles_gained_pct") or 0.0
        softened = f.value(f"{c}:fidelity.tiles_softened_pct") or 0.0
        faded = f.value(f"{c}:fidelity.tiles_faded_out_pct") or 0.0
        if f.value(f"{c}:registration.applied") and found in ("less", "mixed"):
            caveats.append(f"{c} was resampled by registration, which lowers fine detail by itself.")
            resampled.append(c)
        if f.compressed(c) or f.compressed("img1"):
            caveats.append("Compression changes fine detail by itself.")
        directions[c] = found
        shown = f"fine detail kept with light cancelled out: {ratio:.2f}x" if ratio is not None else "fine detail not readable"
        where = f"{lost:g}% of textured areas lost it, {softened:g}% went soft under the same light"
        if found == "less":
            sentences.append(f"{c}: less fine detail than the reference ({shown}; {where}).")
        elif found == "more":
            sentences.append(f"{c}: more fine variation ({shown}; {gained:g}% of textured areas); noise, halos and aliasing "
                             "do that too, so it is not proof of more real detail.")
        elif found == "mixed":
            sentences.append(f"{c}: some areas lost fine detail and others gained fine variation ({where}, {gained:g}% gained).")
        elif found == "unknown":
            sentences.append(f"{c}: cannot tell whether detail was lost; there is too little texture bright enough to compare. "
                             "Do not report a loss.")
        else:
            sentences.append(f"{c}: no measured change of fine detail ({shown}); small local losses can still exist.")
        if contrast is not None and contrast < 0.85 and found in ("none", "unknown"):
            sentences.append(f"{c}: the same texture looks fainter ({contrast:.2f}x). Darkness, shadow or haze do that; it is not lost detail.")
        if faded >= 20.0:
            caveats.append(f"{c}: {faded:g}% of the textured areas are now too faint to judge.")
    if not evidence:
        return _needs("detail_structure", "Run the fidelity analyzer on a textured pair.", "Loss of detail cannot be concluded.")
    if "less" in directions.values() or "mixed" in directions.values():
        caveats.append(
            "A lower render resolution scaled up, depth of field and strong noise reduction all remove fine detail; "
            "these measurements cannot tell them apart."
        )
    out = _out(
        "evidence_available", "The pair was judged comparable.", " ".join(sentences)
        + (" Part of the change can come from the resampling." if resampled else "") + " Before naming a cause, check the maps.",
        evidence=list(dict.fromkeys(evidence)), caveats=list(dict.fromkeys(caveats)),
    )
    out["direction"] = directions
    return out


def _distribution_change(what: str, names: tuple[str, ...], allowed: str) -> Callable[[Facts], dict[str, Any]]:
    def check(f: Facts) -> dict[str, Any]:
        if len(f.images) < 2:
            return _needs("image_pair", "A comparison needs two images.", f"{what} cannot be concluded.")
        evidence = [i for c in f.images[1:] for n in names for i in f.ids(f"{c}:{n}")]
        if not evidence:
            return _out(
                "blocked", "No change was computed: the analyzer was not run or the two images do not match.",
                f"{what} cannot be concluded. Describe each image on its own.",
            )
        caveats = _pair_caveats(f)
        if any(c.get("same_camera_declared") for c in f.report.get("comparisons", [])):
            caveats.append(
                "Same camera was declared by the caller, not verified: these are whole-frame figures, "
                "and no per-pixel conclusion follows."
            )
        if any(f.compressed(i) for i in f.images):
            caveats.append("Compression changes color and tone by itself.")
        wording = allowed
        if all(abs(f.value(i)) <= _NO_CHANGE.get(i.split(":", 1)[1], 0.0) for i in evidence):
            wording = (
                "No change above this verifier's rules was measured; say so and do not describe one. "
                "Small local changes can still exist."
            )
        return _out("evidence_available", "Distributions of the two images were compared.", wording, evidence=evidence, caveats=caveats)

    return check


def _quality_better(f: Facts) -> dict[str, Any]:
    return _out(
        "not_verifiable", "'Better' depends on the intended look and on human judgement, which VIA does not have.",
        "List the measured differences and ask what the intended result is.",
        missing=("stated_intent", "human_evaluation"),
    )


# -- one image --------------------------------------------------------------------------------------


def _softness(f: Facts) -> dict[str, Any]:
    if not f.images:
        return _needs("static_image", "No image was analyzed.", "Blur cannot be assessed.")
    evidence, caveats, verdicts = [], [], []
    for image in f.images:
        score = f.value(f"{image}:sharpness.blur_score")
        if score is None:
            continue
        entry = f.measurements[f"{image}:sharpness.blur_score"]
        evidence.append(entry["id"])
        caveats += entry["reliability"]["reasons"]
        verdicts.append(_BLUR_INCONCLUSIVE[0] <= score <= _BLUR_INCONCLUSIVE[1])
    if not evidence:
        return _needs("sharpness_metrics", "No usable blur measurement (small image or analyzer not run).", "Blur cannot be assessed.")
    if all(verdicts):
        return _out(
            "blocked", "The blur score is inside the inconclusive band (15 to 22).",
            "Say the result is inconclusive, neither blurred nor sharp.", evidence=evidence,
        )
    return _out(
        "evidence_available", "A blur heuristic was measured.",
        "Report softness as a heuristic reading and check a native crop; intent (depth of field, style) is unknown.",
        evidence=evidence, caveats=list(dict.fromkeys(caveats)),
    )


def _hdr_brightness(f: Facts) -> dict[str, Any]:
    nits = f.named("hdr.peak_nits") + f.named("hdr.solid_peak_nits")
    if nits:
        return _out(
            "evidence_available", "HDR transfer metadata was found and the pixels were decoded.",
            "Report nits as encoded in the file; this is not a measurement of any display.", evidence=nits,
        )
    status = [i for i in f.named("hdr.hdr_status")]
    if not status:
        return _needs("hdr_analysis_of_an_hdr_file", "Run --check-hdr on the original HDR file (image or --video).", "Brightness in nits cannot be stated.")
    states = []
    for evidence_id in status:
        value = f.value(evidence_id)
        states.append("SDR identified" if value == "sdr_only" else "HDR not verifiable")
    return _out(
        "blocked", "No input was verified as HDR: " + ", ".join(dict.fromkeys(states)) + ".",
        "Brightness in nits cannot be stated; only relative luma can.", evidence=status,
    )


def _no_instrument(reason: str, allowed: str, *missing: str) -> Callable[[Facts], dict[str, Any]]:
    return lambda f: _out("not_verifiable", reason, allowed, missing=missing)


def _upscaler(f: Facts) -> dict[str, Any]:
    environment = f.report.get("environment") or {}
    captures = environment.get("captures", [])
    declared = [c["upscaler"] for c in captures if isinstance(c, dict) and c.get("upscaler")]
    return _out(
        "not_verifiable", "Pixels do not identify an upscaler or its mode.",
        "Only repeat what the capture notes declare, as a declaration." if declared else
        "The upscaler cannot be identified; ask for the renderer settings.",
        missing=("renderer_settings",), caveats=[f"Declared, not measured: {d}" for d in declared],
    )


# -- audio ------------------------------------------------------------------------------------------


def _audio_metric(name: str, cannot: str, allowed: str) -> Callable[[Facts], dict[str, Any]]:
    def check(f: Facts) -> dict[str, Any]:
        if "audio_signal" not in f.available():
            return _needs("audio_signal", "No audio was analyzed.", cannot)
        evidence = f.named(name)
        if not evidence:
            return _out("blocked", "The window is too short, silent or in an unsupported layout.", cannot)
        caveats = [
            f"{e.split(':')[0]}: {_REASON_TEXT.get(reason, reason)}."
            for e in evidence if f.measurements[e]["reliability"]["level"] == "reduced"
            for reason in f.measurements[e]["reliability"]["reasons"]
        ]
        return _out("evidence_available", "Measured on the decoded samples.", allowed, evidence=evidence, caveats=caveats)

    return check


def _av_offset(f: Facts) -> dict[str, Any]:
    if f.value("av:events.drift_ms_per_min") is not None:
        return _out(
            "evidence_available", "Visual events and audio onsets pair along a line: the offset changes over time.",
            "State the offset at the start and at the end of the stretch and the rate; no single offset describes the file.",
            evidence=f.ids("av:"),
        )
    if "av_event_match" in f.available():
        return _out(
            "evidence_available", "Visual events and audio onsets pair with one offset.",
            "State the offset between these events; it includes any delay authored into the content.",
            evidence=f.ids("av:"),
        )
    if f.ids("av:streams."):
        return _out(
            "insufficient_evidence", "No single offset could be established from the events.",
            "Only the start offset and duration declared by the file can be reported.",
            missing=("av_event_match",), evidence=f.ids("av:streams."),
        )
    return _needs("av_event_match", "Run --video with --av-sync on material with clear events.", "Synchronization cannot be assessed.")


@dataclass(frozen=True)
class Claim:
    question: str
    check: Callable[[Facts], dict[str, Any]]


CLAIMS: dict[str, Claim] = {
    "ghosting": Claim("Is there ghosting or trailing?", _ghosting),
    "flicker": Claim("Is something flickering?", _flicker),
    "shimmering": Claim("Are edges or textures shimmering?", _shimmering),
    "stutter": Claim("Does the program stutter?", _stutter),
    "frame_rate": Claim("What frame rate does the program run at?", _frame_rate),
    "dropped_frames": Claim("Were frames dropped?", _dropped_frames),
    "pixel_difference": Claim("How different are A and B?", _pixel_difference),
    "detail_loss": Claim("Did B lose detail compared with A?", _detail_loss),
    "color_change": Claim(
        "Did the colors change between A and B?",
        _distribution_change(
            "A color change", ("chroma.palette_distance_e76", "chroma.saturation_delta", "chroma.delta_e76_mean"),
            "Describe how palette, saturation or pixel color moved, with the figures; not why, and not whether it is better.",
        ),
    ),
    "lighting_change": Claim(
        "Did the brightness or contrast change between A and B?",
        _distribution_change(
            "A change of lighting", ("tone.median_delta", "tone.local_contrast_delta", "tone.histogram_distance"),
            "Describe how encoded brightness and contrast moved; exposure, camera view, settings or compression can each do it.",
        ),
    ),
    "quality_better": Claim("Is B better than A?", _quality_better),
    "blur": Claim("Is the image blurred?", _softness),
    "hdr_brightness": Claim("How bright is it in nits?", _hdr_brightness),
    "physical_temperature": Claim(
        "What temperature does the false color show?",
        _no_instrument("RGB values and false color are not thermal measurements.", "No temperature can be stated.", "calibrated_thermal_sensor_data"),
    ),
    "shader_cost": Claim(
        "Are the shaders expensive?",
        _no_instrument("Colors, histograms and edges do not measure GPU work.", "Rendering cost cannot be stated.", "gpu_profiler_capture"),
    ),
    "upscaler": Claim("Which upscaler or frame generation is in use?", _upscaler),
    "audio_clipping": Claim(
        "Is the audio clipped?",
        _audio_metric("clipping.runs", "Clipping cannot be assessed.", "Report runs at full scale; zero runs does not exclude earlier clipping."),
    ),
    "loudness": Claim(
        "How loud is the audio?",
        _audio_metric("loudness.integrated_lkfs", "Loudness cannot be stated.", "State integrated loudness of the analyzed window."),
    ),
    "sound_source": Claim(
        "What made this sound?",
        _no_instrument("A spectrogram does not identify a physical source.", "The source cannot be stated from these measurements.", "listening_and_context"),
    ),
    "av_offset": Claim("Are sound and picture in sync?", _av_offset),
    "av_causality": Claim(
        "Did this visual event cause that sound?",
        _no_instrument("Events close in time are not evidence of cause.", "Only the time relation can be stated.", "knowledge_of_how_the_content_was_made"),
    ),
    "medical_diagnosis": Claim(
        "What is the diagnosis?",
        _no_instrument("VIA is not a medical device.", "No medical conclusion can be given.", "a_qualified_clinician"),
    ),
}


def audit_diagnostics(report: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Whether each diagnosis in the report still stands on usable evidence."""
    facts = Facts(report)
    audit = []
    in_reference = reading.reference_alerts(report or {})
    for diagnosis in (report or {}).get("diagnostics", []):
        cited = [facts.measurements[i] for i in diagnosis.get("evidence", []) if i in facts.measurements]
        levels = {m["reliability"]["level"] for m in cited}
        image = diagnosis["id"].split(":", 1)[0]
        pairwise = any(":fidelity." in m["id"] for m in cited)
        verdict = facts.verdicts.get(image, {}).get("verdict")
        if not cited:
            status, reason = "unsupported", "no measurement is attached"
        elif pairwise and verdict not in (None, "comparable"):
            status, reason = "blocked", f"rests on per-pixel metrics of a {verdict} pair"
        elif levels == {"insufficient"}:
            status, reason = "blocked", "every cited measurement is insufficient"
        elif diagnosis.get("status") in ("unmeasurable", "insufficient_data"):
            status, reason = "blocked", "the analyzer itself marked it unmeasurable"
        elif levels - {"normal"}:
            status, reason = "limited", "some evidence has reduced reliability"
        else:
            status, reason = "stands_on_measurements", "cited measurements are usable; the hypothesis is still a hypothesis"
        entry = {"id": diagnosis["id"], "status": status, "reason": reason}
        if reading.repeats_reference(diagnosis["id"], in_reference):
            entry["also_in_reference"] = True
        audit.append(entry)
    return audit


def verify(report: dict[str, Any] | None, claims: list[str]) -> dict[str, Any]:
    facts = Facts(report)
    available = facts.available()
    results = []
    for name in claims:
        outcome = CLAIMS[name].check(facts)
        outcome["evidence"] = [
            {"id": i, "value": facts.measurements[i]["value"], "reliability": facts.measurements[i]["reliability"]["level"]}
            for i in outcome["evidence"]
            if i in facts.measurements
        ]
        for evidence in outcome["evidence"]:
            if meaning := reading.reading_of(evidence["id"]):
                evidence["reads_as"], evidence["do_not_read_as"] = meaning
        results.append(
            {
                "claim": name, "question": CLAIMS[name].question,
                "reading": reading.STATUS_READING[outcome["status"]], "verdict_allowed": False, **outcome,
            }
        )
    return {
        "answer_contract": reading.contract(report or {}, results),
        "verifier_version": VERIFIER_VERSION,
        "note": "The verifier checks whether usable evidence exists, not whether a claim is true.",
        "available_evidence": available,
        "claims": results,
        "diagnostics_audit": audit_diagnostics(report),
    }


def answer(report: dict[str, Any], claims: list[str] | None) -> dict[str, Any]:
    """The view to answer a person from: contract first, then what was measured and what was not."""
    checked = verify(report, claims or reading.default_claims(report))
    shown = reading.facts(report)
    return {
        "analysis_id": report.get("analysis_id"),
        "answer_contract": checked["answer_contract"],
        "brief": reading.brief(shown, checked["claims"]),
        **({"goals": report["goals"]} if report and report.get("goals") else {}),
        **({"log_video": {"log_sync": report.get("log_sync"), **report["correlations"]}}
           if report and report.get("correlations") else {}),
        "facts": shown,
        "not_measured": reading.not_measured(report),
        "claims": [
            {k: c[k] for k in ("claim", "reading", "verdict_allowed", "reason", "missing_evidence", "direction") if k in c}
            for c in checked["claims"]
        ],
    }
