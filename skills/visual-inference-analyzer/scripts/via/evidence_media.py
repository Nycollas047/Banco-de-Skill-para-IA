"""Evidence report for video, frame sequences and audio, in the same shape as the image report.

Measurements and their meaning (L1, L2) always; hypotheses and next steps (L3 to L5) only for the few
rules below, each tied to the measurements that raised it.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from via.evidence import SCHEMA_VERSION, _REGISTRY, add_fps_evidence

# metric: (unit, meaning used for L2 or None)
_SEQUENCE = {
    "frame_count": ("frames", None),
    "duplicates.count": ("frames", "Frames nearly identical to the one before; a still scene looks the same."),
    "repeat_scan.count": ("frames", "Repeated frames over the whole stretch the log covers, by the same rule."),
    "duplicates.unique_content_fps": ("frames/s", "New content per second of the recording, not the game frame rate."),
    "motion.flow_median_px": ("analysis px/frame", "Typical on-screen displacement between frames."),
    "motion.camera_static_transitions": ("transitions", None),
    "motion.independent_motion_pct": ("% of tracked points", "Points that do not follow the global motion."),
    "instability.mean_outlier_pct": ("% of pixels", "Pixels unlike both motion-compensated neighbours; cause not identified."),
    "instability.max_outlier_pct": ("% of pixels", None),
    "instability.outliers_on_edges_pct": ("% of outliers", None),
    "instability.static_flicker_mean_pct": ("% of pixels", "Changes that reverse on the next frame while the camera is still."),
    "instability.edge_alternation_pct": ("% of edge pixels", "Edge pixels that change and change back while the camera is still."),
    "instability.flat_alternation_pct": ("% of flat pixels", None),
    "cuts.count": ("cuts", "Hard cuts found by a heuristic."),
    "flashes.max_general_flashes_in_1s": ("flashes", "Most flashes in any one second over a large area; screening only, more than 3 needs a warning."),
    "flashes.max_red_flashes_in_1s": ("flashes", None),
    "ghosting.assessed_frames": ("frames", "Frames where uncovered background allowed the trail test."),
    "ghosting.frames_with_candidate": ("frames", "Frames holding a mixture of an old position and the background."),
    "ghosting.mean_share_pct": ("% of uncovered area", None),
    "ghosting.alpha_median": ("0-1", "Estimated weight of the old position in the mixture."),
    "instability.compensated_edge_alternation_pct": ("% of edge pixels", "Edge changes that reverse after motion compensation; moving objects raise it too."),
    "instability.compensated_flat_alternation_pct": ("% of flat pixels", None),
    "timing.missing_frames_estimated": ("frames", "Frames that would fit inside the long recording gaps."),
    "luminance.mean_series_range_0_255": ("0-255", "Spread of the mean frame brightness over the window."),
    "luminance.step_count": ("steps", "Sudden jumps of mean brightness."),
    "luminance.periodic.period_frames": ("frames", "Dominant rhythm of the mean brightness."),
    "luminance.periodic.hz": ("Hz", None),
    "timing.median_ms": ("ms", "Typical interval between recorded frames."),
    "timing.long_gaps": ("intervals", "Recorded intervals above 1.5 x median; not game stutter."),
}
_AUDIO = {
    "loudness.integrated_lkfs": ("LKFS", "Gated loudness of the window (ITU-R BS.1770)."),
    "clipping.runs": ("runs", "Stretches of samples stuck at full scale."),
    "silence.total_s": ("s", None),
    "onsets.count": ("onsets", None),
    "spectrum.centroid_hz": ("Hz", None),
    "spectrum.rolloff_95_hz": ("Hz", None),
    "spectrum.highest_content_hz": ("Hz", "A low value fits lossy coding, resampling or a quiet source."),
}
_AV = {
    "events.offset_ms": ("ms", "Positive: sound events come after visual events. A time relation, not causality."),
    "events.matched": ("events", None),
    "events.drift_ms_per_min": ("ms/min", "The offset grows or shrinks along the video. A time relation, not causality."),
    "events.offset_first_ms": ("ms", None),
    "events.offset_last_ms": ("ms", None),
    "streams.audio_start_minus_video_start_ms": ("ms", "Start offset declared by the container."),
    "streams.audio_minus_video_duration_ms": ("ms", None),
}
_HDR = {
    "hdr.hdr_status": ("state", None),
    "hdr.sampled_frames": ("frames", None),
    "hdr.solid_peak_nits": ("nits", "Brightest 0.1% of the brightest sampled frame, as encoded; single pixels are left out."),
    "hdr.brightest_frame_average_nits": ("nits", "Average of the brightest sampled frame, as MaxFALL counts it."),
    "hdr.typical_nits": ("nits", "Median brightness of the sampled frames."),
    "hdr.over_203_pct": ("% of pixels", "Area brighter than SDR white (203 nits), mean over the sampled frames."),
    "hdr.black_pct": ("% of pixels", "Area under 0.05 nits, mean over the sampled frames."),
    "hdr.outside_srgb_pct": ("% of pixels", "Colors an sRGB screen cannot show, mean over the sampled frames."),
}
_LOSSLESS_VIDEO = ("ffv1", "png", "rawvideo", "huffyuv", "utvideo", "qtrle")
_COMPRESSION_SENSITIVE = ("hdr.solid_peak", "hdr.outside_srgb", "instability.", "duplicates.", "spectrum.highest_content_hz", "clipping.runs")


_WHY_ABSENT = {
    "loudness.integrated_lkfs": "the window is shorter than a loudness block, silent, or in an unsupported layout",
    "duplicates.unique_content_fps": "there are no frame timestamps",
    "events.offset_ms": "no single offset could be established",
    "streams.audio_start_minus_video_start_ms": "the file does not declare both start times",
}


def _get(source: Any, path: str) -> Any:
    for key in path.split("."):
        source = source.get(key) if isinstance(source, dict) else None
    return source


def _may_be_lossy(media: dict[str, Any]) -> bool:
    """True unless the codec is known to be lossless; an unidentified codec is not assumed lossless."""
    return bool(media) and media.get("lossy_codec") is not False


class _Builder:
    def __init__(self) -> None:
        self.measurements: list[dict[str, Any]] = []
        self.absent: list[dict[str, Any]] = []

    def missing(self, evidence_id: str, because: str) -> None:
        self.absent.append({"id": evidence_id, "value": None, "not_measured_because": because})

    def add(
        self, prefix: str, metric: str, value: Any, unit: str, method: str, region: str, *, lossy: bool,
        missing_is_insufficient: bool = False, doubts: tuple[str, ...] = (),
    ) -> None:
        if value is None and not missing_is_insufficient:
            if metric in _WHY_ABSENT and prefix != "av":
                self.missing(f"{prefix}:{metric}", _WHY_ABSENT[metric])
            return
        reasons = []
        level = "normal"
        if lossy and metric.startswith(_COMPRESSION_SENSITIVE):
            level, reasons = "reduced", ["compression_may_alter_this_metric"]
        if doubts:
            level, reasons = "reduced", reasons + list(doubts)
        if value is None:
            level, reasons = "insufficient", reasons + ["not_measurable"]
        self.measurements.append(
            {
                "id": f"{prefix}:{metric}", "level": "L1", "name": metric, "value": value, "unit": unit,
                "method": method, "region": region, "parameters": {}, "input": prefix,
                "reliability": {"level": level, "reasons": reasons}, "limitations": [], "artifact": None,
            }
        )

    def audio(self, prefix: str, audio: dict[str, Any], media: dict[str, Any]) -> None:
        if audio.get("status") != "ok":
            return
        lossy = _may_be_lossy(media)
        doubts = ("non_finite_samples_replaced",) if media.get("non_finite_samples") else ()
        method = "streaming audio analyzer (references/audio_analysis.md)"
        for metric, (unit, _) in _AUDIO.items():
            self.add(prefix, metric, _get(audio, metric), unit, method, "analyzed window", lossy=lossy, doubts=doubts)
        for index, channel in enumerate(audio["levels"]["channels"], start=1):
            for name in ("peak_dbfs", "true_peak_dbtp", "rms_dbfs", "crest_db"):
                unit = {"crest_db": "dB", "true_peak_dbtp": "dBTP"}.get(name, "dBFS")
                self.add(
                    prefix, f"levels.ch{index}.{name}", channel[name], unit, method, f"channel {index}",
                    lossy=lossy, doubts=doubts,
                )


# rule id, severity, category, metrics that trigger it, hypothesis, alternatives, action, how to verify
_RULES = (
    ("TMP-GHOST", "P2", "temporal", ("seq:ghosting.frames_with_candidate",), lambda v: v >= 2,
     "Possible trail: the old position of moving content remains partly visible.",
     ("Two frames blended by the recorder or editor: a sped-up video or a frame rate conversion leaves the whole object double, "
      "with a weight near 0.5", "Motion blur", "Transparency or particles", "A fading object"),
     "First ask whether the video was sped up, edited or converted; only a direct capture can show ghosting of the game. If temporal anti-aliasing or upscaling is in use, capture the same motion with it off.",
     "Step through the flagged frames and compare with the second capture."),
    ("AUD-CLIP", "P1", "audio", ("audio:clipping.runs",), lambda v: v > 0,
     "Samples sit at full scale, as clipping distortion does.",
     ("Intentional hard limiting", "Lossy decoding overshoot"),
     "Lower the gain before the capture or export and record again.",
     "Compare the runs in the waveform map with what is heard."),
)


def _conclusions(measurements: list[dict[str, Any]]) -> tuple[list, list, list]:
    """L3 to L5 entries for the rules whose measurements are usable."""
    values = {m["id"]: m for m in measurements if m["reliability"]["level"] != "insufficient" and m["value"] is not None}
    inferences, diagnostics, recommendations = [], [], []
    for rule, severity, category, needed, test, hypothesis, alternatives, action, verify in _RULES:
        if not all(i in values for i in needed) or not test(*(values[i]["value"] for i in needed)):
            continue
        prefix = needed[0].split(":", 1)[0]
        inferences.append({"id": f"{prefix}:INF-{rule}", "level": "L3", "statement": hypothesis,
                           "evidence": list(needed), "status": "possible", "heuristic_score": None})
        diagnostics.append({"id": f"{prefix}:{rule}", "level": "L4", "severity": severity, "category": category,
                            "hypothesis": hypothesis, "evidence": list(needed), "alternatives": list(alternatives),
                            "status": "possible", "heuristic_score": None, "applied_limits": ["synthetic_validation_only"]})
        recommendations.append({"diagnosis_id": f"{prefix}:{rule}", "level": "L5", "action": action,
                                "verification": verify, "evidence": list(needed)})
    return inferences, diagnostics, recommendations


def _date(entry: dict[str, Any], clock: str, window: list[float], at_s: list[float] | None, partial: bool = False) -> None:
    entry["time"] = {"clock": clock, "start_s": window[0], "end_s": window[1]}
    if at_s:
        entry["time"]["at_s"] = at_s
        if partial:
            entry["time"]["only_some_listed"] = True


def _audio_moments(audio: dict[str, Any], start: float) -> dict[str, list[float]]:
    """Times of the audio events, moved to the clock of the file the window was cut from."""
    found = {
        "clipping.runs": (audio.get("clipping") or {}).get("first_times_s", []),
        "silence.total_s": [part["start_s"] for part in (audio.get("silence") or {}).get("segments", [])],
        "onsets.count": [onset["t_s"] for onset in (audio.get("onsets") or {}).get("first", [])],
    }
    return {key: [round(start + t, 3) for t in times] for key, times in found.items()}


def _add_times(measurements: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    """Say when each measurement applies. Container facts describe the whole file and stay undated."""
    timeline = payload.get("timeline")
    sounds: dict[str, tuple[list[float], dict[str, Any]]] = {}
    if payload.get("mode") == "audio":
        entries = payload.get("files") or [payload]
        for index, entry in enumerate(entries, start=1):
            if entry.get("window_s"):
                sounds["audio" if len(entries) == 1 else f"audio{index}"] = (entry["window_s"], entry["audio"])
    elif payload.get("audio") and payload.get("audio_window_s"):
        sounds["audio"] = (payload["audio_window_s"], payload["audio"])
    for entry in measurements:
        source, name = entry["input"], entry["name"]
        if name == "repeat_scan.count":
            scan = payload["sequence"]["repeat_scan"]
            _date(entry, "video", [scan["start_s"], scan["end_s"]], None)
            continue
        if name == "hdr.solid_peak_nits":
            entry["time"] = {"clock": "video", "at_s": [payload["hdr"]["solid_peak_at_s"]]}
        elif source in ("seq", "av") and timeline:
            moments = timeline["moments"].get(name) if source == "seq" else None
            _date(entry, timeline["clock"], [timeline["start_s"], timeline["end_s"]], moments, name in timeline["partial"])
        elif source in sounds:
            window, audio = sounds[source]
            _date(entry, "audio", window, _audio_moments(audio, window[0]).get(name))


def build_media_report(payload: dict[str, Any], sources: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Pure function of a ``sequence`` or ``audio`` mode payload and the facts of its files."""
    build = _Builder()
    inputs: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    limitations: list[str] = list(payload.get("warnings", []))
    artifacts = [{"input": payload.get("mode"), "kind": k, "path": v} for k, v in (payload.get("artifacts") or {}).items()]

    if payload.get("mode") == "audio":
        entries = payload.get("files") or [payload]
        for index, entry in enumerate(entries, start=1):
            prefix = "audio" if len(entries) == 1 else f"audio{index}"
            media = entry.get("media") or {}
            inputs.append({"id": prefix, "name": media.get("file"), "kind": "audio", "lossy_compression": _may_be_lossy(media)})
            build.audio(prefix, entry.get("audio") or {}, media)
        comparison = payload.get("comparison")
        if comparison and comparison.get("status") == "ok":
            same = comparison["alignment"]["same_content_supported"]
            comparisons.append(
                {
                    "reference": "audio1", "candidate": "audio2",
                    "comparability": {
                        "verdict": "comparable" if same else "not_matched",
                        "reasons": [f"level envelope correlation {comparison['alignment']['envelope_correlation']}"],
                    },
                }
            )
    else:
        media = payload.get("media") or {}
        source = payload.get("source") or {}
        video = "video" in source or bool(media)
        lossy = video and media.get("codec") not in _LOSSLESS_VIDEO
        prefix = "video" if video else "frames"
        inputs.append(
            {
                "id": prefix, "name": source.get("video") or source.get("frames"),
                "kind": "video" if video else "frame_sequence", "codec": media.get("codec"),
                "lossy_compression": bool(lossy),
            }
        )
        for key in ("codec", "width", "height", "average_fps", "duration_s"):
            build.add("media", key, media.get(key), "see method", "declared by the container (ffprobe)", "file", lossy=False)
        if not video:
            limitations.append("A lossless frame file format does not show that the frames were never lossy compressed.")
        if payload.get("hdr"):
            for metric, (unit, _) in _HDR.items():
                build.add("video", metric, _get(payload, metric), unit, "HDR frames decoded at file depth (references/hdr_video.md)",
                          "frames spread over the file", lossy=bool(lossy))
        sequence = payload.get("sequence") or {}
        limitations.extend(sequence.get("limitations", []))
        if sequence.get("status") == "ok":
            for metric, (unit, _) in _SEQUENCE.items():
                section = _get(sequence, metric.rsplit(".", 1)[0]) if "." in metric else sequence
                build.add(
                    "seq", metric, _get(sequence, metric), unit, "sequence analyzer (references/video_and_temporal.md)",
                    "analyzed window", lossy=bool(lossy),
                    missing_is_insufficient=metric == "instability.static_flicker_mean_pct" and isinstance(section, dict),
                )
        audio_media = payload.get("audio_media") or {}
        if payload.get("audio"):
            inputs.append({"id": "audio", "name": audio_media.get("file"), "kind": "audio", "lossy_compression": _may_be_lossy(audio_media)})
            build.audio("audio", payload["audio"], audio_media)
        sync = payload.get("av_sync")
        if sync:
            limitations.extend(sync.get("limitations", []))
            if _get(sync, "events.offset_ms") is None and sync.get("status") != "drift":
                build.missing("av:events.offset_ms", sync.get("reason") or _WHY_ABSENT["events.offset_ms"])
            streams = sync.get("streams")
            if streams and streams.get("audio_start_minus_video_start_ms") is None:
                build.missing("av:streams.audio_start_minus_video_start_ms", _WHY_ABSENT["streams.audio_start_minus_video_start_ms"])
            if streams and (streams.get("audio_packets") or {}).get("gaps_over_5ms", 0) is None:
                build.missing("av:streams.audio_packets.gaps_over_5ms", "audio packets carry no duration")
            for metric, (unit, _) in _AV.items():
                if metric == "events.matched" and sync.get("status") not in ("ok", "drift"):
                    continue
                if metric.startswith("events.") and metric != "events.matched" and _get(sync, metric) is None:
                    continue
                build.add("av", metric, _get(sync, metric), unit, "audio-video relation (references/audio_analysis.md)", "analyzed window", lossy=False)

    _add_times(build.measurements, payload)
    meanings = {**_HDR, **_SEQUENCE, **_AUDIO, **_AV}
    interpretations = [
        {"id": f"L2-{m['id']}", "level": "L2", "statement": meanings[m["name"]][1], "evidence": [m["id"]]}
        for m in build.measurements
        if m["name"] in meanings and meanings[m["name"]][1] and m["reliability"]["level"] != "insufficient"
    ]
    for entry in inputs:
        digest = (sources or {}).get(entry["id"], {}).get("sha256")
        if digest:
            entry["sha256"] = digest
    inferences, diagnostics, recommendations = _conclusions(build.measurements)
    # A log given with the video is measured by the same code as a log alone, on its own clock.
    logged: dict[str, dict[str, Any]] = {}
    extra: dict[str, Any] = {
        "input": inputs, "artifacts": artifacts, "diagnostics": diagnostics, "recommendations": recommendations,
        "unresolved_evidence": [],
    }
    add_fps_evidence(extra, logged, limitations, payload, sources)
    interpretations += [
        {"id": f"L2-{m['id']}", "level": "L2", "statement": _REGISTRY[m["name"]][2], "evidence": [m["id"]]}
        for m in logged.values()
        if _REGISTRY.get(m["name"], (None, None, None))[2] and m["reliability"]["level"] != "insufficient"
    ]
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": "",
        "generator": {"version": payload.get("version"), "algorithms": {"sequence": 1, "audio": 1, "av_sync": 1, "evidence": 1}},
        "input": inputs,
        "measurements": build.measurements + list(logged.values()),
        "interpretations": interpretations,
        "inferences": inferences,
        "diagnostics": diagnostics,
        "recommendations": recommendations,
        "comparisons": comparisons,
        "limitations": list(dict.fromkeys(limitations)),
        "artifacts": artifacts,
        "unresolved_evidence": extra["unresolved_evidence"],
        "not_measured": build.absent,
        "confidence": {
            "value": None, "type": "heuristic",
            "explanation": "Rule-based limits only. Sequence and audio measurements were not validated on real captures.",
        },
        **({"coverage": payload["coverage"]} if payload.get("coverage") else {}),
        **{key: payload[key] for key in ("log_sync", "correlations") if key in payload},
        "data_status": "ok" if any(m["input"] != "media" for m in build.measurements) else "insufficient_data",
    }
    known = {m["id"] for m in report["measurements"]}
    cited = [i for entry in (payload.get("correlations") or {}).get("events", []) for i in entry["evidence"]]
    report["unresolved_evidence"] = sorted(set(report["unresolved_evidence"]) | (set(cited) - known))
    seed = json.dumps(
        [payload.get("version"), [(i["id"], i["name"], i.get("sha256")) for i in inputs], [(m["id"], m["value"]) for m in report["measurements"]]]
        + ([payload["log_sync"]] if "log_sync" in payload else []),
        sort_keys=True, default=str,
    )
    report["analysis_id"] = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16]
    return report
