"""Luminance (nits) and gamut of an HDR video, on frames spread over the whole file, at its own bit depth.

The video path works on 8-bit RGB and never leaves the coded values. Here each sampled frame is decoded as
Y'CbCr at the depth of the file, turned into R'G'B' with the matrix the file declares, then into nits with
the declared curve. Nothing is tone mapped.
"""

from __future__ import annotations

import bisect
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from via.analyzers.hdr import (
    _LUMA_COEFFS, _M_BT2020_TO_SRGB, _M_DISPLAY_P3_TO_SRGB, GAMUT_FLOOR_NITS, GAMUT_MARGIN, REFERENCE_WHITE_NITS, _hlg_eotf_nits,
    _pq_eotf_nits,
)
from via.core import ValidationError

DEFAULT_SAMPLES = 24
_TIMEOUT_S = 120
_CURVES = {"smpte2084": "PQ", "arib-std-b67": "HLG"}
_PRIMARIES = {"bt2020": "BT.2020", "smpte432": "Display-P3", "bt709": "BT.709/sRGB"}
_MATRICES = {"bt2020nc": (0.2627, 0.0593), "bt709": (0.2126, 0.0722)}  # Kr, Kb
_TO_SRGB = {"BT.2020": _M_BT2020_TO_SRGB, "Display-P3": _M_DISPLAY_P3_TO_SRGB}
BLACK_NITS = 0.05
GAMUT_NOISE_PCT = 0.2
# The same SDR clips (white at 203 nits) reached 331 after compression, so less than twice white proves nothing
_SDR_LIKE_NITS = 2.0 * REFERENCE_WHITE_NITS


def _tables() -> np.ndarray:
    return _pq_eotf_nits(np.linspace(0.0, 1.0, 65536)).astype(np.float32)


def to_rgb(planes: np.ndarray, depth: int, matrix: str, full_range: bool) -> np.ndarray:
    """(3, h, w) Y'CbCr code values to R'G'B' in 0..1 (ITU-T H.273)."""
    kr, kb = _MATRICES[matrix]
    top, scale = float((1 << depth) - 1), float(1 << (depth - 8))
    y, cb, cr = (planes[i].astype(np.float32) for i in range(3))
    if full_range:
        y, cb, cr = y / top, (cb - 128 * scale) / top, (cr - 128 * scale) / top
    else:
        y, cb, cr = (y - 16 * scale) / (219 * scale), (cb - 128 * scale) / (224 * scale), (cr - 128 * scale) / (224 * scale)
    r = y + 2 * (1 - kr) * cr
    b = y + 2 * (1 - kb) * cb
    g = (y - kr * r - kb * b) / (1 - kr - kb)
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def frame_figures(nits: np.ndarray, primaries: str) -> dict[str, float]:
    """Figures of one frame of linear RGB in nits."""
    luma = nits @ np.asarray(_LUMA_COEFFS[primaries], np.float32)
    brightest = nits.max(axis=2)
    outside = 0.0
    if primaries in _TO_SRGB:
        srgb = nits @ _TO_SRGB[primaries].T.astype(np.float32)
        outside = 100.0 * float(((luma >= GAMUT_FLOOR_NITS) & (srgb.min(axis=2) < -GAMUT_MARGIN * srgb.max(axis=2))).mean())
    return {
        "max_rgb_nits": float(brightest.max()),
        "p999_rgb_nits": float(np.percentile(brightest, 99.9)),
        "average_rgb_nits": float(brightest.mean()),
        "median_nits": float(np.median(luma)),
        "over_203_pct": 100.0 * float((luma > REFERENCE_WHITE_NITS).mean()),
        "over_1000_pct": 100.0 * float((luma > 1000.0).mean()),
        "black_pct": 100.0 * float((luma < BLACK_NITS).mean()),
        "outside_srgb_pct": outside,
    }


def _declared(path: Path) -> dict[str, Any]:
    """Mastering display, content light level and dynamic metadata, from the stream and its first frame."""
    from via.analyzers.media_probe import _ffprobe, input_url

    out = _ffprobe(["-select_streams", "v:0", "-read_intervals", "%+#1", "-show_frames", "-show_streams", "-of", "json"], input_url(path))
    data = json.loads(out)
    found: dict[str, Any] = {"mastering_max_nits": None, "mastering_min_nits": None, "max_cll": None, "max_fall": None,
                             "dolby_vision": False, "hdr10_plus": False}

    def ratio(text: Any) -> float | None:
        try:
            top, _, bottom = str(text).partition("/")
            return round(float(top) / float(bottom or 1), 5)
        except (ValueError, ZeroDivisionError):
            return None

    for holder in [*(data.get("streams") or []), *(data.get("frames") or [])]:
        for side in holder.get("side_data_list") or []:
            name = str(side.get("side_data_type", "")).lower()
            if "mastering display" in name and "max_luminance" in side:
                found["mastering_max_nits"], found["mastering_min_nits"] = ratio(side["max_luminance"]), ratio(side.get("min_luminance"))
            elif "content light" in name:
                # zero means "unknown" in CTA-861.3
                found["max_cll"], found["max_fall"] = side.get("max_content") or None, side.get("max_average") or None
            elif "dolby vision" in name or "dovi" in name:
                found["dolby_vision"] = True
            elif "2094-40" in name or "hdr10+" in name:
                found["hdr10_plus"] = True
    return found


def _decode(path: Path, info: dict[str, Any], at_s: float) -> np.ndarray | None:
    from via.analyzers.media_probe import INPUT_GUARD, binary, input_url, seek_options

    depth = info["bit_depth"]
    before, after = seek_options(path, at_s)
    name = "yuv444p" if depth == 8 else f"yuv444p{depth}le"
    command = [
        binary("ffmpeg"), "-v", "error", "-nostdin", "-noautorotate", *INPUT_GUARD, *before, "-i", input_url(path), *after,
        "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", "1", "-pix_fmt", name, "-f", "rawvideo", "pipe:1",
    ]
    try:
        raw = subprocess.run(command, capture_output=True, timeout=_TIMEOUT_S, check=False).stdout
    except subprocess.TimeoutExpired:
        return None
    width, height = info["width"], info["height"]
    if abs(info["rotation_applied_deg"]) % 180 == 90:
        width, height = height, width
    kind = np.dtype(np.uint8 if depth == 8 else "<u2")
    if len(raw) != 3 * width * height * kind.itemsize:
        return None
    return np.frombuffer(raw, kind).reshape(3, height, width)


def _refusal(info: dict[str, Any]) -> tuple[str, str] | None:
    curve = info["color_transfer"]
    if curve not in _CURVES:
        if curve in ("bt709", "smpte170m", "iec61966-2-1"):
            return "sdr_only", (
                f"The file declares an SDR curve ({curve}). Nits cannot be read from it, and nothing in it shows what an "
                "HDR screen displayed: a video about HDR, or filmed from an HDR screen, was converted to SDR."
            )
        return "unverifiable", "The file declares no transfer curve, so its values cannot be turned into nits."
    if not str(info["pixel_format"] or "").startswith(("yuv", "p0", "nv")) or info["bit_depth"] not in (8, 10, 12):
        return "unverifiable", f"HDR is declared, but the pixel format {info['pixel_format']} is not supported here."
    if (info["color_space"] or "bt2020nc") not in _MATRICES:
        return "unverifiable", f"HDR is declared, but the color matrix {info['color_space']} is not supported here."
    return None


def _sample_times(duration: float, stamps: list[float], samples: int) -> tuple[list[tuple[float, float]], str | None]:
    """``(time to seek, time to report)`` for each sample, from the real time of every frame.

    A seek returns the first frame at or after the time asked, so a time after the last frame's stamp finds
    nothing. A clip with no more frames than samples is read frame by frame, also at a variable rate.
    Without stamps the samples are only spread over the declared duration.
    """
    spread = [duration * (index + 0.5) / samples for index in range(samples)]
    if not stamps:
        return [(t, t) for t in spread], None

    def seek(index: int) -> float:  # halfway to the frame before: rounding cannot skip the wanted one
        return max(0.0, (stamps[index - 1] + stamps[index]) / 2.0) if index else 0.0

    if len(stamps) <= samples:
        note = f"The clip holds {len(stamps)} frames, fewer than the {samples} samples: each was read once."
        return [(seek(i), t) for i, t in enumerate(stamps)], note if len(stamps) < samples else None
    picked = [min(bisect.bisect_left(stamps, t), len(stamps) - 1) for t in spread]
    return [(seek(i), stamps[i]) for i in picked], None


def _frame_seconds(path: Path, info: dict[str, Any]) -> list[float]:
    """Time of every shown frame, counted from the start of the file like ffmpeg's ``-ss``; [] if any lacks one."""
    from via.analyzers.media_probe import frame_timestamps_ms

    origin = info["container_start_time_s"] or 0.0
    shown = [t / 1000.0 - origin for t in frame_timestamps_ms(path) if t / 1000.0 >= origin - 0.0005]
    return sorted(set(shown))  # a seek cannot tell apart two frames with one stamp


def measure_hdr_video(path: Path, info: dict[str, Any], samples: int = DEFAULT_SAMPLES) -> dict[str, Any]:
    """HDR reading of a video from its ``probe_video`` facts."""
    result: dict[str, Any] = {"hdr_status": "", "status_message": "", "transfer_function": _CURVES.get(info["color_transfer"]),
                              "bit_depth": info["bit_depth"], "color_primaries": _PRIMARIES.get(info["color_primaries"]), "warnings": []}
    refused = _refusal(info)
    if refused:
        result["hdr_status"], result["status_message"] = refused
        return result
    duration = info["duration_s"]
    if not duration or duration <= 0:
        raise ValidationError("video_probe_error", "The file declares no duration, so frames cannot be spread over it.")
    curve, notes = _CURVES[info["color_transfer"]], result["warnings"]
    primaries = result["color_primaries"]
    if primaries is None:
        primaries = result["color_primaries"] = "BT.2020"
        notes.append("Primaries are not declared or not supported: BT.2020 was assumed, so the gamut figure is a guess.")
    if info["color_space"] is None:
        notes.append("The color matrix is not declared: BT.2020 was assumed.")
    if info["bit_depth"] == 8:
        notes.append("HDR in 8 bits: expect visible steps in gradients.")
    if curve == "HLG":
        notes.append("HLG has no fixed nits: these are for the nominal 1000-nit display of BT.2100.")
    declared = result["declared"] = _declared(path)
    table = _tables() if curve == "PQ" else None

    rows, lost = [], 0
    times, note = _sample_times(duration, _frame_seconds(path, info), samples)
    if note:
        notes.append(note)
    for seek_s, at_s in times:
        planes = _decode(path, info, seek_s)
        if planes is None:
            lost += 1
            continue
        rgb = to_rgb(planes, info["bit_depth"], info["color_space"] or "bt2020nc", info["color_range"] == "pc")
        nits = table[(rgb * 65535.0 + 0.5).astype(np.uint16)] if table is not None else _hlg_eotf_nits(rgb, _LUMA_COEFFS[primaries]).astype(np.float32)
        rows.append({"t_s": round(at_s, 3), **{k: round(v, 3) for k, v in frame_figures(nits, primaries).items()}})
    if lost:
        notes.append(f"{lost} of {len(times)} sampled frames could not be decoded.")
    if not rows:
        result.update(hdr_status="unverifiable", status_message="HDR is declared, but no sampled frame could be decoded.")
        return result

    peak, bright = max(rows, key=lambda r: r["max_rgb_nits"]), max(rows, key=lambda r: r["p999_rgb_nits"])
    result.update(
        hdr_status="verified_hdr", status_message=f"{curve} declared and {len(rows)} frames decoded at {info['bit_depth']} bits.",
        sampled_frames=len(rows), frames=rows,
        peak_nits=round(peak["max_rgb_nits"], 1), peak_at_s=peak["t_s"],
        solid_peak_nits=round(bright["p999_rgb_nits"], 1), solid_peak_at_s=bright["t_s"],
        brightest_frame_average_nits=round(max(r["average_rgb_nits"] for r in rows), 1),
        **{name: round(float(np.mean([r[name] for r in rows])), 2) for name in ("over_203_pct", "over_1000_pct", "black_pct", "outside_srgb_pct")},
        typical_nits=round(float(np.median([r["median_nits"] for r in rows])), 2),
        little_headroom=max(r["p999_rgb_nits"] for r in rows) <= _SDR_LIKE_NITS,
    )
    top = declared["mastering_max_nits"]
    if top and result["solid_peak_nits"] > 1.2 * top:
        notes.append(f"Pixels go past the {top:g} nits of the declared mastering display: the metadata may not belong to this content.")
    if result["little_headroom"]:
        notes.append("The brightest areas stay under twice SDR white (203 nits): HDR is declared but little of its range is used in "
                     "the sampled frames. A dark or calm scene does the same.")
    if primaries in _TO_SRGB and result["outside_srgb_pct"] < GAMUT_NOISE_PCT:
        notes.append("Almost no color goes past sRGB: at this level it cannot be told apart from compression.")
    if result["peak_nits"] > 1.5 * result["solid_peak_nits"]:
        notes.append(f"Single pixels reach {result['peak_nits']:g} nits: compression and resizing create such spikes, so quote solid_peak_nits.")
    if declared["max_cll"] and result["solid_peak_nits"] < 0.5 * declared["max_cll"]:
        notes.append(f"The declared MaxCLL is {declared['max_cll']} nits, well above what the sampled frames hold: the peak may be "
                     "between samples, or was lost when the video was reduced or compressed.")
    return result
