"""FPS and frametime CSV log verifier (PresentMon, CapFrameX, MangoHud, and generic CSVs)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

# Normalized (lowercase, stripped of whitespace/punctuation) column names
# Preferred frametime columns in millisecond units
_FRAMETIME_MS_COLS: tuple[str, ...] = (
    "msbetweenpresents",
    "frametime",
    "frametimems",
    "ms",
    "dtms",
    "framems",
    "msbetweendisplaychange",
)

# Frametime columns explicitly in seconds (converted via * 1000.0)
_FRAMETIME_S_COLS: tuple[str, ...] = (
    "frametimes",
    "dts",
    "frametimesec",
)

# Fallback FPS columns (converted via 1000.0 / fps)
_FPS_COLS: tuple[str, ...] = (
    "fps",
    "framerate",
    "framespersecond",
    "instantfps",
)

# Format-identifying signature columns (normalized)
_PRESENTMON_SIGS = frozenset(
    {
        "swapchainaddress",
        "presentflags",
        "presentmode",
        "msinpresentapi",
        "presentruntime",
        "cpustarttime",
        "msuntilrendercomplete",
        "msuntildisplayed",
        "allowstearing",
    }
)
_CAPFRAMEX_SIGS = frozenset(
    {
        "appname",
        "gpuload",
        "cpuload",
        "gpubusy",
        "displaytime",
        "reprojection",
        "wasdisplayed",
    }
)
_MANGOHUD_SIGS = frozenset(
    {
        "cpuload",
        "gpuload",
        "cputemp",
        "gputemp",
        "gpucoreclock",
        "gpumemclock",
        "vram",
        "elapsed",
        "frametime",
    }
)

# Standard video/YouTube container frame rates (fps)
_VIDEO_CADENCES_FPS: tuple[float, ...] = (
    23.976,
    24.0,
    25.0,
    29.97,
    30.0,
    50.0,
    59.94,
    60.0,
)

_VIDEO_HINT_TOKENS: tuple[str, ...] = (
    "video",
    "youtube",
    "yt",
    "recording",
    "screen_recording",
    "stream",
    "twitch",
    "obs",
    "ffmpeg",
    "mp4",
    "mkv",
    "webm",
    "mov",
    "container",
)


def _safe_float(val: float, ndigits: int = 3) -> float | None:
    """Return a JSON-safe rounded Python float or None if non-finite."""
    if not math.isfinite(val):
        return None
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _norm_col(name: str) -> str:
    """Normalize header name by stripping BOM, whitespace, units symbols, and punctuation."""
    s = name.lstrip("\ufeff").strip().lower()
    return re.sub(r"[^a-z0-9]+", "", s)


def _unmeasurable_result(
    *,
    status: str,
    error: str,
    detected_format: str = "unknown",
    warnings_list: list[str] | None = None,
    dropped_invalid_rows: int = 0,
) -> dict[str, Any]:
    """Build a structured, JSON-safe unmeasurable/error result without crashing."""
    return {
        "status": status,
        "measurable": False,
        "detected_format": detected_format,
        "value_column": None,
        "derived_from_fps": False,
        "sample_count": 0,
        "dropped_invalid_rows": int(dropped_invalid_rows),
        "duration_s": None,
        "avg_fps": None,
        "median_fps": None,
        "avg_frametime_ms": None,
        "median_frametime_ms": None,
        "fps_1_pct_low": None,
        "fps_0_1_pct_low": None,
        "fps_1_pct_low_mean_worst": None,
        "fps_0_1_pct_low_mean_worst": None,
        "frametime_p99_ms": None,
        "frametime_p999_ms": None,
        "stutter_count": None,
        "stutter_pct": None,
        "stutter_threshold_ms": None,
        "min_frametime_ms": None,
        "max_frametime_ms": None,
        "frame_pacing_cv": None,
        "warnings": list(warnings_list or []),
        "error": error,
    }


def _read_lines_safe(path: Path) -> tuple[list[str] | None, str | None]:
    """Read text lines with UTF-8-SIG (BOM) primary and latin-1 fallback."""
    if not path.exists():
        return None, f"CSV file not found: {path}"
    if not path.is_file():
        return None, f"Path is not a regular file: {path}"
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, f"Failed to read file: {exc}"

    if not raw or not raw.strip():
        return None, "CSV file is empty."

    # Guard against accidental binary inputs (NUL bytes)
    if b"\x00" in raw[:4096]:
        return None, "File appears to be binary rather than a text CSV log."

    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1", errors="replace").lstrip("\ufeff")

    return text.splitlines(), None


def _is_comment_line(line: str) -> bool:
    s = line.strip()
    return not s or s.startswith("#") or s.startswith("//")


def _select_value_column(
    headers: list[str],
) -> tuple[int | None, str | None, str]:
    """Return (col_index, raw_col_name, mode) where mode is 'ms', 's', 'fps', or 'none'."""
    normed = [_norm_col(h) for h in headers]

    # Prefer exact frametime (ms) columns first
    for target in _FRAMETIME_MS_COLS:
        for i, nh in enumerate(normed):
            if nh == target:
                return i, headers[i].strip(), "ms"

    # Secondary substring match for variations like "frametime_in_ms" or "frame_time_ms"
    for i, nh in enumerate(normed):
        if ("frametime" in nh or "msbetweenpresents" in nh) and not nh.endswith("sec"):
            return i, headers[i].strip(), "ms"

    # Explicit seconds frametime columns
    for target in _FRAMETIME_S_COLS:
        for i, nh in enumerate(normed):
            if nh == target:
                return i, headers[i].strip(), "s"

    # Fallback: FPS column
    for target in _FPS_COLS:
        for i, nh in enumerate(normed):
            if nh == target:
                return i, headers[i].strip(), "fps"

    return None, None, "none"


def _detect_header_and_delimiter(
    lines: list[str],
) -> tuple[int, str, list[str], int, str, str, list[str]]:
    """Scan initial lines to locate the data header row, delimiter, and value column.

    Automatically skips BOM, blank lines, `#`/`//` comments, and MangoHud's top metadata lines
    (e.g., `os,cpu,gpu,ram,kernel,...` + values row).
    """
    preamble_lines: list[str] = []
    max_scan = min(len(lines), 60)

    for idx in range(max_scan):
        line = lines[idx]
        if _is_comment_line(line):
            if line.strip():
                preamble_lines.append(line.strip())
            continue

        # Try candidate delimiters in order: comma, semicolon, tab
        best: tuple[int, str, list[str], int, str, str] | None = None
        for delim in (",", ";", "\t"):
            if delim not in line and len(lines) > idx + 1 and delim not in lines[idx + 1]:
                # Still allow single-column CSV if comma is tried
                if delim != ",":
                    continue
            try:
                parsed = next(csv.reader([line], delimiter=delim))
            except csv.Error:
                continue
            if not parsed:
                continue
            col_idx, col_name, mode = _select_value_column(parsed)
            if col_idx is not None and col_name is not None:
                # Prefer frametime over fps, and more parsed columns on tie
                mode_rank = 2 if mode in ("ms", "s") else 1
                cand = (mode_rank, len(parsed), delim, parsed, col_idx, col_name, mode)
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = (cand[0], cand[1], cand[2], cand[3], cand[4], cand[5])
                    best_mode = cand[6]

        if best is not None:
            return idx, best[2], best[3], best[4], best[5], best_mode, preamble_lines

        # Record non-header preamble (e.g. MangoHud os,cpu,gpu metadata lines)
        preamble_lines.append(line.strip())

    return -1, ",", [], -1, "", "none", preamble_lines


def _classify_format(
    headers: list[str],
    preamble_lines: list[str],
    source_hint: str,
) -> str:
    """Classify log format: presentmon, capframex, mangohud, or generic."""
    hint = source_hint.strip().lower()
    preamble_blob = "\n".join(preamble_lines).lower()
    norm_set = {_norm_col(h) for h in headers}

    if "capframex" in preamble_blob or hint == "capframex":
        return "capframex"

    # MangoHud signature: metadata header (os,cpu,gpu) or MangoHud columns + frametime/fps
    has_mangohud_meta = any(
        ("os" in p.lower() and "cpu" in p.lower() and "gpu" in p.lower()) for p in preamble_lines
    )
    if has_mangohud_meta or hint == "mangohud":
        return "mangohud"
    if (
        "frametime" in norm_set
        and "fps" in norm_set
        and len(norm_set & _MANGOHUD_SIGS) >= 3
        and not (norm_set & _PRESENTMON_SIGS)
    ):
        return "mangohud"

    # PresentMon signature
    if (norm_set & _PRESENTMON_SIGS) or hint == "presentmon":
        # CapFrameX also embeds PresentMon columns sometimes, differentiate if CapFrameX-specific markers present
        if "capframex" in preamble_blob:
            return "capframex"
        return "presentmon"

    # CapFrameX standalone exports (often MsBetweenPresents / Frametime + TimeInSeconds + GpuLoad)
    if (
        ("msbetweenpresents" in norm_set or "frametime" in norm_set)
        and (norm_set & _CAPFRAMEX_SIGS)
    ):
        return "capframex"
    if "msbetweenpresents" in norm_set:
        return "presentmon"

    return "generic"


def _parse_positive_float(raw_val: str, delimiter: str) -> float | None:
    """Parse a positive finite float, tolerating European decimal commas on `;`-delimited files."""
    s = raw_val.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        if delimiter == ";" and "," in s and "." not in s:
            try:
                v = float(s.replace(",", "."))
            except ValueError:
                return None
        else:
            return None
    if not math.isfinite(v) or v <= 0.0:
        return None
    return v


_RECORDING_WARNINGS = (
    ("Source hint indicates a video", "declared_video_source"),
    ("Constant container-like frame cadence", "constant_video_like_cadence"),
    ("Near-zero frametime variance", "constant_video_like_cadence"),
)


def recording_cadence(warnings: list[str]) -> str | None:
    """Why this log may hold the cadence of a recording instead of frames a program rendered."""
    return next((kind for prefix, kind in _RECORDING_WARNINGS if any(w.startswith(prefix) for w in warnings)), None)


def _hint_suggests_video(source_hint: str) -> bool:
    low = source_hint.strip().lower()
    return any(tok in low for tok in _VIDEO_HINT_TOKENS)


def analyze_fps_csv(
    csv_path: str | Path,
    *,
    source_hint: str = "auto",
    samples: list[float] | None = None,
) -> dict[str, Any]:
    """Auto-detect and analyze frametime/FPS CSV logs from PresentMon, CapFrameX, MangoHud, or generic CSVs.

    Never raises on empty, missing, or malformed CSV inputs; returns a structured JSON-safe dictionary
    with ``status`` (``"ok"``, ``"unmeasurable"``, or ``"error"``) and explicit ``warnings``.
    """
    warnings_list: list[str] = []
    video_hint = _hint_suggests_video(source_hint)
    if video_hint:
        warnings_list.append(
            "Source hint indicates a video/YouTube recording: video container FPS does not measure "
            "true game rendering FPS or frame pacing (CFR encoding/resampling, 30/60fps caps, and "
            "frame duplication/dropping obscure real render frametimes)."
        )

    path = Path(csv_path)
    lines, read_err = _read_lines_safe(path)
    if read_err is not None or lines is None:
        return _unmeasurable_result(
            status="error",
            error=read_err or "Unable to read CSV file.",
            warnings_list=warnings_list,
        )

    header_idx, delim, headers, col_idx, col_name, mode, preamble = _detect_header_and_delimiter(lines)
    if header_idx < 0 or col_idx < 0 or mode == "none":
        return _unmeasurable_result(
            status="unmeasurable",
            error=(
                "No recognized frametime or FPS column found in CSV headers "
                "(expected e.g. MsBetweenPresents, FrameTime, Frametime, frametime_ms, dt_ms, or fps)."
            ),
            warnings_list=warnings_list,
        )

    detected_format = _classify_format(headers, preamble, source_hint)
    derived_from_fps = mode == "fps"
    if derived_from_fps:
        warnings_list.append(
            f"No per-frame frametime column found; derived frametimes as 1000 / {col_name}. "
            "FPS columns are often window-averaged and may underreport micro-stutters and 1%/0.1% lows."
        )

    frametimes: list[float] = []
    dropped_invalid = 0

    data_lines = [ln for ln in lines[header_idx + 1 :] if not _is_comment_line(ln)]
    reader = csv.reader(data_lines, delimiter=delim)
    for row in reader:
        if not row:
            continue
        if col_idx >= len(row):
            dropped_invalid += 1
            continue
        val = _parse_positive_float(row[col_idx], delim)
        if val is None:
            dropped_invalid += 1
            continue
        if mode == "ms":
            ft_ms = val
        elif mode == "s":
            ft_ms = val * 1000.0
        else:
            ft_ms = 1000.0 / val
        if math.isfinite(ft_ms) and ft_ms > 0.0:
            frametimes.append(ft_ms)
        else:
            dropped_invalid += 1

    if not frametimes:
        return _unmeasurable_result(
            status="unmeasurable",
            error=f"Found column '{col_name}' ({detected_format}), but no valid positive numeric samples.",
            detected_format=detected_format,
            warnings_list=warnings_list,
            dropped_invalid_rows=dropped_invalid,
        )

    if samples is not None:
        samples.extend(frametimes)
    ft = np.asarray(frametimes, dtype=np.float64)
    n = int(ft.size)
    duration_s = float(ft.sum() / 1000.0)
    mean_ft = float(ft.mean())
    med_ft = float(np.median(ft))
    min_ft = float(ft.min())
    max_ft = float(ft.max())
    std_ft = float(ft.std(ddof=0))
    cv = (std_ft / mean_ft) if mean_ft > 0.0 else 0.0

    p99_ft = float(np.percentile(ft, 99.0))
    p999_ft = float(np.percentile(ft, 99.9))

    avg_fps = 1000.0 / mean_ft
    median_fps = 1000.0 / med_ft
    fps_1_pct_low = 1000.0 / p99_ft
    fps_0_1_pct_low = 1000.0 / p999_ft
    # Second common definition: average of the slowest 1% / 0.1% frames (at least one frame).
    # The percentile form above can miss hitches that are exactly at or below that fraction.
    slowest = np.sort(ft)[::-1]
    low_mean_1 = 1000.0 / float(slowest[: max(1, n // 100)].mean())
    low_mean_01 = 1000.0 / float(slowest[: max(1, n // 1000)].mean())

    # Stutter detection: frames exceeding max(1.95 * median, median + 10 ms)
    # Catches both 2x VSync frame drops (e.g. 33.3ms at 60fps) and large hitches at high FPS.
    stutter_threshold_ms = max(1.95 * med_ft, med_ft + 10.0)
    stutter_count = int(np.sum(ft > stutter_threshold_ms))
    stutter_pct = 100.0 * float(stutter_count) / float(n)

    if dropped_invalid > 0:
        warnings_list.append(
            f"Skipped {dropped_invalid} malformed, non-finite, or non-positive data row(s)."
        )

    if n < 1000:
        warnings_list.append(
            f"Low sample count ({n} frames): 0.1% low FPS (99.9th percentile frametime) has limited "
            "statistical stability below 1,000 frames."
        )

    # Detect constant container-like cadence (e.g. YouTube/video CFR timestamps)
    if n >= 10 and cv < 0.002:
        matched_cadence = next(
            (rate for rate in _VIDEO_CADENCES_FPS if abs(avg_fps - rate) <= 0.15),
            None,
        )
        if matched_cadence is not None and not video_hint:
            warnings_list.append(
                f"Constant container-like frame cadence detected (~{avg_fps:.2f} FPS, CV={cv:.5f}, "
                f"matching {matched_cadence} FPS video cadence). Warning: YouTube/video container FPS "
                "is not real game FPS and hides true render stutters/pacing."
            )
        elif cv < 0.0005 and not video_hint:
            warnings_list.append(
                f"Near-zero frametime variance detected (CV={cv:.5f} at {avg_fps:.2f} FPS): "
                "input appears to be a synthetic or fixed-cadence container stream rather than live "
                "GPU frame pacing (YouTube/video FPS is not game FPS)."
            )

    return {
        "status": "ok",
        "measurable": True,
        "detected_format": detected_format,
        "value_column": col_name,
        "derived_from_fps": derived_from_fps,
        "sample_count": n,
        "dropped_invalid_rows": int(dropped_invalid),
        "duration_s": _safe_float(duration_s, ndigits=4),
        "avg_fps": _safe_float(avg_fps, ndigits=2),
        "median_fps": _safe_float(median_fps, ndigits=2),
        "avg_frametime_ms": _safe_float(mean_ft, ndigits=3),
        "median_frametime_ms": _safe_float(med_ft, ndigits=3),
        "fps_1_pct_low": _safe_float(fps_1_pct_low, ndigits=2),
        "fps_0_1_pct_low": _safe_float(fps_0_1_pct_low, ndigits=2),
        "fps_1_pct_low_mean_worst": _safe_float(low_mean_1, ndigits=2),
        "fps_0_1_pct_low_mean_worst": _safe_float(low_mean_01, ndigits=2),
        "frametime_p99_ms": _safe_float(p99_ft, ndigits=3),
        "frametime_p999_ms": _safe_float(p999_ft, ndigits=3),
        "stutter_count": stutter_count,
        "stutter_pct": _safe_float(stutter_pct, ndigits=2),
        "stutter_threshold_ms": _safe_float(stutter_threshold_ms, ndigits=3),
        "min_frametime_ms": _safe_float(min_ft, ndigits=3),
        "max_frametime_ms": _safe_float(max_ft, ndigits=3),
        "frame_pacing_cv": _safe_float(cv, ndigits=5),
        "warnings": warnings_list,
        "error": None,
    }
