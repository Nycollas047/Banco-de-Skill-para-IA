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

# Unit written in a frametime header ("Frametime (s)", "frametime_us"), as a factor to milliseconds.
_UNIT_TO_MS: dict[str, float] = {
    "ms": 1.0, "milliseconds": 1.0,
    "s": 1000.0, "sec": 1000.0, "secs": 1000.0, "seconds": 1000.0,
    "us": 0.001, "usec": 0.001, "\u00b5s": 0.001, "\u03bcs": 0.001, "microseconds": 0.001,
    "ns": 1e-6, "nanoseconds": 1e-6,
}
_UNIT_RE = re.compile(r"[\s_\-(\[/]+([a-z\u00b5\u03bc]+)[\s)\]]*$")
_UNIT_NAMES = {1.0: "milliseconds", 1000.0: "seconds", 0.001: "microseconds", 1e-6: "nanoseconds"}

# A median frame time outside this range (5000 FPS down to 1 FPS) means the unit was read wrong.
_PLAUSIBLE_MEDIAN_MS = (0.2, 1000.0)

# Columns that say which program and which swap chain presented each frame
_PROGRAM_COLS = ("application", "processname", "appname")
_PID_COLS = ("processid", "pid")
_SWAPCHAIN_COLS = ("swapchainaddress", "swapchain")

# FrameType values PresentMon writes for frames a generator created (PresentMon/CsvOutput.cpp). It has no value
# for NVIDIA DLSS frame generation, so their absence does not show that generation was off.
_GENERATED_TYPES = {"intelxessfg": "Intel XeSS-FG", "amdafmf": "AMD AFMF", "amdfsrfg": "AMD FSR-FG"}
_FRAME_TYPE_COLS = ("frametype",)
# Interval from one application frame to the next (0 or NA on a generated row)
_APPLICATION_COLS = ("msbetweenappstart", "frametime")
# Time each displayed frame stayed on screen or came after the previous one
_DISPLAY_COLS = ("msbetweendisplaychange", "displayedtime")
# Columns that date each frame; the unit is read from the data
_TIME_COLS = (
    "timeinseconds", "cpustarttimeinseconds", "cpustarttime", "cpustarttimeinms", "timeinms", "timeinqpc",
    "cpustartqpctime", "cpustartqpctimeinms", "timestampms", "elapsed", "times", "time",
)
_SECONDS_PER_UNIT = (1.0, 1e-3, 1e-6, 1e-7, 1e-9)
_LISTED_EVENTS = 20
# One row per frame: the time between rows is the frame time. Far from it, the log holds samples.
_ROW_PER_FRAME = (0.67, 1.5)

# Standard video/YouTube container frame rates (fps)
_REFRESH_RATES_HZ = (30, 40, 45, 48, 50, 60, 72, 75, 90, 100, 120, 144, 165, 180, 240, 360)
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


# Uneven pacing: each frame time against the average of the frames just before it. An even window makes a two-beat
# alternation average out exactly. The moving-average idea is the one AMD documents for FSR frame pacing
# (references/video_and_temporal.md); the thresholds are VIA's own.
_PACING_WINDOW = 10
_PACING_REL = 0.25
_PACING_MIN_MS = 2.0


def _pacing(ft: np.ndarray) -> dict[str, float | None]:
    """How much neighbouring frame times differ, which the average and the standard deviation do not show."""
    if ft.size <= _PACING_WINDOW:
        return {"frame_delta_p95_ms": None, "frame_delta_p99_ms": None, "uneven_pacing_pct": None}
    delta = np.abs(np.diff(ft))
    total = np.concatenate([[0.0], np.cumsum(ft)])
    recent = (total[_PACING_WINDOW:-1] - total[:-_PACING_WINDOW - 1]) / _PACING_WINDOW
    uneven = np.abs(ft[_PACING_WINDOW:] - recent) > np.maximum(_PACING_REL * recent, _PACING_MIN_MS)
    return {
        "frame_delta_p95_ms": _safe_float(float(np.percentile(delta, 95.0)), ndigits=3),
        "frame_delta_p99_ms": _safe_float(float(np.percentile(delta, 99.0)), ndigits=3),
        "uneven_pacing_pct": _safe_float(100.0 * float(uneven.mean()), ndigits=2),
    }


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
        "frametime_p95_ms": None,
        "frametime_p99_ms": None,
        "frametime_p999_ms": None,
        "stutter_count": None,
        "stutter_pct": None,
        "stutter_threshold_ms": None,
        "min_frametime_ms": None,
        "max_frametime_ms": None,
        "frame_pacing_cv": None,
        "frame_delta_p95_ms": None,
        "frame_delta_p99_ms": None,
        "uneven_pacing_pct": None,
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

    # A byte order mark says UTF-16 (PowerShell redirection writes it); its NUL bytes are not a binary file.
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw.decode("utf-16").splitlines(), None
        except UnicodeDecodeError:
            return None, "The log starts like UTF-16 text but cannot be decoded."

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


def _declared_unit(header: str) -> float | None:
    """Factor to milliseconds when the header itself names the unit, else None."""
    low = header.strip().lower()
    match = _UNIT_RE.search(low)
    if match and match.group(1) in _UNIT_TO_MS:
        return _UNIT_TO_MS[match.group(1)]
    return 1.0 if _norm_col(header).startswith("msbetween") else None


def _unit_from_fps(pairs: list[tuple[float, float]]) -> float | None:
    """Factor to milliseconds that makes the frame times agree with the fps column of the same log."""
    if not pairs:
        return None
    product = float(np.median([fps * value for fps, value in pairs]))  # 1000 when value is in ms
    for factor in _UNIT_NAMES:
        if 0.5 <= product * factor / 1000.0 <= 2.0:
            return factor
    return None


def _column(headers: list[str], names: tuple[str, ...]) -> int | None:
    normed = [_norm_col(h) for h in headers]
    return next((normed.index(name) for name in names if name in normed), None)


def _runs(keys: list[Any]) -> int:
    return sum(1 for i, key in enumerate(keys) if i == 0 or key != keys[i - 1])


def _number_or_nan(row: list[str], index: int | None, delimiter: str) -> float:
    """Any finite number, zero included; NaN when the cell is absent or not a number."""
    if index is None or index >= len(row):
        return math.nan
    text = row[index].strip()
    if delimiter == ";" and "," in text and "." not in text:
        text = text.replace(",", ".")
    try:
        value = float(text)
    except ValueError:
        return math.nan
    return value if math.isfinite(value) else math.nan


def _frame_times(stamps: list[float], frametimes: np.ndarray, column: str | None) -> tuple[np.ndarray, str]:
    """Seconds from the first frame, from the time column when it agrees with the frame times."""
    if column is not None and len(stamps) > 2:
        times = np.asarray(stamps, dtype=np.float64)
        steps = np.diff(times)
        if np.isfinite(times).all() and (steps >= 0).all() and (steps > 0).any():
            seconds_per_unit = float(np.median(frametimes)) / 1000.0 / float(np.median(steps[steps > 0]))
            for factor in _SECONDS_PER_UNIT:
                if 0.5 <= seconds_per_unit / factor <= 2.0:
                    return (times - times[0]) * factor, column
    return np.cumsum(frametimes / 1000.0) - frametimes[0] / 1000.0, "sum of frame times"


def _is_summary(headers: list[str]) -> bool:
    """MangoHud also writes ``<log>_summary.csv``: one row of averages, not frames."""
    names = {_norm_col(h) for h in headers}
    return "averageframetime" in names or {"averagefps", "1minfps"} <= names


def _sampled_every_ms(stamps: list[float], frametimes: np.ndarray, column: str | None) -> float | None:
    """Milliseconds between rows when a MangoHud log (``elapsed`` in ns) was not written on every frame."""
    if column is None or _norm_col(column) != "elapsed" or len(stamps) < 10:
        return None
    steps = np.diff(np.asarray(stamps, dtype=np.float64)) * 1e-6
    if not np.isfinite(steps).all() or (steps < 0).any():
        return None
    step, median = float(np.median(steps)), float(np.median(frametimes))
    return step if step >= 1.0 and not _ROW_PER_FRAME[0] <= step / median <= _ROW_PER_FRAME[1] else None


def _describe_streams(rows: list[tuple]) -> str:
    groups: dict[tuple[str, str, str], list[float]] = {}
    for app, pid, chain, ft_ms, *_ in rows:
        groups.setdefault((app, pid, chain), []).append(ft_ms)
    parts = []
    for (app, pid, chain), values in sorted(groups.items(), key=lambda item: -len(item[1]))[:6]:
        ids = ", ".join(x for x in (f"PID {pid}" if pid else "", f"swap chain {chain}" if chain else "") if x)
        known = [v for v in values if math.isfinite(v) and v > 0]
        rate = f", ~{1000.0 / float(np.mean(known)):.0f} FPS" if known else ""
        parts.append(f"{app or 'unnamed'} ({ids}: {len(values)} frames{rate})")
    return "; ".join(parts)


def _one_stream(rows: list[tuple], process: str | None) -> tuple[list[tuple], str | None, str | None]:
    """Keep the frames of one program. Returns (rows, warning, error)."""
    total = len(rows)
    note = None
    if process is not None:
        wanted = process.strip().lower()
        chosen = [row for row in rows if wanted in (row[0].lower(), row[1].lower(), row[2].lower())]
        if not chosen:
            found = _describe_streams(rows) if any(any(row[:3]) for row in rows) else "no program columns"
            return [], None, f"--fps-process {process!r} matches no row. This log has: {found}."
        if len(chosen) < total:
            note = f"Used {len(chosen)} of {total} frames (--fps-process {process})."
        rows = chosen
    programs = {row[0].lower() or row[1] for row in rows}
    streams = [(row[1], row[2].lower()) for row in rows]
    if len(programs) > 1 or _runs(streams) > len(set(streams)):
        return [], None, (
            "The log mixes frames from more than one program or swap chain, so one FPS figure would be wrong. "
            f"Found: {_describe_streams(rows)}. Choose one with --fps-process <name, PID or swap chain>."
        )
    if len(set(streams)) > 1:
        chains = (
            f"The program used {len(set(streams))} swap chains or process ids one after another "
            "(restart, resolution or window change); they are counted together."
        )
        note = f"{note} {chains}" if note else chains
    return rows, note, None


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


def _is_zero(text: str, delim: str) -> bool:
    try:
        return float(text.strip().replace(",", ".") if delim != "," else text) == 0.0
    except ValueError:
        return False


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
    process: str | None = None,
    timeline: dict[str, Any] | None = None,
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
    if header_idx >= 0 and _is_summary(headers):
        return _unmeasurable_result(
            status="unmeasurable",
            error=(
                "This is a summary file (one row of averages), not a frametime log. Use the .csv of the same run "
                "without '_summary' in its name."
            ),
            warnings_list=warnings_list,
        )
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
    dropped_invalid = 0
    zero_rows = 0
    data_lines = [ln for ln in lines[header_idx + 1 :] if not _is_comment_line(ln)]
    identity = [_column(headers, names) for names in (_PROGRAM_COLS, _PID_COLS, _SWAPCHAIN_COLS)]
    fps_idx = _column(headers, _FPS_COLS) if mode != "fps" else None
    records = [row for row in csv.reader(data_lines, delimiter=delim) if row]
    if len(records) > 2 and len(records[-1]) < len(records[-2]) == len(headers):
        records.pop()  # the program was closed while it wrote this row: its last number may be cut
        dropped_invalid += 1

    type_idx = _column(headers, _FRAME_TYPE_COLS)
    kinds_seen = {_norm_col(row[type_idx]) for row in records if type_idx < len(row)} if type_idx is not None else set()
    technologies = sorted(_GENERATED_TYPES[kind] for kind in kinds_seen & set(_GENERATED_TYPES))
    display_idx = _column(headers, _DISPLAY_COLS)
    time_idx = _column(headers, _TIME_COLS)
    if technologies:
        # Only the application interval says how often the program rendered a frame.
        app_idx = _column(headers, _APPLICATION_COLS)
        if app_idx is None:
            return _unmeasurable_result(
                status="unmeasurable",
                error=(
                    f"The log holds frames generated by {', '.join(technologies)} but no application interval "
                    "(MsBetweenAppStart, or FrameTime of the PresentMon 2 metrics), so application frames cannot be "
                    "timed apart from generated ones. Capture again with that column."
                ),
                detected_format=detected_format,
                warnings_list=warnings_list,
            )
        col_idx, col_name, mode, fps_idx = app_idx, headers[app_idx].strip(), "ms", None

    derived_from_fps = mode == "fps"
    if derived_from_fps:
        warnings_list.append(
            f"No per-frame frametime column found; derived frametimes as 1000 / {col_name}. "
            "FPS columns are often window-averaged and may underreport micro-stutters and 1%/0.1% lows."
        )

    parsed: list[tuple] = []  # program, pid, swap chain, raw value, generated, display ms, time stamp
    fps_pairs: list[tuple[float, float]] = []
    for row in records:
        generated = bool(technologies) and type_idx < len(row) and _norm_col(row[type_idx]) in _GENERATED_TYPES
        val = _parse_positive_float(row[col_idx], delim) if col_idx < len(row) else None
        if val is None and not technologies:
            dropped_invalid += 1
            zero_rows += _is_zero(row[col_idx], delim) if col_idx < len(row) else 0
            continue
        ids = tuple(row[i].strip() if i is not None and i < len(row) else "" for i in identity)
        shown = _number_or_nan(row, display_idx, delim)
        stamp = _number_or_nan(row, time_idx, delim)
        parsed.append((ids[0], ids[1], ids[2], math.nan if val is None or generated else val, generated, shown, stamp))
        if fps_idx is not None and fps_idx < len(row):
            other = _parse_positive_float(row[fps_idx], delim)
            if other is not None:
                fps_pairs.append((other, val))

    def _refuse(message: str) -> dict[str, Any]:
        return _unmeasurable_result(
            status="unmeasurable",
            error=message,
            detected_format=detected_format,
            warnings_list=warnings_list,
            dropped_invalid_rows=dropped_invalid,
        )

    factor = 1.0
    if mode != "fps":
        declared = _declared_unit(col_name)
        measured = _unit_from_fps(fps_pairs)
        if declared is not None and measured is not None and declared != measured:
            return _refuse(
                f"The header of '{col_name}' says {_UNIT_NAMES[declared]} but the fps column of the same log "
                f"only agrees with {_UNIT_NAMES[measured]}. Check the unit and export the log again."
            )
        factor = declared or measured or (1000.0 if mode == "s" else 1.0)
        if declared is None and measured is not None and measured != (1000.0 if mode == "s" else 1.0):
            warnings_list.append(f"'{col_name}' was read as {_UNIT_NAMES[measured]}, the unit its fps column agrees with.")

    rows = [(a, p, c, v * factor if mode != "fps" else 1000.0 / v, *rest) for a, p, c, v, *rest in parsed]
    if not technologies:
        finite = [row for row in rows if math.isfinite(row[3]) and row[3] > 0.0]
        dropped_invalid += len(rows) - len(finite)
        rows = finite

    frametimes: list[float] = []
    generation: dict[str, Any] | None = None
    stamps: list[float] = []
    if rows:
        rows, note, problem = _one_stream(rows, process)
        if problem:
            return _refuse(problem)
        if note:
            warnings_list.append(note)
        timed = [row for row in rows if not row[4] and math.isfinite(row[3]) and row[3] > 0.0]
        if len(timed) > 3 and timed[-1][6] < timed[-2][6] and timed[-3][6] <= timed[-2][6]:
            timed.pop()  # the last time was cut in the middle of the number
            dropped_invalid += 1
        frametimes = [row[3] for row in timed]
        stamps = [row[6] for row in timed]
        if technologies:
            made = sum(1 for row in rows if row[4])
            dropped_invalid += len(rows) - made - len(timed)
            shown = [row[5] for row in rows if math.isfinite(row[5]) and row[5] > 0.0]
            generation = {
                "technologies": technologies,
                "application_frames": len(timed),
                "generated_frames": made,
                "application_column": col_name,
                "display_column": headers[display_idx].strip() if display_idx is not None else None,
                "displayed_fps": _safe_float(1000.0 / float(np.mean(shown)), ndigits=2) if shown else None,
            }
        median = float(np.median(frametimes)) if frametimes else None
        if median is not None and not _PLAUSIBLE_MEDIAN_MS[0] <= median <= _PLAUSIBLE_MEDIAN_MS[1]:
            return _refuse(
                f"Column '{col_name}' gives a median frame time of {median:g} ms ({1000.0 / median:g} FPS), "
                "which is not plausible: the unit is probably not the one assumed. Name the unit in the header "
                "(frametime_ms, frametime_s, frametime_us or frametime_ns) after checking the tool that wrote it."
            )

    if not frametimes:
        return _unmeasurable_result(
            status="unmeasurable",
            error=f"Found column '{col_name}' ({detected_format}), but no valid positive numeric samples.",
            detected_format=detected_format,
            warnings_list=warnings_list,
            dropped_invalid_rows=dropped_invalid,
        )

    ft = np.asarray(frametimes, dtype=np.float64)
    every = _sampled_every_ms(stamps, ft, headers[time_idx].strip() if time_idx is not None else None)
    if every is not None:
        return _refuse(
            f"This log has one row every {every:.0f} ms while a frame took {float(np.median(ft)):.1f} ms: it holds "
            "samples, not every frame, so FPS lows, stutters and times would be wrong. In MangoHud set log_interval=0 "
            "(in GOverlay, the log interval field) and record again."
        )
    if samples is not None:
        samples.extend(frametimes)
    n = int(ft.size)
    duration_s = float(ft.sum() / 1000.0)
    mean_ft = float(ft.mean())
    med_ft = float(np.median(ft))
    min_ft = float(ft.min())
    max_ft = float(ft.max())
    std_ft = float(ft.std(ddof=0))
    cv = (std_ft / mean_ft) if mean_ft > 0.0 else 0.0

    p95_ft = float(np.percentile(ft, 95.0))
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

    times, time_source = _frame_times(stamps, ft, headers[time_idx].strip() if time_idx is not None else None)
    if timeline is not None:
        # CPUStartTime dates the start of a frame; present times and added-up frame times date its end.
        ends = times + ft / 1000.0 if _norm_col(time_source).startswith("cpustart") else times
        timeline.update(
            begin_s=ends - ft / 1000.0, end_s=ends, frametimes_ms=ft, frame_type_column=type_idx is not None,
        )

    # Stutter detection: frames exceeding max(1.95 * median, median + 10 ms)
    # Catches both 2x VSync frame drops (e.g. 33.3ms at 60fps) and large hitches at high FPS.
    stutter_threshold_ms = max(1.95 * med_ft, med_ft + 10.0)
    stutter_count = int(np.sum(ft > stutter_threshold_ms))
    stutter_pct = 100.0 * float(stutter_count) / float(n)

    slow = np.flatnonzero(ft > stutter_threshold_ms)
    listed = sorted(slow[np.argsort(-ft[slow], kind="stable")][:_LISTED_EVENTS].tolist())

    if generation is not None:
        shown = generation["displayed_fps"]
        rate = f"{shown:g} FPS were displayed" if shown is not None else "the log has no column that gives the displayed rate"
        warnings_list.append(
            f"{generation['generated_frames']} frames were generated by {', '.join(technologies)}. The FPS, low "
            f"percentiles and stutter figures count application frames only ({avg_fps:.2f} FPS); {rate}."
        )
    elif type_idx is not None:
        warnings_list.append(
            "FrameType marks no generated frame. PresentMon marks Intel XeSS-FG, AMD AFMF and AMD FSR-FG when they "
            "report it and has no value for NVIDIA DLSS frame generation, so this does not show that it was off."
        )

    if dropped_invalid > 0:
        warnings_list.append(
            f"Skipped {dropped_invalid} malformed, non-finite, or non-positive data row(s)."
        )
    if zero_rows:
        warnings_list.append(
            f"{zero_rows} of them read exactly 0.0 ms. In a browser log that is a coarse timer (two callbacks inside the same "
            "0.1 ms or more), not lost frames; it says nothing against the game."
        )

    refresh = next((hz for hz in _REFRESH_RATES_HZ if abs(1000.0 / med_ft - hz) <= 0.01 * hz), None) if med_ft > 0 else None
    near_refresh = float(np.mean(np.abs(ft - med_ft) <= 0.03 * med_ft)) if refresh else 0.0
    locked = refresh is not None and n >= 100 and near_refresh >= 0.95 and not derived_from_fps and not video_hint
    if locked:
        warnings_list.append(
            f"Pinned to {refresh} Hz: {100.0 * near_refresh:.0f}% of the frames last the same time, as VSync or a frame cap does. "
            "The real cost of a frame and the headroom are hidden, so two versions that both read this rate are not shown to cost "
            "the same. To compare cost, log with VSync and the cap off, or read GPU time per pass (--gpu-passes)."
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
        "zero_duration_rows": int(zero_rows),
        "locked_to_refresh_hz": refresh if locked else None,
        "duration_s": _safe_float(duration_s, ndigits=4),
        "avg_fps": _safe_float(avg_fps, ndigits=2),
        "median_fps": _safe_float(median_fps, ndigits=2),
        "avg_frametime_ms": _safe_float(mean_ft, ndigits=3),
        "median_frametime_ms": _safe_float(med_ft, ndigits=3),
        "fps_1_pct_low": _safe_float(fps_1_pct_low, ndigits=2),
        "fps_0_1_pct_low": _safe_float(fps_0_1_pct_low, ndigits=2),
        "fps_1_pct_low_mean_worst": _safe_float(low_mean_1, ndigits=2),
        "fps_0_1_pct_low_mean_worst": _safe_float(low_mean_01, ndigits=2),
        "frametime_p95_ms": _safe_float(p95_ft, ndigits=3),
        "frametime_p99_ms": _safe_float(p99_ft, ndigits=3),
        "frametime_p999_ms": _safe_float(p999_ft, ndigits=3),
        "stutter_count": stutter_count,
        "stutter_pct": _safe_float(stutter_pct, ndigits=2),
        "stutter_threshold_ms": _safe_float(stutter_threshold_ms, ndigits=3),
        "min_frametime_ms": _safe_float(min_ft, ndigits=3),
        "max_frametime_ms": _safe_float(max_ft, ndigits=3),
        "frame_pacing_cv": _safe_float(cv, ndigits=5),
        **_pacing(ft),
        **({
            "displayed_fps": generation["displayed_fps"],
            "generated_frame_count": generation["generated_frames"],
            "frame_generation": generation,
        } if generation is not None else {}),
        "time_source": time_source,
        "log_span_s": _safe_float(float(times[-1]), ndigits=3),
        "slowest_frame_at_s": _safe_float(float(times[int(np.argmax(ft))]), ndigits=3),
        "stutter_events": [
            {"at_s": _safe_float(float(times[i]), ndigits=3), "frametime_ms": _safe_float(float(ft[i]), ndigits=3)}
            for i in listed
        ],
        "warnings": warnings_list,
        "error": None,
    }
