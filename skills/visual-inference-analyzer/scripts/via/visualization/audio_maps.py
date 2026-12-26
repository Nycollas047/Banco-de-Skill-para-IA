"""PNG views of audio measurements, with time, frequency and level axes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from via.render import load_font
from via.visualization import colormaps
from via.visualization.maps import ADDED_RGB, LOST_RGB, _BACKGROUND, _footer, _save

_TEXT = (203, 213, 225)
_GRID = (71, 85, 105)
_LEFT, _TOP, _WIDTH = 64, 8, 900
_FREQ_TICKS = (50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)


def _canvas(height: int) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    img = Image.new("RGB", (_LEFT + _WIDTH + 12, _TOP + height + 22), _BACKGROUND)
    return img, ImageDraw.Draw(img)


def _axis_x(draw: ImageDraw.ImageDraw, height: int, seconds: float, label: str = "s") -> None:
    font = load_font(10)
    for i in range(11):
        x = _LEFT + _WIDTH * i / 10
        draw.line((x, _TOP + height, x, _TOP + height + 4), fill=_GRID)
        draw.text((x - 10, _TOP + height + 6), f"{round(seconds * i / 10, 2):g}{label if i == 10 else ''}", fill=_TEXT, font=font)


def _axis_y(draw: ImageDraw.ImageDraw, height: int, ticks: list[tuple[float, str]]) -> None:
    """``ticks`` are (fraction from the bottom, label)."""
    font = load_font(10)
    for fraction, label in ticks:
        y = _TOP + height * (1 - fraction)
        draw.line((_LEFT - 4, y, _LEFT, y), fill=_GRID)
        draw.text((4, min(max(y - 6, 0), _TOP + height - 8)), label, fill=_TEXT, font=font)


def _per_pixel(values: np.ndarray, reduce: Callable) -> np.ndarray:
    edges = np.linspace(0, values.size, _WIDTH + 1).astype(int)
    return np.array([reduce(values[a : max(b, a + 1)]) for a, b in zip(edges[:-1], np.minimum(edges[1:], values.size))
                     if a < values.size])


def render_waveform(acc: Any, result: dict[str, Any], out_path: Path) -> Path:
    height = 220
    img, draw = _canvas(height)
    low = _per_pixel(np.concatenate(acc.env_low), np.min)
    high = _per_pixel(np.concatenate(acc.env_high), np.max)
    mid = _TOP + height / 2
    for x, (a, b) in enumerate(zip(low, high)):
        draw.line((_LEFT + x, mid - float(b) * height / 2, _LEFT + x, mid - float(a) * height / 2), fill=ADDED_RGB)
    duration = max(result["duration_analyzed_s"], 1e-6)
    for time in result["clipping"]["first_times_s"]:
        x = _LEFT + _WIDTH * time / duration
        draw.line((x, _TOP, x, _TOP + 12), fill=(248, 113, 113), width=2)
    draw.rectangle((_LEFT, _TOP, _LEFT + _WIDTH, _TOP + height), outline=_GRID)
    _axis_y(draw, height, [(1.0, "+1.0"), (0.5, "0"), (0.0, "-1.0")])
    _axis_x(draw, height, duration)
    notes = [
        "Mono mix, minimum to maximum per pixel column, linear scale (1.0 = full scale). Red ticks at the top = "
        "first clipped runs, detected per channel.",
    ]
    return _save(_footer(img, notes), "Waveform", out_path)


def _log_rows(acc: Any, height: int) -> tuple[np.ndarray, float, float]:
    nyquist = acc.rate / 2
    low = 20.0
    edges = np.geomspace(low, nyquist, height + 1)
    return edges, low, nyquist


def _spectrogram_db(acc: Any, height: int, width: int) -> np.ndarray:
    """``(height, width)`` dB, top row = highest frequency."""
    power = np.stack(acc.columns)
    frequencies = acc.frequencies()
    edges, _, _ = _log_rows(acc, height)
    rows = []
    for low, high in zip(edges[:-1], edges[1:]):
        a = int(np.searchsorted(frequencies, low))
        b = int(np.searchsorted(frequencies, high))
        if b <= a:
            a = min(int(np.argmin(np.abs(frequencies - (low + high) / 2))), frequencies.size - 1)
            b = a + 1
        rows.append(power[:, a:b].max(axis=1))
    grid = np.stack(rows[::-1])
    index = np.minimum((np.arange(width) * grid.shape[1] / width).astype(int), grid.shape[1] - 1)
    return (10.0 * np.log10(np.maximum(grid[:, index], 1e-12))).astype(np.float32)


def _freq_ticks(acc: Any, height: int) -> list[tuple[float, str]]:
    _, low, nyquist = _log_rows(acc, height)
    return [
        (float(np.log(f / low) / np.log(nyquist / low)), f"{f // 1000}k" if f >= 1000 else str(f))
        for f in _FREQ_TICKS
        if f < nyquist
    ]


def render_spectrogram(acc: Any, result: dict[str, Any], out_path: Path, *, colormap: str) -> Path:
    height = 320
    img, draw = _canvas(height)
    values = _spectrogram_db(acc, height, _WIDTH)
    img.paste(Image.fromarray(colormaps.apply(values, colormap, -100.0, 0.0)), (_LEFT, _TOP))
    _axis_y(draw, height, _freq_ticks(acc, height))
    _axis_x(draw, height, max(result["duration_analyzed_s"], 1e-6))
    notes = [
        f"Frequency in Hz, logarithmic. Level in dB relative to a full-scale sine, fixed -100..0. "
        f"Window {2048} samples, each column covers {acc.column_seconds() * 1000:.0f} ms of hop.",
    ]
    return _save(_footer(img, notes, scale=(colormaps.lut(colormap), "-100 dB", "0 dB")), "Spectrogram", out_path)


def render_spectrum(accumulators: list[Any], names: list[str], out_path: Path) -> Path:
    height = 260
    img, draw = _canvas(height)
    nyquist = max(acc.rate for acc in accumulators) / 2
    colors = (ADDED_RGB, LOST_RGB)
    for acc, color in zip(accumulators, colors):
        frequencies = acc.frequencies()[1:]
        level = 10.0 * np.log10(np.maximum(acc.average_spectrum()[1:], 1e-14))
        keep = frequencies >= 20
        x = _LEFT + _WIDTH * np.log(frequencies[keep] / 20.0) / np.log(nyquist / 20.0)
        y = _TOP + height * np.clip(-level[keep] / 120.0, 0.0, 1.0)
        draw.line(list(zip(x.tolist(), y.tolist())), fill=color, width=1)
    draw.rectangle((_LEFT, _TOP, _LEFT + _WIDTH, _TOP + height), outline=_GRID)
    _axis_y(draw, height, [(1 - d / 120.0, f"-{d} dB" if d else "0 dB") for d in range(0, 121, 20)])
    font = load_font(10)
    for f in _FREQ_TICKS:
        if f < nyquist:
            x = _LEFT + _WIDTH * np.log(f / 20.0) / np.log(nyquist / 20.0)
            draw.line((x, _TOP + height, x, _TOP + height + 4), fill=_GRID)
            draw.text((x - 8, _TOP + height + 6), f"{f // 1000}k" if f >= 1000 else str(f), fill=_TEXT, font=font)
    notes = ["Power spectrum averaged over the whole window. Frequency in Hz, logarithmic; 0 dB = full-scale sine."]
    keys = [(color, name) for color, name in zip(colors, names)]
    return _save(_footer(img, notes, keys=keys), "Average spectrum", out_path)


def render_levels(acc: Any, result: dict[str, Any], out_path: Path) -> Path:
    height = 220
    img, draw = _canvas(height)
    rms = _per_pixel(acc.envelope_db(), np.max)
    peak = _per_pixel(20.0 * np.log10(np.maximum(np.concatenate(acc.env_peak), 1e-6)), np.max)
    for series, color in ((peak, LOST_RGB), (rms, ADDED_RGB)):
        y = _TOP + height * np.clip(-series / 90.0, 0.0, 1.0)
        draw.line([(float(_LEFT + i), float(v)) for i, v in enumerate(y)], fill=color, width=1)
    draw.rectangle((_LEFT, _TOP, _LEFT + _WIDTH, _TOP + height), outline=_GRID)
    _axis_y(draw, height, [(1 - d / 90.0, f"-{d}" if d else "0 dBFS") for d in range(0, 91, 15)])
    _axis_x(draw, height, max(result["duration_analyzed_s"], 1e-6))
    notes = ["Level over time: highest 10 ms value inside each pixel column, clipped at -90 dBFS."]
    keys = [(LOST_RGB, "peak"), (ADDED_RGB, "RMS")]
    return _save(_footer(img, notes, keys=keys), "Peak and RMS timeline", out_path)


def render_difference(reference: Any, candidate: Any, lag_ms: float, out_path: Path) -> Path:
    """Candidate minus reference spectrogram over the time both cover, after the envelope lag."""
    height = 320
    img, draw = _canvas(height)
    a = _spectrogram_db(reference, height, reference_width := len(reference.columns))
    b = _spectrogram_db(candidate, height, candidate_width := len(candidate.columns))
    lag = lag_ms / 1000.0
    a_end = reference.frames / reference.rate
    b_end = candidate.frames / candidate.rate
    start, end = max(0.0, -lag), min(a_end, b_end - lag)
    times = np.linspace(start, max(end, start + 1e-3), _WIDTH, endpoint=False)
    ia = np.clip((times / reference.column_seconds()).astype(int), 0, reference_width - 1)
    ib = np.clip(((times + lag) / candidate.column_seconds()).astype(int), 0, candidate_width - 1)
    left, right = np.maximum(a[:, ia], -90.0), np.maximum(b[:, ib], -90.0)
    img.paste(Image.fromarray(colormaps.apply(right - left, "diverging", -12.0, 12.0)), (_LEFT, _TOP))
    _axis_y(draw, height, _freq_ticks(reference, height))
    font = load_font(10)
    for i in range(11):
        x = _LEFT + _WIDTH * i / 10
        draw.text((x - 10, _TOP + height + 6), f"{round(start + (end - start) * i / 10, 2):g}", fill=_TEXT, font=font)
    notes = [
        f"Candidate minus reference in dB, fixed range -12..+12, levels below -90 dB treated as equal. Time in "
        f"seconds of the reference; candidate shifted by {lag_ms:g} ms. Alignment is coarse (10 ms).",
    ]
    scale = (colormaps.lut("diverging"), "-12 dB", "+12 dB")
    return _save(_footer(img, notes, scale=scale), "Audio difference", out_path)


def render_av_timeline(
    times_s: list[float], changed: list[float], envelope_db: np.ndarray, envelope_start_s: float,
    events: dict[str, Any], visual: list[float], audio: list[float], out_path: Path,
) -> Path:
    height, half = 260, 120
    img, draw = _canvas(height)
    start, end = times_s[0], max(times_s[-1], times_s[0] + 1e-3)

    def x_of(t: float) -> float:
        return _LEFT + _WIDTH * (t - start) / (end - start)

    top = max(max(changed, default=0.0), 1.0)
    points = [(x_of(t), _TOP + half - half * v / top) for t, v in zip(times_s[1:], changed)]
    if len(points) > 1:
        draw.line(points, fill=LOST_RGB, width=1)
    step = 0.01
    env_points = [
        (x_of(envelope_start_s + i * step), _TOP + height - half * float(np.clip(v + 90, 0, 90)) / 90)
        for i, v in enumerate(envelope_db)
        if start <= envelope_start_s + i * step <= end
    ]
    if len(env_points) > 1:
        draw.line(env_points, fill=ADDED_RGB, width=1)
    for t in visual:
        if start <= t <= end:
            draw.line((x_of(t), _TOP, x_of(t), _TOP + 10), fill=(248, 250, 252), width=2)
    for t in audio:
        if start <= t <= end:
            draw.line((x_of(t), _TOP + half + 14, x_of(t), _TOP + half + 24), fill=(248, 250, 252), width=2)
    for pair in events.get("pairs", []):
        draw.line((x_of(pair["visual_s"]), _TOP + 10, x_of(pair["audio_s"]), _TOP + half + 14), fill=_TEXT, width=1)
    _axis_y(draw, height, [(1.0, f"{top:.3g}%"), ((height - half) / height, "0%"), (half / height, "0 dB"), (0.0, "-90 dB")])
    font = load_font(10)
    for i in range(11):
        t = start + (end - start) * i / 10
        draw.text((x_of(t) - 10, _TOP + height + 6), f"{round(t, 2):g}{'s' if i == 10 else ''}", fill=_TEXT, font=font)
    offset = events.get("offset_ms")
    notes = [
        "Top: changed pixels between frames; white ticks = sudden visual events. Bottom: audio level; white ticks = "
        "level onsets. Lines join the paired events. "
        + (f"Offset {offset:g} ms (positive: audio later)." if offset is not None else "No offset established."),
    ]
    keys = [(LOST_RGB, "video change"), (ADDED_RGB, "audio level")]
    return _save(_footer(img, notes, keys=keys), "Audio and video timeline", out_path)
