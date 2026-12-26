"""Streaming audio measurements: levels, clipping, silence, loudness, spectrum and level onsets.

Samples arrive in blocks and are not kept. Loudness follows the structure of ITU-R BS.1770 (K-weighting,
400 ms blocks, absolute and relative gates); the weighting is applied to the spectrum of each block.
Nothing here identifies what produced a sound.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

_HOP_S = 0.010
_FFT = 2048
_STFT_HOP = 512
_MAX_COLUMNS = 1600
_CLIP_LEVEL = 0.999
_CLIP_RUN = 3
_SILENCE_DBFS = -60.0
_SILENCE_MIN_S = 0.3
_ONSET_RISE_DB = 12.0
_ONSET_FLOOR_DBFS = -50.0
_ONSET_GAP_S = 0.1
_LISTED = 50
BANDS_HZ = (
    ("sub", 20, 60), ("bass", 60, 250), ("low_mid", 250, 500), ("mid", 500, 2000),
    ("high_mid", 2000, 4000), ("presence", 4000, 6000), ("brilliance", 6000, 20000),
)


# Position weights of ITU-R BS.1770 per layout, in the channel order of WAV and FFmpeg: surrounds at the
# sides count 1.41, the low frequency channel is left out.
_LAYOUT_WEIGHTS = {
    "3.0": (1.0, 1.0, 1.0),
    "5.0": (1.0, 1.0, 1.0, 1.41, 1.41),
    "5.0(side)": (1.0, 1.0, 1.0, 1.41, 1.41),
    "5.1": (1.0, 1.0, 1.0, 0.0, 1.41, 1.41),
    "5.1(side)": (1.0, 1.0, 1.0, 0.0, 1.41, 1.41),
    "7.1": (1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.41, 1.41),
}


def _oversampling_filter(taps: int = 48, factor: int = 4) -> np.ndarray:
    """Kaiser-windowed sinc interpolators for the positions between two samples (own design)."""
    offsets = np.arange(taps, dtype=np.float64) - (taps // 2 - 1)
    phases = []
    for phase in range(1, factor):
        x = offsets - phase / factor
        window = np.i0(8.0 * np.sqrt(np.clip(1.0 - (x / (taps / 2)) ** 2, 0.0, 1.0))) / np.i0(8.0)
        h = np.sinc(x) * window
        phases.append(h / h.sum())
    return np.stack(phases, axis=1).astype(np.float32)


_TRUE_PEAK_FILTER = _oversampling_filter()


def db(power: float) -> float | None:
    """Decibels of a power ratio; ``None`` instead of minus infinity."""
    return round(10.0 * float(np.log10(power)), 2) if power > 1e-20 else None


def k_weighting_power(rate: int, frequencies: np.ndarray) -> np.ndarray:
    """Power response of the BS.1770 K-filter, re-derived for ``rate`` (constants as in libebur128)."""
    z = np.exp(-2j * np.pi * frequencies / rate)

    k = np.tan(np.pi * 1681.974450955533 / rate)
    q, gain = 0.7071752369554196, 10 ** (3.999843853973347 / 20)
    mid = gain**0.4996667741545416
    a0 = 1 + k / q + k * k
    shelf = (
        (gain + mid * k / q + k * k) + 2 * (k * k - gain) * z + (gain - mid * k / q + k * k) * z * z
    ) / (a0 + 2 * (k * k - 1) * z + (1 - k / q + k * k) * z * z)

    k = np.tan(np.pi * 38.13547087602444 / rate)
    q = 0.5003270373238773
    a0 = 1 + k / q + k * k
    high = (1 - 2 * z + z * z) / (1 + 2 * (k * k - 1) / a0 * z + (1 - k / q + k * k) / a0 * z * z)
    return np.abs(shelf * high) ** 2


class AudioAccumulator:
    def __init__(self, rate: int, channels: int, layout: str | None = None) -> None:
        self.rate, self.channels = rate, channels
        if channels <= 2:
            self.weights_by_channel: np.ndarray | None = np.ones(channels)
        else:
            weights = _LAYOUT_WEIGHTS.get(layout or "")
            self.weights_by_channel = np.array(weights) if weights and len(weights) == channels else None
        self.true_peak = np.zeros(channels)
        self._peak_rest = np.zeros((_TRUE_PEAK_FILTER.shape[0] - 1, channels), dtype=np.float32)
        self.frames = 0
        self.peak = np.zeros(channels)
        self.sum = np.zeros(channels)
        self.square = np.zeros(channels)
        self.cross = 0.0
        self._clip_run = [0] * channels
        self.clip_runs = 0
        self.clip_samples = 0
        self.clip_times: list[float] = []
        self.hop = max(1, int(round(rate * _HOP_S)))
        self._env_rest = np.zeros((0, channels), dtype=np.float32)
        self.env_power: list[np.ndarray] = []
        self.env_peak: list[np.ndarray] = []
        self.env_low: list[np.ndarray] = []
        self.env_high: list[np.ndarray] = []
        self._loud_size = int(round(rate * 0.4))
        self._loud_hop = int(round(rate * 0.1))
        self._loud_rest = np.zeros((0, channels), dtype=np.float32)
        self.loud_power: list[float] = []
        self._weights: np.ndarray | None = None
        self._window = np.hanning(_FFT + 1)[:-1].astype(np.float32)
        self._stft_rest = np.zeros(0, dtype=np.float32)
        self.spectrum_sum = np.zeros(_FFT // 2 + 1)
        self.spectrum_count = 0
        self.columns: list[np.ndarray] = []
        self.column_span = 1
        self._pending: list[np.ndarray] = []

    # -- feeding ---------------------------------------------------------------------------------

    def add(self, block: np.ndarray) -> None:
        if block.size == 0:
            return
        wide = block.astype(np.float64)
        self.peak = np.maximum(self.peak, np.abs(wide).max(axis=0))
        self.sum += wide.sum(axis=0)
        self.square += (wide * wide).sum(axis=0)
        if self.channels == 2:
            self.cross += float((wide[:, 0] * wide[:, 1]).sum())
        for channel in range(self.channels):
            self._clipping(channel, np.abs(block[:, channel]) >= _CLIP_LEVEL)
        self._true_peak(block)
        self._envelope(block)
        if self.weights_by_channel is not None:
            self._loudness(block)
        self._stft(block.mean(axis=1))
        self.frames += len(block)

    def _true_peak(self, block: np.ndarray) -> None:
        """Largest magnitude of the signal interpolated 4x, carried across block borders."""
        data = np.concatenate([self._peak_rest, block.astype(np.float32)])
        taps = _TRUE_PEAK_FILTER.shape[0]
        for channel in range(self.channels):
            if len(data) >= taps:
                between = sliding_window_view(data[:, channel], taps) @ _TRUE_PEAK_FILTER
                self.true_peak[channel] = max(self.true_peak[channel], float(np.abs(between).max()))
        self._peak_rest = data[-(taps - 1) :]

    def _close_run(self, length: int, end: int) -> None:
        if length >= _CLIP_RUN:
            self.clip_runs += 1
            self.clip_samples += length
            if len(self.clip_times) < _LISTED:
                self.clip_times.append(round((end - length) / self.rate, 4))

    def _clipping(self, channel: int, mask: np.ndarray) -> None:
        carried = self._clip_run[channel]
        if not mask.any():
            self._close_run(carried, self.frames)
            self._clip_run[channel] = 0
            return
        edges = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        lengths = [int(n) for n in ends - starts]
        if mask[0]:
            lengths[0] += carried
        else:
            self._close_run(carried, self.frames)
        self._clip_run[channel] = lengths.pop() if mask[-1] else 0
        for length, end in zip(lengths, ends):
            self._close_run(length, self.frames + int(end))

    def _envelope(self, block: np.ndarray, *, flush: bool = False) -> None:
        data = np.concatenate([self._env_rest, block]) if block.size else self._env_rest
        whole = len(data) // self.hop * self.hop
        if flush and whole == 0 and len(data):
            data = np.concatenate([data, np.zeros((self.hop - len(data), self.channels), dtype=np.float32)])
            whole = self.hop
        if whole:
            tiles = data[:whole].reshape(-1, self.hop, self.channels)
            self.env_power.append(np.mean(np.square(tiles, dtype=np.float64), axis=(1, 2)))
            self.env_peak.append(np.abs(tiles).max(axis=(1, 2)))
            mono = tiles.mean(axis=2)
            self.env_low.append(mono.min(axis=1))
            self.env_high.append(mono.max(axis=1))
        self._env_rest = data[whole:]

    def _loudness(self, block: np.ndarray) -> None:
        data = np.concatenate([self._loud_rest, block])
        if self._weights is None:
            frequencies = np.fft.rfftfreq(self._loud_size, 1.0 / self.rate)
            weights = k_weighting_power(self.rate, frequencies)
            weights[1:] *= 2.0
            if self._loud_size % 2 == 0:
                weights[-1] /= 2.0
            self._weights = weights / self._loud_size**2
        position = 0
        while position + self._loud_size <= len(data):
            spectrum = np.fft.rfft(data[position : position + self._loud_size], axis=0)
            per_channel = (np.abs(spectrum) ** 2 * self._weights[:, None]).sum(axis=0)
            self.loud_power.append(float(per_channel @ self.weights_by_channel))
            position += self._loud_hop
        self._loud_rest = data[position:]

    def _stft(self, mono: np.ndarray, *, flush: bool = False) -> None:
        data = np.concatenate([self._stft_rest, mono.astype(np.float32)])
        if flush:
            if self.spectrum_count or not len(data):
                return
            data = np.concatenate([data, np.zeros(max(0, _FFT - len(data)), dtype=np.float32)])
        if len(data) < _FFT:
            self._stft_rest = data
            return
        views = sliding_window_view(data, _FFT)[::_STFT_HOP]
        # Normalized so that a full-scale sine reads 0 dB at its bin.
        power = np.abs(np.fft.rfft(views * self._window, axis=1)) ** 2 / (self._window.sum() / 2.0) ** 2
        self.spectrum_sum += power.sum(axis=0)
        self.spectrum_count += len(power)
        self._columns(power.astype(np.float32))
        self._stft_rest = data[len(views) * _STFT_HOP :]

    def _columns(self, power: np.ndarray) -> None:
        for row in power:
            self._pending.append(row)
            if len(self._pending) == self.column_span:
                self.columns.append(np.mean(self._pending, axis=0))
                self._pending = []
                if len(self.columns) >= 2 * _MAX_COLUMNS:
                    self.columns = [(a + b) / 2 for a, b in zip(self.columns[::2], self.columns[1::2])]
                    self.column_span *= 2

    def finish(self) -> None:
        self._true_peak(np.zeros((_TRUE_PEAK_FILTER.shape[0], self.channels), dtype=np.float32))
        empty = np.zeros((0, self.channels), dtype=np.float32)
        self._envelope(empty, flush=True)
        self._stft(np.zeros(0, dtype=np.float32), flush=True)
        if self._pending:
            self.columns.append(np.mean(self._pending, axis=0))
            self._pending = []
        for channel in range(self.channels):
            self._close_run(self._clip_run[channel], self.frames)
            self._clip_run[channel] = 0

    # -- derived ---------------------------------------------------------------------------------

    def envelope_db(self) -> np.ndarray:
        power = np.concatenate(self.env_power) if self.env_power else np.zeros(0)
        return 10.0 * np.log10(np.maximum(power, 1e-12))

    def column_seconds(self) -> float:
        return self.column_span * _STFT_HOP / self.rate

    def frequencies(self) -> np.ndarray:
        return np.fft.rfftfreq(_FFT, 1.0 / self.rate)

    def average_spectrum(self) -> np.ndarray:
        return self.spectrum_sum / max(1, self.spectrum_count)

    def onsets(self) -> list[dict[str, float]]:
        """Times where the 10 ms level rises sharply above the previous 50 ms."""
        level = self.envelope_db()
        found: list[dict[str, float]] = []
        last = -1.0
        for i in range(1, level.size):
            rise = level[i] - level[max(0, i - 5) : i].min()
            time = i * self.hop / self.rate
            if rise > _ONSET_RISE_DB and level[i] > _ONSET_FLOOR_DBFS and time - last >= _ONSET_GAP_S:
                found.append({"t_s": round(time, 3), "rise_db": round(float(rise), 1)})
                last = time
            elif rise > _ONSET_RISE_DB and level[i] > _ONSET_FLOOR_DBFS:
                last = time
        return found

    def _silences(self) -> tuple[list[dict[str, float]], float]:
        quiet = self.envelope_db() < _SILENCE_DBFS
        edges = np.diff(np.concatenate(([0], quiet.astype(np.int8), [0])))
        step = self.hop / self.rate
        segments = [
            {"start_s": round(float(a) * step, 2), "end_s": round(float(b) * step, 2)}
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if (b - a) * step >= _SILENCE_MIN_S - 1e-9
        ]
        return segments, round(sum(s["end_s"] - s["start_s"] for s in segments), 2)

    def _integrated_loudness(self) -> tuple[float | None, str | None]:
        if self.weights_by_channel is None:
            return None, "the channel layout is not declared or not one with known weights"
        powers = np.asarray(self.loud_power)
        if not powers.size:
            return None, "shorter than one 400 ms block"
        loudness = -0.691 + 10.0 * np.log10(np.maximum(powers, 1e-20))
        kept = powers[loudness > -70.0]
        if not kept.size:
            return None, "every block is below the -70 LKFS gate"
        relative = -0.691 + 10.0 * np.log10(kept.mean()) - 10.0
        final = powers[loudness > max(-70.0, relative)]
        return round(float(-0.691 + 10.0 * np.log10(final.mean())), 2), None

    def result(self) -> dict[str, Any]:
        base: dict[str, Any] = {
            "status": "ok",
            "duration_analyzed_s": round(self.frames / self.rate, 4),
            "not_assessed": ["what produced a sound", "speech or music content"],
        }
        if not self.frames:
            return {**base, "status": "insufficient_data"}
        channels = []
        for c in range(self.channels):
            mean_square = self.square[c] / self.frames
            peak_db, rms_db = db(float(self.peak[c]) ** 2), db(float(mean_square))
            channels.append(
                {
                    "peak_dbfs": peak_db,
                    "true_peak_dbtp": db(float(max(self.peak[c], self.true_peak[c])) ** 2),
                    "rms_dbfs": rms_db,
                    "crest_db": None if peak_db is None or rms_db is None else round(peak_db - rms_db, 2),
                    "dc_offset": round(float(self.sum[c] / self.frames), 5),
                }
            )
        correlation = None
        if self.channels == 2:
            norm = float(np.sqrt(self.square[0] * self.square[1]))
            correlation = round(self.cross / norm, 3) if norm > 1e-12 else None
        base["levels"] = {"channels": channels, "stereo_correlation": correlation}
        base["clipping"] = {
            "rule": f"{_CLIP_RUN} or more consecutive samples at or above {_CLIP_LEVEL} of full scale",
            "runs": self.clip_runs,
            "samples": self.clip_samples,
            "first_times_s": sorted(self.clip_times)[:10],
        }
        segments, total = self._silences()
        base["silence"] = {
            "threshold_dbfs": _SILENCE_DBFS, "total_s": total, "count": len(segments), "segments": segments[:_LISTED],
        }
        value, reason = self._integrated_loudness()
        base["loudness"] = {"integrated_lkfs": value, "method": "ITU-R BS.1770 gating, K-weighting", "reason": reason}
        base["spectrum"] = self._spectrum_summary()
        onsets = self.onsets()
        base["onsets"] = {"count": len(onsets), "first": onsets[:_LISTED], "time_resolution_ms": 10}
        return base

    def _spectrum_summary(self) -> dict[str, Any] | None:
        power, frequencies = self.average_spectrum(), self.frequencies()
        audible = frequencies >= 20
        total = float(power[audible].sum())
        if total <= 1e-12:
            return None
        cumulative = np.cumsum(np.where(audible, power, 0.0)) / total
        strongest = float(power[audible].max())
        present = np.flatnonzero(audible & (power > strongest * 1e-6))
        return {
            "bands_pct": {
                name: round(100.0 * float(power[(frequencies >= low) & (frequencies < high)].sum()) / total, 2)
                for name, low, high in BANDS_HZ
                if low < self.rate / 2
            },
            "centroid_hz": round(float((frequencies[audible] * power[audible]).sum() / total), 1),
            "rolloff_95_hz": round(float(frequencies[min(np.searchsorted(cumulative, 0.95), power.size - 1)]), 1),
            "highest_content_hz": round(float(frequencies[present[-1]]), 1),
            "nyquist_hz": self.rate / 2,
            "note": "Content stopping well below Nyquist fits lossy coding, resampling or a quiet source.",
        }


# -- A/B --------------------------------------------------------------------------------------------


def _envelope_lag(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[int, float]:
    """Lag in hops that best matches B to A (positive: B is later), and the correlation at that lag.

    Each lag is scored by the correlation of the overlapping parts, so a loud stretch elsewhere does not
    win by size. A lag must overlap at least half of the shorter envelope.
    """
    need = max(2, min(a.size, b.size) // 2)
    best_lag, best = 0, -2.0
    for lag in range(-min(max_lag, a.size - 1), min(max_lag, b.size - 1) + 1):
        x, y = (a[: b.size - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[: a.size + lag])
        n = min(x.size, y.size)
        if n < need:
            continue
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        norm = float(np.sqrt(np.dot(x, x) * np.dot(y, y)))
        score = float(np.dot(x, y)) / norm if norm > 1e-9 else 0.0
        if score > best + 1e-12 or (score > best - 1e-12 and abs(lag) < abs(best_lag)):
            best_lag, best = lag, score
    return best_lag, best if best > -2.0 else 0.0


def compare(reference: AudioAccumulator, candidate: AudioAccumulator) -> dict[str, Any]:
    """Candidate minus reference. Time-aligned views need the level envelopes to match."""
    ra, rb = reference.result(), candidate.result()
    out: dict[str, Any] = {"status": "insufficient_data", "limitations": []}
    if ra["status"] != "ok" or rb["status"] != "ok":
        return out

    def delta(x: float | None, y: float | None) -> float | None:
        return None if x is None or y is None else round(y - x, 2)

    def mean_rms(acc: AudioAccumulator) -> float | None:
        return db(float(acc.square.sum() / (acc.frames * acc.channels)))

    out["status"] = "ok"
    out["loudness_delta_lu"] = delta(ra["loudness"]["integrated_lkfs"], rb["loudness"]["integrated_lkfs"])
    out["rms_delta_db"] = delta(mean_rms(reference), mean_rms(candidate))
    out["duration_delta_s"] = round(rb["duration_analyzed_s"] - ra["duration_analyzed_s"], 4)
    out["clipping_runs_delta"] = rb["clipping"]["runs"] - ra["clipping"]["runs"]
    bands = {}
    if ra["spectrum"] and rb["spectrum"]:
        for name, low, high in BANDS_HZ:
            powers = []
            for acc in (reference, candidate):
                f = acc.frequencies()
                powers.append(float(acc.average_spectrum()[(f >= low) & (f < high)].sum()))
            bands[name] = round(10 * float(np.log10(powers[1] / powers[0])), 2) if min(powers) > 1e-10 else None
    out["band_delta_db"] = bands

    a, b = reference.envelope_db(), candidate.envelope_db()
    a, b = np.maximum(a, -90.0), np.maximum(b, -90.0)
    lag, correlation = (0, 0.0)
    if min(a.size, b.size) >= 50:
        lag, correlation = _envelope_lag(a, b, int(5.0 / _HOP_S))
    matched = correlation >= 0.8
    out["alignment"] = {
        "envelope_correlation": round(correlation, 3),
        "candidate_lag_ms": round(lag * reference.hop / reference.rate * 1000.0, 1) if matched else None,
        "same_content_supported": matched,
        "resolution_ms": 10,
    }
    if not matched:
        out["limitations"].append(
            "Level envelopes do not match (or are too short or flat): only whole-file figures are compared."
        )
    out["limitations"].append("No sample-level null test: alignment is only as fine as 10 ms.")
    return out
