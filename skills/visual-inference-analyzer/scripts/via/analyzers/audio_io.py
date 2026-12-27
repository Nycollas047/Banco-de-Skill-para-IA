"""Read audio as blocks of float samples: PCM/float WAV natively, anything else through ffmpeg."""

from __future__ import annotations

import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from via.core import ValidationError

BLOCK_FRAMES = 1 << 16
MAX_CHANNELS = 8
_RATE_RANGE = (4000, 384000)
_DECODE_TIMEOUT_S = 900
_PCM, _FLOAT, _EXTENSIBLE = 1, 3, 0xFFFE


def _check(rate: int, channels: int) -> None:
    if not 1 <= channels <= MAX_CHANNELS:
        raise ValidationError("audio_unsupported", f"1 to {MAX_CHANNELS} channels are supported, got {channels}.")
    if not _RATE_RANGE[0] <= rate <= _RATE_RANGE[1]:
        raise ValidationError("audio_unsupported", f"Sample rate out of range: {rate} Hz.")


# WAVEFORMATEXTENSIBLE speaker masks of the layouts whose loudness weights are known.
_MASK_LAYOUTS = {0x7: "3.0", 0x37: "5.0", 0x607: "5.0(side)", 0x3F: "5.1", 0x60F: "5.1(side)", 0x63F: "7.1"}


def _wav_header(path: Path) -> dict[str, Any] | None:
    """Format and data position of a WAV file, or ``None`` when it is not one we decode ourselves."""
    size = path.stat().st_size
    with path.open("rb") as handle:
        riff = handle.read(12)
        if riff[:4] != b"RIFF" or riff[8:12] != b"WAVE":
            return None
        fmt = None
        while True:
            head = handle.read(8)
            if len(head) < 8:
                return None
            name, length = head[:4], struct.unpack("<I", head[4:])[0]
            if name == b"fmt ":
                if not 16 <= length <= 4096:
                    return None
                fmt = handle.read(length)
                handle.seek(length % 2, 1)
            elif name == b"data":
                if fmt is None or len(fmt) < 16:
                    return None
                tag, channels, rate, _, align, bits = struct.unpack("<HHIIHH", fmt[:16])
                mask = struct.unpack("<I", fmt[20:24])[0] if tag == _EXTENSIBLE and len(fmt) >= 24 else 0
                if tag == _EXTENSIBLE and len(fmt) >= 26:
                    tag = struct.unpack("<H", fmt[24:26])[0]
                supported = (tag == _PCM and bits in (8, 16, 24, 32)) or (tag == _FLOAT and bits in (32, 64))
                if not supported or align != channels * bits // 8 or align == 0:
                    return None
                offset = handle.tell()
                data = min(length, size - offset)
                return {
                    "tag": tag, "channels": channels, "rate": rate, "bits": bits, "align": align,
                    "offset": offset, "frames": data // align, "truncated": length > size - offset,
                    "layout": _MASK_LAYOUTS.get(mask),
                }
            else:
                handle.seek(length + length % 2, 1)


def _decode(raw: bytes, tag: int, bits: int, info: dict[str, Any] | None = None) -> np.ndarray:
    if tag == _FLOAT:
        samples = np.frombuffer(raw, dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
        if info is not None:
            info["non_finite_samples"] += int(samples.size - np.count_nonzero(np.isfinite(samples)))
        return np.nan_to_num(samples, nan=0.0, posinf=8.0, neginf=-8.0).clip(-8.0, 8.0)
    if bits == 8:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if bits == 32:
        return (np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
    value = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    value = np.where(value >= 1 << 23, value - (1 << 24), value)
    return value.astype(np.float32) / 8388608.0


def _wav_blocks(
    path: Path, header: dict[str, Any], start_s: float, max_s: float, info: dict[str, Any]
) -> Iterator[np.ndarray]:
    rate, align, channels = header["rate"], header["align"], header["channels"]
    first = min(header["frames"], int(round(start_s * rate)))
    remaining = min(header["frames"] - first, int(round(max_s * rate)))
    with path.open("rb") as handle:
        handle.seek(header["offset"] + first * align)
        while remaining > 0:
            raw = handle.read(min(BLOCK_FRAMES, remaining) * align)
            frames = len(raw) // align
            if frames == 0:
                break
            remaining -= frames
            yield _decode(raw[: frames * align], header["tag"], header["bits"], info).reshape(-1, channels)


def _ffmpeg_blocks(
    path: Path, rate: int, channels: int, start_s: float, max_s: float, info: dict[str, Any]
) -> Iterator[np.ndarray]:
    """Sample 0 of the output is ``start_s`` on the file timeline: silence fills a late or gapped stream."""
    from via.analyzers.media_probe import INPUT_GUARD, binary, seek_options

    before, after = seek_options(path, start_s)
    command = [
        binary("ffmpeg"), "-v", "error", "-nostdin", *INPUT_GUARD, *before,
        "-i", f"file:{path.resolve()}", *after, "-map", "0:a:0", "-vn", "-sn", "-dn",
        "-af", "aresample=async=1:first_pts=0", "-t", f"{max_s:.6f}", "-ar", str(rate), "-ac", str(channels),
        "-f", "f32le", "pipe:1",
    ]
    align = 4 * channels
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors)
        timed_out = threading.Event()
        watchdog = threading.Timer(_DECODE_TIMEOUT_S, lambda: (timed_out.set(), process.kill()))
        watchdog.start()
        try:
            assert process.stdout is not None
            while True:
                raw = process.stdout.read(BLOCK_FRAMES * align)
                frames = len(raw) // align
                if frames == 0:
                    break
                yield _decode(raw[: frames * align], _FLOAT, 32, info).reshape(-1, channels)
            process.wait()
            if timed_out.is_set():
                raise ValidationError("audio_decode_error", f"ffmpeg: stopped at the {_DECODE_TIMEOUT_S:g} s time limit.")
            if process.returncode != 0:
                errors.seek(0)
                lines = errors.read().decode("utf-8", "replace").strip().splitlines()
                raise ValidationError("audio_decode_error", f"ffmpeg: {lines[-1] if lines else 'unknown error'}")
        finally:
            watchdog.cancel()
            if process.poll() is None:
                process.kill()
                process.wait()


def open_audio(
    path: Path, start_s: float, max_s: float, *, force_ffmpeg: bool = False
) -> tuple[dict[str, Any], Iterator[np.ndarray]]:
    """Facts about the first audio stream and an iterator over ``(frames, channels)`` float blocks."""
    if not path.is_file():
        raise ValidationError("audio_not_found", f"--audio must be an existing file: {path}")
    header = None if force_ffmpeg else _wav_header(path)
    if header is not None:
        _check(header["rate"], header["channels"])
        info = {
            "file": path.name, "read_by": "native WAV reader",
            "codec": f"pcm {'float' if header['tag'] == _FLOAT else 'int'}{header['bits']}",
            "sample_rate": header["rate"], "channels": header["channels"], "channel_layout": header["layout"],
            "duration_s": round(header["frames"] / header["rate"], 6), "start_time_s": 0.0,
            "lossy_codec": False, "truncated_file": header["truncated"], "non_finite_samples": 0,
        }
        return info, _wav_blocks(path, header, start_s, max_s, info)

    from via.analyzers.media_probe import probe_audio

    info = probe_audio(path)
    _check(info["sample_rate"], info["channels"])
    info = {"file": path.name, "read_by": "ffmpeg", **info}
    info["non_finite_samples"] = 0
    return info, _ffmpeg_blocks(path, info["sample_rate"], info["channels"], start_s, max_s, info)
