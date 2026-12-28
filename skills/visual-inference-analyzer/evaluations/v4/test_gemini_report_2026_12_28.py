"""Problems an agent reported while using 5.10.0 in the field on 2026-12-28."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "analyze_visual_inference.py"
sys.path.insert(0, str(ROOT / "scripts"))

from via.analyzers import hdr, hdr_video  # noqa: E402
from via.pipeline.steps import should_auto_check_hdr  # noqa: E402


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def _png(path: Path, pixels: np.ndarray, filters: np.ndarray, extra: bytes = b"") -> Path:
    """A 16-bit PNG with the filter of every row chosen by the test (the forward filters of the PNG spec)."""
    height, width, channels = pixels.shape
    bpp = channels * 2
    rows = np.frombuffer(pixels.astype(">u2").tobytes(), np.uint8).reshape(height, width, bpp).astype(np.int16)
    padded = np.zeros((height + 1, width + 1, bpp), np.int16)
    padded[1:, 1:] = rows
    a, b, c = padded[1:, :-1], padded[:-1, 1:], padded[:-1, :-1]
    pa, pb, pc = np.abs(b - c), np.abs(a - c), np.abs(a + b - 2 * c)
    paeth = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))
    predictions = np.stack([np.zeros_like(a), a, b, (a + b) // 2, paeth])
    filtered = ((rows - predictions[filters, np.arange(height)]) & 0xFF).astype(np.uint8)
    stream = b"".join(bytes([int(f)]) + filtered[y].tobytes() for y, f in enumerate(filters))
    colour = {1: 0, 3: 2, 4: 6}[channels]
    header = struct.pack(">IIBBBBB", width, height, 16, colour, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + extra + _chunk(b"IDAT", zlib.compress(stream, 1)) + _chunk(b"IEND", b""))
    return path


def _noise(height: int, width: int, channels: int = 3) -> np.ndarray:
    return np.random.default_rng(5).integers(0, 65536, (height, width, channels), dtype=np.uint16)


def _decoded(path: Path) -> np.ndarray:
    values, warning = hdr._decode_png_16bit_rgb_float(hdr._parse_png_chunks(path.read_bytes()))
    assert warning is None and values is not None
    return np.rint(values * 65535.0).astype(np.uint16)


@pytest.mark.parametrize("shape", [(1, 1, 3), (1, 17, 3), (17, 1, 3), (23, 31, 3), (31, 23, 4), (19, 29, 1)])
def test_every_png_filter_decodes_exactly(tmp_path: Path, shape: tuple[int, int, int]) -> None:
    pixels = _noise(*shape)
    filters = np.random.default_rng(1).integers(0, 5, shape[0])
    filters[0] = 4  # the slow filters must be present, also on the first row
    values = _decoded(_png(tmp_path / "a.png", pixels, filters))
    expected = np.repeat(pixels, 3, axis=2) if shape[2] == 1 else pixels[:, :, :3]
    assert np.array_equal(values, expected)


@pytest.mark.parametrize("filter_type", [3, 4])
def test_a_large_16_bit_png_keeps_16_bits(tmp_path: Path, filter_type: int) -> None:
    pixels = _noise(720, 1280)
    path = _png(tmp_path / "large.png", pixels, np.full(720, filter_type))
    assert np.array_equal(_decoded(path), pixels)


def test_an_unknown_png_filter_is_reported(tmp_path: Path) -> None:
    path = _png(tmp_path / "a.png", _noise(4, 4), np.zeros(4, int))
    meta = hdr._parse_png_chunks(path.read_bytes())
    stream = bytearray(zlib.decompress(b"".join(meta["idat_chunks"])))
    stream[0] = 7
    meta["idat_chunks"] = [zlib.compress(bytes(stream))]
    values, warning = hdr._decode_png_16bit_rgb_float(meta)
    assert values is None and "filter type 7" in warning


@pytest.mark.parametrize("names", [(b"cLLI", b"mDCV"), (b"cLLi", b"mDCv")])
def test_light_level_chunks_are_read_under_both_names(tmp_path: Path, names: tuple[bytes, bytes]) -> None:
    light = _chunk(names[0], struct.pack(">II", 4_000_000, 1_200_000))
    display = _chunk(names[1], struct.pack(">HHHHHHHHII", 35400, 14600, 8500, 39850, 6550, 2300, 15635, 16450, 10_000_000, 50))
    path = _png(tmp_path / "a.png", _noise(8, 8), np.zeros(8, int), light + display)
    meta = hdr._parse_png_chunks(path.read_bytes())
    assert meta["clli"] == {"max_cll": 400.0, "max_fall": 120.0}
    assert meta["mdcv"]["max_luminance_nits"] == 1000.0
    # an 8-bit PNG carrying only these chunks still triggers the HDR check
    small = tmp_path / "eight.png"
    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    small.write_bytes(b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header) + light + _chunk(b"IDAT", zlib.compress(b"\0\0\0\0")) + _chunk(b"IEND", b""))
    assert should_auto_check_hdr(small, {})


def _variable(count: int) -> list[float]:
    """Frame times of a clip that runs fast at first and then slowly."""
    return [round(i * 0.01 if i < count // 2 else (count // 2) * 0.01 + (i - count // 2) * 0.2, 6) for i in range(count)]


@pytest.mark.parametrize("stamps,samples", [
    ([i / 30 for i in range(36)], 36), ([i / 30 for i in range(36)], 200), ([i / 30 for i in range(40)], 36),
    ([i / 60 for i in range(600)], 12), (_variable(10), 36), (_variable(100), 36),
])
def test_no_sample_is_asked_past_the_last_frame(stamps: list[float], samples: int) -> None:
    times, _ = hdr_video._sample_times(stamps[-1] + 0.2, stamps, samples)
    found = [next(i for i, start in enumerate(stamps) if start >= seek - 1e-9) for seek, _ in times]
    assert [stamps[i] for i in found] == [reported for _, reported in times]
    if len(stamps) <= samples:
        assert found == list(range(len(stamps)))  # each frame exactly once


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_short_variable_rate_clip_reads_every_frame(tmp_path: Path) -> None:
    clip = tmp_path / "vfr.mkv"
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:size=64x64:rate=30", "-frames:v", "8",
         "-vf", "format=yuv420p10le,geq=lum=200+60*N:cb=512:cr=512,settb=1/1000,setpts=if(lt(N\\,4)\\,N*0.02\\,0.08+(N-4)*0.5)/TB",
         "-fps_mode", "vfr", "-enc_time_base", "1/1000", "-c:v", "ffv1", "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", str(clip)],
        capture_output=True, text=True, check=False,
    )
    if made.returncode:
        pytest.skip("this ffmpeg cannot write the test clip: " + made.stderr[-200:])
    done = subprocess.run([sys.executable, str(SCRIPT), "--video", str(clip), "--check-hdr"], capture_output=True, text=True, check=True)
    result = json.loads(done.stdout)["hdr"]
    assert result["sampled_frames"] == 8, result
    rows = result["frames"]
    assert [row["t_s"] for row in rows] == pytest.approx([0.0, 0.02, 0.04, 0.06, 0.08, 0.58, 1.08, 1.58], abs=0.002)
    brightness = [row["average_rgb_nits"] for row in rows]
    assert all(later > earlier for earlier, later in zip(brightness, brightness[1:]))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_a_36_frame_hdr_clip_gives_36_samples(tmp_path: Path) -> None:
    clip = tmp_path / "h.mp4"
    made = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30", "-frames:v", "36",
         "-vf", "format=yuv420p10le", "-c:v", "libx265", "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc",
         "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc", str(clip)],
        capture_output=True, check=False,
    )
    if made.returncode:
        pytest.skip("this ffmpeg cannot write HEVC 10-bit")
    done = subprocess.run([sys.executable, str(SCRIPT), "--video", str(clip), "--check-hdr", "--hdr-samples", "36"], capture_output=True, text=True, check=True)
    result = json.loads(done.stdout)["hdr"]
    assert result["sampled_frames"] == 36
    assert not any("could not be decoded" in note for note in result["warnings"])


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "a.png"
    Image.fromarray(np.random.default_rng(2).integers(0, 256, (72, 128, 3), np.uint8), "RGB").save(path)
    return path


@pytest.mark.parametrize("flag", ["--json-out", "--report"])
def test_a_dash_is_not_accepted_as_an_output_file(tmp_path: Path, flag: str) -> None:
    done = subprocess.run([sys.executable, str(SCRIPT), str(_image(tmp_path)), flag, "-", "--json"], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert done.returncode == 1
    assert json.loads(done.stdout)["error"]["code"] == "bad_output_path"
    assert not (tmp_path / "-").exists()


def test_the_two_entropy_figures_declare_their_scales(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, str(SCRIPT), str(_image(tmp_path)), "--analyzers", "all,tone", "--json"], capture_output=True, text=True, check=True)
    result = json.loads(done.stdout)["results"][0]
    assert result["tonal_and_light"]["entropy_scale"].startswith("0-8 bits")
    assert result["tone"]["entropy_scale"].startswith("0-6 bits")
