"""HDR image verifier: pure-Python PNG HDR chunk parser, PQ/HLG EOTF nits, and wide-gamut check."""

from __future__ import annotations

import math
import struct
import warnings
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

# ITU-R BT.2408 HDR Reference White luminance (cd/m^2 = nits)
REFERENCE_WHITE_NITS = 203.0

# A colour counts as outside sRGB only when it is lit enough to be seen and clearly past the edge. With a floor of
# 0.05 nits and a margin of 0.001, 10% of an SDR game re-encoded as HDR counted; with these two, at most 0.12% did.
GAMUT_FLOOR_NITS = 1.0
GAMUT_MARGIN = 0.05

# SMPTE ST 2084 / ITU-R BT.2100 PQ EOTF constants
_PQ_M1 = 2610.0 / 16384.0
_PQ_M2 = (2523.0 / 4096.0) * 128.0
_PQ_C1 = 3424.0 / 4096.0
_PQ_C2 = (2413.0 / 4096.0) * 32.0
_PQ_C3 = (2392.0 / 4096.0) * 32.0

# ARIB STD-B67 / ITU-R BT.2100 HLG constants (reference display Lw=1000 nits, gamma=1.2)
_HLG_A = 0.17883277
_HLG_B = 1.0 - 4.0 * _HLG_A
_HLG_C = 0.5 - _HLG_A * math.log(4.0 * _HLG_A)
_HLG_LW = 1000.0
_HLG_GAMMA = 1.2

# ITU-T H.273 CICP lookup tables
_CICP_PRIMARIES: dict[int, str] = {
    1: "BT.709/sRGB",
    4: "BT.470M",
    5: "BT.601-625",
    6: "BT.601-525",
    9: "BT.2020",
    11: "DCI-P3",
    12: "Display-P3",
}

_CICP_TRANSFERS: dict[int, str] = {
    1: "SDR",
    4: "SDR",
    5: "SDR",
    6: "SDR",
    8: "SDR",
    13: "SDR",
    14: "SDR",
    15: "SDR",
    16: "PQ",
    18: "HLG",
}

# Exact D65 linear RGB -> linear sRGB/Rec.709 3x3 conversion matrices
_M_BT2020_TO_SRGB = np.array(
    [
        [1.6604910, -0.5876411, -0.0728499],
        [-0.1245505, 1.1328999, -0.0083494],
        [-0.0181508, -0.1005789, 1.1187297],
    ],
    dtype=np.float64,
)

_M_DISPLAY_P3_TO_SRGB = np.array(
    [
        [1.2249401, -0.2249401, 0.0],
        [-0.0420569, 1.0420569, 0.0],
        [-0.0196376, -0.0786361, 1.0982737],
    ],
    dtype=np.float64,
)

_M_XYZ_TO_SRGB = np.array(
    [
        [3.24096994, -1.53738318, -0.49861076],
        [-0.96924364, 1.87596750, 0.04155506],
        [0.05563008, -0.20397696, 1.05697151],
    ],
    dtype=np.float64,
)

_LUMA_COEFFS: dict[str, tuple[float, float, float]] = {
    "BT.2020": (0.2627, 0.6780, 0.0593),
    "Display-P3": (0.2289746, 0.6917385, 0.0792869),
    "DCI-P3": (0.2094917, 0.7215953, 0.0689131),
    "BT.709/sRGB": (0.2126390, 0.7151687, 0.0721923),
}

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_JXR_SIGNATURES = (b"II\xbc\x01", b"MM\x01\xbc")


def _safe_float(val: float | None, ndigits: int = 2) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _parse_icc_profile_bytes(icc_bytes: bytes) -> dict[str, Any]:
    """Extract description and optional ICC v4.4 `cicp` tag from raw ICC profile bytes."""
    info: dict[str, Any] = {"description": None, "cicp": None}
    if len(icc_bytes) < 132:
        return info

    try:
        tag_count = struct.unpack(">I", icc_bytes[128:132])[0]
    except struct.error:
        return info

    if tag_count > 512:
        return info

    for i in range(tag_count):
        base = 132 + i * 12
        if base + 12 > len(icc_bytes):
            break
        sig, offset, size = struct.unpack(">4sII", icc_bytes[base : base + 12])
        if offset + size > len(icc_bytes):
            continue
        payload = icc_bytes[offset : offset + size]

        if sig == b"cicp" and len(payload) >= 12 and payload[:4] == b"cicp":
            prim, trc, mat, full = struct.unpack(">BBBB", payload[8:12])
            info["cicp"] = {
                "primaries": int(prim),
                "transfer": int(trc),
                "matrix": int(mat),
                "full_range": int(full),
            }
        elif sig == b"desc" and info["description"] is None:
            if payload[:4] == b"desc" and len(payload) >= 12:
                str_len = struct.unpack(">I", payload[8:12])[0]
                if 0 < str_len <= len(payload) - 12:
                    info["description"] = payload[12 : 12 + str_len].rstrip(b"\x00").decode(
                        "latin-1", errors="replace"
                    )
            elif payload[:4] == b"mluc" and len(payload) >= 28:
                rec_count = struct.unpack(">I", payload[8:12])[0]
                if rec_count >= 1:
                    rec_len, rec_off = struct.unpack(">II", payload[20:28])
                    if rec_off + rec_len <= len(payload):
                        info["description"] = payload[rec_off : rec_off + rec_len].decode(
                            "utf-16-be", errors="replace"
                        ).rstrip("\x00")

    return info


def _parse_png_chunks(raw: bytes) -> dict[str, Any]:
    """Pure-Python PNG chunk parser for IHDR, cICP, iCCP, mDCv, cLLi, sRGB, gAMA, cHRM, and IDAT."""
    meta: dict[str, Any] = {
        "width": None,
        "height": None,
        "bit_depth": None,
        "color_type": None,
        "interlace": None,
        "cicp": None,
        "mdcv": None,
        "clli": None,
        "srgb_intent": None,
        "gamma": None,
        "chrm": None,
        "icc_name": None,
        "icc_info": None,
        "idat_chunks": [],
    }

    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > n:
            break
        data = raw[data_start:data_end]
        pos = data_end + 4

        if ctype == b"IHDR" and len(data) >= 13:
            w, h, bd, ct, _comp, _filt, interlace = struct.unpack(">IIBBBBB", data[:13])
            meta["width"] = int(w)
            meta["height"] = int(h)
            meta["bit_depth"] = int(bd)
            meta["color_type"] = int(ct)
            meta["interlace"] = int(interlace)
        elif ctype == b"cICP" and len(data) >= 4:
            prim, trc, mat, full = struct.unpack(">BBBB", data[:4])
            meta["cicp"] = {
                "primaries": int(prim),
                "transfer": int(trc),
                "matrix": int(mat),
                "full_range": int(full),
            }
        elif ctype == b"mDCv" and len(data) >= 24:
            rx, ry, gx, gy, bx, by, wx, wy, max_lum, min_lum = struct.unpack(">HHHHHHHHII", data[:24])
            meta["mdcv"] = {
                "primaries": {
                    "r": [round(rx / 50000.0, 5), round(ry / 50000.0, 5)],
                    "g": [round(gx / 50000.0, 5), round(gy / 50000.0, 5)],
                    "b": [round(bx / 50000.0, 5), round(by / 50000.0, 5)],
                },
                "white_point": [round(wx / 50000.0, 5), round(wy / 50000.0, 5)],
                "max_luminance_nits": _safe_float(max_lum / 10000.0, ndigits=2),
                "min_luminance_nits": _safe_float(min_lum / 10000.0, ndigits=6),
            }
        elif ctype == b"cLLi" and len(data) >= 8:
            max_cll_raw, max_fall_raw = struct.unpack(">II", data[:8])
            meta["clli"] = {
                "max_cll": _safe_float(max_cll_raw / 10000.0, ndigits=2),
                "max_fall": _safe_float(max_fall_raw / 10000.0, ndigits=2),
            }
        elif ctype == b"sRGB" and len(data) >= 1:
            meta["srgb_intent"] = int(data[0])
        elif ctype == b"gAMA" and len(data) >= 4:
            meta["gamma"] = round(struct.unpack(">I", data[:4])[0] / 100000.0, 5)
        elif ctype == b"cHRM" and len(data) >= 32:
            wx, wy, rx, ry, gx, gy, bx, by = struct.unpack(">8I", data[:32])
            meta["chrm"] = {
                "white_point": [round(wx / 100000.0, 5), round(wy / 100000.0, 5)],
                "r": [round(rx / 100000.0, 5), round(ry / 100000.0, 5)],
                "g": [round(gx / 100000.0, 5), round(gy / 100000.0, 5)],
                "b": [round(bx / 100000.0, 5), round(by / 100000.0, 5)],
            }
        elif ctype == b"iCCP":
            nul = data.find(b"\x00")
            if nul >= 0 and nul + 2 <= len(data):
                meta["icc_name"] = data[:nul].decode("latin-1", errors="replace")
                comp_method = data[nul + 1]
                if comp_method == 0:
                    try:
                        icc_raw = zlib.decompress(data[nul + 2 :])
                        meta["icc_info"] = _parse_icc_profile_bytes(icc_raw)
                    except zlib.error:
                        pass
        elif ctype == b"IDAT":
            meta["idat_chunks"].append(data)
        elif ctype == b"IEND":
            break

    return meta


def _decode_png_16bit_rgb_float(meta: dict[str, Any]) -> tuple[np.ndarray | None, str | None]:
    """Decode non-interlaced 16-bit PNG IDAT directly to float32 RGB in [0, 1] without Pillow's 8-bit truncation."""
    w = meta.get("width")
    h = meta.get("height")
    bd = meta.get("bit_depth")
    ct = meta.get("color_type")
    interlace = meta.get("interlace")
    idat_chunks = meta.get("idat_chunks") or []

    if bd != 16 or interlace != 0 or not w or not h or not idat_chunks:
        return None, None

    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if ct not in channels_map:
        return None, None
    channels = channels_map[ct]
    bpp = channels * 2  # 2 bytes per channel for 16-bit
    stride = w * bpp

    try:
        raw_scanlines = zlib.decompress(b"".join(idat_chunks))
    except zlib.error as exc:
        return None, f"16-bit PNG IDAT decompression failed: {exc}"

    expected = h * (1 + stride)
    if len(raw_scanlines) < expected:
        return None, "16-bit PNG IDAT stream is truncated."

    buf = np.frombuffer(raw_scanlines[:expected], dtype=np.uint8).reshape(h, 1 + stride)
    filters = buf[:, 0]
    data = buf[:, 1:]

    # Fast vectorized path when all scanlines use Filter 0 (None)
    if np.all(filters == 0):
        recon_bytes = np.ascontiguousarray(data)
    elif np.all((filters == 0) | (filters == 1) | (filters == 2)):
        # Vectorized row-by-row for None / Sub / Up filters
        recon_bytes = np.empty((h, stride), dtype=np.uint8)
        prev = np.zeros(stride, dtype=np.uint8)
        for y in range(h):
            ft = int(filters[y])
            row = data[y]
            if ft == 0:
                cur = row
            elif ft == 1:
                cur = (np.cumsum(row.reshape(-1, bpp).astype(np.uint16), axis=0) & 0xFF).astype(np.uint8).ravel()
            else:
                cur = ((row.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
            recon_bytes[y] = cur
            prev = cur
    else:
        # Filters 3 (Average) / 4 (Paeth): exact 16-bit decode up to 512k pixels, else fall back to Pillow
        if w * h > 524_288:
            return None, (
                "Large 16-bit PNG uses Average/Paeth scanline filtering; fell back to Pillow 8-bit "
                "pixel decoding for speed (metadata and transfer function remain exact)."
            )
        recon_bytes = np.empty((h, stride), dtype=np.uint8)
        prev_ba = bytearray(stride)
        for y in range(h):
            ft = int(filters[y])
            row_ba = bytearray(data[y].tobytes())
            if ft == 0:
                cur_ba = row_ba
            elif ft == 1:
                cur_ba = bytearray(stride)
                for i in range(stride):
                    a = cur_ba[i - bpp] if i >= bpp else 0
                    cur_ba[i] = (row_ba[i] + a) & 0xFF
            elif ft == 2:
                cur_ba = bytearray((row_ba[i] + prev_ba[i]) & 0xFF for i in range(stride))
            elif ft == 3:
                cur_ba = bytearray(stride)
                for i in range(stride):
                    a = cur_ba[i - bpp] if i >= bpp else 0
                    b = prev_ba[i]
                    cur_ba[i] = (row_ba[i] + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                cur_ba = bytearray(stride)
                for i in range(stride):
                    a = cur_ba[i - bpp] if i >= bpp else 0
                    b = prev_ba[i]
                    c = prev_ba[i - bpp] if i >= bpp else 0
                    p = a + b - c
                    pa = abs(p - a)
                    pb = abs(p - b)
                    pc = abs(p - c)
                    pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                    cur_ba[i] = (row_ba[i] + pr) & 0xFF
            else:
                return None, f"Unsupported PNG filter type {ft}."
            recon_bytes[y] = np.frombuffer(cur_ba, dtype=np.uint8)
            prev_ba = cur_ba

    u16 = np.frombuffer(recon_bytes.tobytes(), dtype=">u2").reshape(h, w, channels)
    if channels == 1:
        rgb16 = np.repeat(u16, 3, axis=2)
    elif channels == 2:
        rgb16 = np.repeat(u16[:, :, :1], 3, axis=2)
    else:
        rgb16 = u16[:, :, :3]

    return (rgb16.astype(np.float32) / np.float32(65535.0)), None


def _parse_isobmff_hdr_boxes(raw: bytes) -> dict[str, Any]:
    """Lightweight pure-Python ISOBMFF box scanner for AVIF/HEIF (`colr` nclx, `clli`, `mdcv`, `pixi`)."""
    info: dict[str, Any] = {"cicp": None, "clli": None, "mdcv": None, "bit_depth": None}
    n = len(raw)

    # Scan for well-known box signatures directly in header region (first 256 KB covers meta boxes)
    head = raw[: min(n, 262_144)]

    # colr box with nclx: [size:4][b'colr'][b'nclx'][prim:2][trc:2][mat:2][full:1]
    idx = 0
    while True:
        pos = head.find(b"colrnclx", idx)
        if pos < 0 or pos + 15 > len(head):
            break
        prim, trc, mat, full_byte = struct.unpack(">HHHB", head[pos + 8 : pos + 15])
        info["cicp"] = {
            "primaries": int(prim),
            "transfer": int(trc),
            "matrix": int(mat),
            "full_range": int((full_byte >> 7) & 1),
        }
        break

    # clli box: [size:4][b'clli'][max_cll:2][max_fall:2] (CTA-861.3 integer nits)
    pos = head.find(b"clli")
    if pos >= 4 and pos + 8 <= len(head):
        box_size = struct.unpack(">I", head[pos - 4 : pos])[0]
        if box_size == 12:
            max_cll, max_fall = struct.unpack(">HH", head[pos + 4 : pos + 8])
            info["clli"] = {"max_cll": float(max_cll), "max_fall": float(max_fall)}

    # pixi box: [size:4][b'pixi'][ver+flags:4][num_channels:1][bits_per_channel...]
    pos = head.find(b"pixi")
    if pos >= 4 and pos + 10 <= len(head):
        box_size = struct.unpack(">I", head[pos - 4 : pos])[0]
        if 10 <= box_size <= 24:
            num_ch = head[pos + 8]
            if 1 <= num_ch <= 4 and pos + 9 + num_ch <= len(head):
                bits = list(head[pos + 9 : pos + 9 + num_ch])
                if all(8 <= b <= 16 for b in bits):
                    info["bit_depth"] = int(max(bits))

    return info


def _detect_container_format(path: Path, raw_head: bytes) -> str:
    """Detect image container from magic bytes first, then file extension."""
    if raw_head.startswith(_PNG_SIGNATURE):
        return "PNG"
    if len(raw_head) >= 12 and raw_head[4:8] == b"ftyp":
        brand = raw_head[8:12]
        if brand in (b"avif", b"avis"):
            return "AVIF"
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"):
            return "HEIF"
    if raw_head[:4] in _JXR_SIGNATURES:
        return "JXR"
    if raw_head.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if raw_head.startswith(b"RIFF") and raw_head[8:12] == b"WEBP":
        return "WEBP"
    if raw_head[:4] in (b"II*\x00", b"MM\x00*"):
        return "TIFF"

    ext = path.suffix.lower().lstrip(".")
    ext_map = {
        "png": "PNG",
        "avif": "AVIF",
        "heif": "HEIF",
        "heic": "HEIF",
        "jxr": "JXR",
        "wdp": "JXR",
        "hdp": "JXR",
        "jpg": "JPEG",
        "jpeg": "JPEG",
        "webp": "WEBP",
        "tif": "TIFF",
        "tiff": "TIFF",
    }
    return ext_map.get(ext, "UNKNOWN")


def _infer_primaries_from_chrm(chrm: dict[str, Any] | None) -> str | None:
    """Match cHRM/mDCv chromaticities against standard BT.2020, Display-P3, or BT.709/sRGB."""
    if not chrm:
        return None
    r = chrm.get("r")
    g = chrm.get("g")
    b = chrm.get("b")
    if not (r and g and b):
        return None
    targets = {
        "BT.2020": ((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)),
        "Display-P3": ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)),
        "BT.709/sRGB": ((0.640, 0.330), (0.300, 0.600), (0.150, 0.060)),
    }
    for name, (tr, tg, tb) in targets.items():
        if (
            abs(r[0] - tr[0]) < 0.015
            and abs(r[1] - tr[1]) < 0.015
            and abs(g[0] - tg[0]) < 0.015
            and abs(g[1] - tg[1]) < 0.015
            and abs(b[0] - tb[0]) < 0.015
            and abs(b[1] - tb[1]) < 0.015
        ):
            return name
    return "Custom"


def _infer_from_icc_name(name: str | None) -> tuple[str | None, str | None]:
    """Infer (transfer_function, color_primaries) hints from an ICC profile name/description."""
    if not name:
        return None, None
    low = name.lower()
    transfer: str | None = None
    primaries: str | None = None

    if "pq" in low or "2084" in low or "st2084" in low:
        transfer = "PQ"
    elif "hlg" in low or "std-b67" in low or "b67" in low:
        transfer = "HLG"
    elif "srgb" in low or "rec709" in low or "bt709" in low or "bt.709" in low:
        transfer = "SDR"

    if "2020" in low or "2100" in low:
        primaries = "BT.2020"
    elif "display p3" in low or "display-p3" in low or "p3" in low:
        primaries = "Display-P3"
    elif "srgb" in low or "709" in low:
        primaries = "BT.709/sRGB"

    return transfer, primaries


def _custom_primaries_to_srgb_matrix(chrm: dict[str, Any]) -> np.ndarray | None:
    """Compute linear RGB -> linear sRGB matrix from chromaticity coordinates."""
    try:
        rx, ry = chrm["r"]
        gx, gy = chrm["g"]
        bx, by = chrm["b"]
        wx, wy = chrm["white_point"]
        if min(ry, gy, by, wy) <= 1e-6:
            return None
        prim_xyz = np.array(
            [
                [rx / ry, gx / gy, bx / by],
                [1.0, 1.0, 1.0],
                [(1.0 - rx - ry) / ry, (1.0 - gx - gy) / gy, (1.0 - bx - by) / by],
            ],
            dtype=np.float64,
        )
        white_xyz = np.array([wx / wy, 1.0, (1.0 - wx - wy) / wy], dtype=np.float64)
        s_vec = np.linalg.solve(prim_xyz, white_xyz)
        rgb_to_xyz = prim_xyz * s_vec[None, :]
        return _M_XYZ_TO_SRGB @ rgb_to_xyz
    except (KeyError, ValueError, np.linalg.LinAlgError):
        return None


def _pq_eotf_nits(rgb_norm: np.ndarray) -> np.ndarray:
    """SMPTE ST 2084 / BT.2100 PQ EOTF converting normalized [0, 1] RGB to linear cd/m^2 (nits)."""
    e = np.clip(rgb_norm.astype(np.float64), 0.0, 1.0)
    e_pow = np.power(e, 1.0 / _PQ_M2)
    num = np.maximum(e_pow - _PQ_C1, 0.0)
    den = np.maximum(_PQ_C2 - _PQ_C3 * e_pow, 1e-12)
    linear = np.power(num / den, 1.0 / _PQ_M1)
    return 10000.0 * linear


def _hlg_eotf_nits(rgb_norm: np.ndarray, luma_coeffs: tuple[float, float, float]) -> np.ndarray:
    """ARIB STD-B67 / BT.2100 HLG EOTF converting normalized [0, 1] RGB to display linear nits."""
    e = np.clip(rgb_norm.astype(np.float64), 0.0, 1.0)
    low = (e * e) / 3.0
    high = (np.exp((e - _HLG_C) / _HLG_A) + _HLG_B) / 12.0
    scene_lin = np.where(e <= 0.5, low, high)

    kr, kg, kb = luma_coeffs
    ys = kr * scene_lin[:, :, 0] + kg * scene_lin[:, :, 1] + kb * scene_lin[:, :, 2]
    ootf_gain = np.zeros_like(ys)
    pos = ys > 0.0
    ootf_gain[pos] = _HLG_LW * np.power(ys[pos], _HLG_GAMMA - 1.0)
    return scene_lin * ootf_gain[:, :, None]


def _compute_hdr_pixel_metrics(
    rgb_norm: np.ndarray,
    transfer: str,
    color_primaries: str | None,
    chrm_fallback: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute peak/p99 nits, >203 nit percentage, CTA-861.3 MaxCLL/MaxFALL, and wide-gamut %."""
    prim_key = color_primaries if color_primaries in _LUMA_COEFFS else "BT.2020"
    luma_coeffs = _LUMA_COEFFS[prim_key]

    if transfer == "PQ":
        rgb_nits = _pq_eotf_nits(rgb_norm)
    else:
        rgb_nits = _hlg_eotf_nits(rgb_norm, luma_coeffs)

    kr, kg, kb = luma_coeffs
    y_nits = kr * rgb_nits[:, :, 0] + kg * rgb_nits[:, :, 1] + kb * rgb_nits[:, :, 2]
    y_flat = y_nits.ravel()

    peak_nits = float(y_flat.max()) if y_flat.size > 0 else 0.0
    p99_nits = float(np.percentile(y_flat, 99.0)) if y_flat.size > 0 else 0.0
    above_ref_white_pct = (
        100.0 * float(np.sum(y_flat > REFERENCE_WHITE_NITS)) / float(y_flat.size)
        if y_flat.size > 0
        else 0.0
    )

    # CTA-861.3 MaxCLL = max over pixels of max(R, G, B) in nits; MaxFALL = mean over pixels of max(R, G, B)
    max_rgb_nits = np.max(rgb_nits, axis=2)
    measured_max_cll = float(max_rgb_nits.max()) if max_rgb_nits.size > 0 else 0.0
    measured_max_fall = float(max_rgb_nits.mean()) if max_rgb_nits.size > 0 else 0.0

    # Wide-gamut chromaticity outside sRGB triangle check:
    # A linear color is outside sRGB chromaticity iff any linear sRGB component is < -eps * max(sRGB)
    if color_primaries == "BT.709/sRGB":
        wide_gamut_pct = 0.0
    else:
        if color_primaries == "BT.2020":
            mat = _M_BT2020_TO_SRGB
        elif color_primaries == "Display-P3":
            mat = _M_DISPLAY_P3_TO_SRGB
        elif chrm_fallback is not None:
            mat = _custom_primaries_to_srgb_matrix(chrm_fallback)
        else:
            mat = _M_BT2020_TO_SRGB  # BT.2100 PQ/HLG default primaries when unspecified

        if mat is None or y_flat.size == 0:
            wide_gamut_pct = 0.0
        else:
            flat_rgb = rgb_nits.reshape(-1, 3)
            srgb_lin = flat_rgb @ mat.T
            min_comp = np.min(srgb_lin, axis=1)
            max_comp = np.max(srgb_lin, axis=1)
            outside = (y_flat >= GAMUT_FLOOR_NITS) & (min_comp < (-GAMUT_MARGIN * np.maximum(max_comp, 1e-6)))
            wide_gamut_pct = 100.0 * float(np.sum(outside)) / float(y_flat.size)

    return {
        "peak_nits": _safe_float(peak_nits, ndigits=2),
        "p99_nits": _safe_float(p99_nits, ndigits=2),
        "above_reference_white_pct": _safe_float(above_ref_white_pct, ndigits=2),
        "wide_gamut_outside_srgb_pct": _safe_float(wide_gamut_pct, ndigits=2),
        "measured_max_cll": _safe_float(measured_max_cll, ndigits=2),
        "measured_max_fall": _safe_float(measured_max_fall, ndigits=2),
    }


def _try_decode_optional_pixels(
    path: Path,
    fmt: str,
) -> tuple[np.ndarray | None, int | None, int | None, dict[str, Any] | None, str | None]:
    """Try decoding pixels via Pillow or optional imagecodecs.

    Returns (rgb_norm_f32, bit_depth_detected, pixel_precision_bits, icc_info, warning_or_error).
    """
    # Try Pillow first (suppress noisy Pillow AVIF/HEIF missing-plugin UserWarning since we report it cleanly)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with Image.open(path) as img:
                icc_raw = img.info.get("icc_profile")
                icc_info = _parse_icc_profile_bytes(icc_raw) if isinstance(icc_raw, (bytes, bytearray)) else None
                mode = img.mode
                if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                    arr = np.asarray(img, dtype=np.float32) / np.float32(65535.0)
                    rgb = np.stack([arr, arr, arr], axis=-1)
                    return rgb, 16, 16, icc_info, None
                if mode == "F":
                    arr = np.asarray(img, dtype=np.float32)
                    rgb = np.stack([arr, arr, arr], axis=-1)
                    return rgb, 32, 32, icc_info, None
                rgb_img = img.convert("RGB")
                arr = np.asarray(rgb_img, dtype=np.float32) / np.float32(255.0)
                return arr, 8, 8, icc_info, None
    except (UnidentifiedImageError, OSError):
        pass

    # Optional fallback via imagecodecs (especially for JXR / AVIF / HEIF)
    try:
        import imagecodecs  # type: ignore[import-not-found]

        raw_bytes = path.read_bytes()
        decoded = None
        if fmt == "JXR" and hasattr(imagecodecs, "jpegxr_decode"):
            decoded = imagecodecs.jpegxr_decode(raw_bytes)
        elif fmt == "AVIF" and hasattr(imagecodecs, "avif_decode"):
            decoded = imagecodecs.avif_decode(raw_bytes)
        elif fmt == "HEIF" and hasattr(imagecodecs, "heif_decode"):
            decoded = imagecodecs.heif_decode(raw_bytes)

        if decoded is not None:
            arr = np.asarray(decoded)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[:, :, :3]
            if arr.dtype == np.uint16:
                return arr.astype(np.float32) / np.float32(65535.0), 16, 16, None, None
            if arr.dtype == np.uint8:
                return arr.astype(np.float32) / np.float32(255.0), 8, 8, None, None
            if np.issubdtype(arr.dtype, np.floating):
                return arr.astype(np.float32), 32, 32, None, None
    except ImportError:
        pass
    except Exception as exc:
        return None, None, None, None, f"Optional imagecodecs decoder failed for {fmt}: {exc}"

    if fmt == "AVIF":
        return None, None, None, None, (
            "AVIF decoding is unavailable in this environment (install optional "
            "'pillow-avif-plugin' or 'imagecodecs' to decode AVIF pixels)."
        )
    if fmt == "HEIF":
        return None, None, None, None, (
            "HEIF decoding is unavailable in this environment (install optional "
            "'pillow-heif' or 'imagecodecs' to decode HEIF pixels)."
        )
    if fmt == "JXR":
        return None, None, None, None, (
            "JPEG XR (JXR) decoding is unavailable in this environment (install optional "
            "'imagecodecs' to decode JXR pixels)."
        )
    return None, None, None, None, f"Unable to decode image pixels for format '{fmt}'."


def hdr_state(result: dict[str, Any]) -> str:
    """One of four readings of an analysis: identified, indicated, sdr_identified or not_verifiable.

    *Indicated*: the file declares something that goes with HDR (a PQ or HLG tag, or content light or
    mastering metadata) but the pixels could not be turned into nits.
    """
    if result.get("hdr_status") == "verified_hdr":
        return "identified"
    if result.get("hdr_status") == "sdr_only":
        return "sdr_identified"
    declared = result.get("transfer_function") in ("PQ", "HLG")
    if declared or result.get("clli_metadata") or result.get("mastering_display"):
        return "indicated"
    return "not_verifiable"


def analyze_hdr(image_path: str | Path) -> dict[str, Any]:
    """Verify HDR transfer metadata, bit depth, luminance (nits), and wide-gamut usage.

    Supports pure-Python PNG chunk inspection (``IHDR``, ``cICP``, ``iCCP``, ``mDCv``, ``cLLi``,
    ``sRGB``, ``cHRM``) with native 16-bit PNG decoding, plus graceful handling of AVIF/HEIF/JXR
    and explicit ``unverifiable`` / ``sdr_only`` reporting for 8-bit SDR or untagged images.
    """
    path = Path(image_path)
    warnings_list: list[str] = []

    def _build_base(
        *,
        hdr_status: str,
        status_message: str,
        fmt: str = "UNKNOWN",
        bit_depth: int | None = None,
        transfer_function: str = "unverifiable",
        color_primaries: str | None = None,
        cicp: dict[str, Any] | None = None,
        mastering_display: dict[str, Any] | None = None,
        max_cll: float | None = None,
        max_fall: float | None = None,
        max_cll_source: str | None = None,
        clli_metadata: dict[str, Any] | None = None,
        peak_nits: float | None = None,
        p99_nits: float | None = None,
        above_reference_white_pct: float | None = None,
        wide_gamut_outside_srgb_pct: float | None = None,
        icc_profile_name: str | None = None,
        pixel_precision_bits: int | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "hdr_status": hdr_status,
            "status_message": status_message,
            "format": fmt,
            "bit_depth": bit_depth,
            "transfer_function": transfer_function,
            "color_primaries": color_primaries,
            "cicp": cicp,
            "mastering_display": mastering_display,
            "max_cll": max_cll,
            "max_fall": max_fall,
            "max_cll_source": max_cll_source,
            "clli_metadata": clli_metadata,
            "peak_nits": peak_nits,
            "p99_nits": p99_nits,
            "above_reference_white_pct": above_reference_white_pct,
            "reference_white_nits": REFERENCE_WHITE_NITS,
            "wide_gamut_outside_srgb_pct": wide_gamut_outside_srgb_pct,
            "icc_profile_name": icc_profile_name,
            "pixel_precision_bits": pixel_precision_bits,
            "warnings": warnings_list,
            "error": error,
        }

    if not path.exists() or not path.is_file():
        return _build_base(
            hdr_status="unverifiable",
            status_message="HDR unverifiable (não verificável): image file not found.",
            error=f"Image file not found: {path}",
        )

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        return _build_base(
            hdr_status="unverifiable",
            status_message="HDR unverifiable (não verificável): failed to read image file.",
            error=f"Failed to read file: {exc}",
        )

    if len(raw_bytes) < 8:
        return _build_base(
            hdr_status="unverifiable",
            status_message="HDR unverifiable (não verificável): file is empty or truncated.",
            error="Image file is too small to be valid.",
        )

    fmt = _detect_container_format(path, raw_bytes[:16])

    cicp: dict[str, Any] | None = None
    mdcv: dict[str, Any] | None = None
    clli: dict[str, Any] | None = None
    chrm: dict[str, Any] | None = None
    bit_depth: int | None = None
    pixel_precision_bits: int | None = None
    icc_name: str | None = None
    icc_info: dict[str, Any] | None = None
    explicit_srgb = False
    rgb_norm: np.ndarray | None = None

    if fmt == "PNG":
        png_meta = _parse_png_chunks(raw_bytes)
        bit_depth = png_meta["bit_depth"]
        cicp = png_meta["cicp"]
        mdcv = png_meta["mdcv"]
        clli = png_meta["clli"]
        chrm = png_meta["chrm"]
        icc_name = png_meta["icc_name"]
        icc_info = png_meta["icc_info"]
        explicit_srgb = png_meta["srgb_intent"] is not None

        if cicp is None and icc_info and icc_info.get("cicp"):
            cicp = icc_info["cicp"]

        # Decode true 16-bit PNG pixels natively when 16-bit
        if bit_depth == 16:
            rgb_norm, dec_warn = _decode_png_16bit_rgb_float(png_meta)
            if rgb_norm is not None:
                pixel_precision_bits = 16
            elif dec_warn:
                warnings_list.append(dec_warn)

        if rgb_norm is None:
            rgb_norm, pil_bd, pil_prec, pil_icc, dec_err = _try_decode_optional_pixels(path, fmt)
            if bit_depth is None:
                bit_depth = pil_bd
            pixel_precision_bits = pil_prec
            if icc_info is None and pil_icc is not None:
                icc_info = pil_icc
            if dec_err:
                warnings_list.append(dec_err)
    else:
        # AVIF / HEIF container metadata inspection even without decoder plugin
        if fmt in ("AVIF", "HEIF"):
            iso_meta = _parse_isobmff_hdr_boxes(raw_bytes)
            cicp = iso_meta["cicp"]
            clli = iso_meta["clli"]
            bit_depth = iso_meta["bit_depth"]

        rgb_norm, dec_bd, dec_prec, pil_icc, dec_err = _try_decode_optional_pixels(path, fmt)
        if bit_depth is None:
            bit_depth = dec_bd
        pixel_precision_bits = dec_prec
        if pil_icc is not None:
            icc_info = pil_icc
            if icc_name is None:
                icc_name = pil_icc.get("description")
            if cicp is None and pil_icc.get("cicp"):
                cicp = pil_icc["cicp"]
        if dec_err:
            warnings_list.append(dec_err)

    # Resolve transfer function and color primaries
    transfer_function = "unverifiable"
    color_primaries: str | None = None

    if cicp is not None:
        transfer_function = _CICP_TRANSFERS.get(cicp["transfer"], "unverifiable")
        color_primaries = _CICP_PRIMARIES.get(cicp["primaries"], f"CICP-{cicp['primaries']}")

    # Secondary inference from ICC profile description / name
    icc_desc = icc_info.get("description") if icc_info else None
    icc_trc, icc_prim = _infer_from_icc_name(icc_desc or icc_name)
    if transfer_function == "unverifiable" and icc_trc is not None:
        transfer_function = icc_trc
    if color_primaries is None and icc_prim is not None:
        color_primaries = icc_prim

    # Tertiary inference from explicit PNG sRGB / cHRM / mDCv chunks
    if explicit_srgb:
        if transfer_function == "unverifiable":
            transfer_function = "SDR"
        if color_primaries is None:
            color_primaries = "BT.709/sRGB"

    if color_primaries is None:
        color_primaries = _infer_primaries_from_chrm(chrm)
    if color_primaries is None and mdcv is not None:
        color_primaries = _infer_primaries_from_chrm(mdcv.get("primaries"))

    if icc_name is None and icc_desc is not None:
        icc_name = icc_desc

    # Case 1: Verified HDR transfer function (PQ or HLG)
    if transfer_function in ("PQ", "HLG"):
        if rgb_norm is None:
            return _build_base(
                hdr_status="unverifiable",
                status_message=(
                    f"HDR metadata ({transfer_function}) detected in {fmt}, but pixel data could not "
                    "be decoded — luminance (nits) is unverifiable (não verificável)."
                ),
                fmt=fmt,
                bit_depth=bit_depth,
                transfer_function=transfer_function,
                color_primaries=color_primaries,
                cicp=cicp,
                mastering_display=mdcv,
                max_cll=clli["max_cll"] if clli else None,
                max_fall=clli["max_fall"] if clli else None,
                max_cll_source="metadata" if clli else None,
                clli_metadata=clli,
                icc_profile_name=icc_name,
                pixel_precision_bits=None,
                error=warnings_list[-1] if warnings_list else "Pixel decoding unavailable.",
            )

        if bit_depth is not None and bit_depth < 10:
            warnings_list.append(
                f"HDR transfer ({transfer_function}) declared on {bit_depth}-bit image: "
                "sub-10-bit HDR suffers from coarse luminance quantization and banding."
            )

        if color_primaries is None:
            color_primaries = "BT.2020"
            warnings_list.append(
                "Color primaries were not explicitly tagged; assumed BT.2020 (BT.2100 default) "
                "for luminance and gamut calculations."
            )

        chrm_ref = chrm if chrm is not None else (
            {
                "r": mdcv["primaries"]["r"],
                "g": mdcv["primaries"]["g"],
                "b": mdcv["primaries"]["b"],
                "white_point": mdcv["white_point"],
            }
            if mdcv is not None
            else None
        )
        metrics = _compute_hdr_pixel_metrics(rgb_norm, transfer_function, color_primaries, chrm_ref)

        if clli is not None and clli.get("max_cll") is not None:
            max_cll_out = clli["max_cll"]
            max_fall_out = clli["max_fall"]
            cll_src = "metadata"
        else:
            max_cll_out = metrics["measured_max_cll"]
            max_fall_out = metrics["measured_max_fall"]
            cll_src = "measured"

        return _build_base(
            hdr_status="verified_hdr",
            status_message=(
                f"Verified HDR ({transfer_function}, {color_primaries}, "
                f"{bit_depth or pixel_precision_bits or '?'}-bit): peak {metrics['peak_nits']} nits, "
                f"{metrics['above_reference_white_pct']}% above {int(REFERENCE_WHITE_NITS)} nits reference white."
            ),
            fmt=fmt,
            bit_depth=bit_depth,
            transfer_function=transfer_function,
            color_primaries=color_primaries,
            cicp=cicp,
            mastering_display=mdcv,
            max_cll=max_cll_out,
            max_fall=max_fall_out,
            max_cll_source=cll_src,
            clli_metadata=clli,
            peak_nits=metrics["peak_nits"],
            p99_nits=metrics["p99_nits"],
            above_reference_white_pct=metrics["above_reference_white_pct"],
            wide_gamut_outside_srgb_pct=metrics["wide_gamut_outside_srgb_pct"],
            icc_profile_name=icc_name,
            pixel_precision_bits=pixel_precision_bits,
            error=None,
        )

    # Case 2: Explicit 8-bit SDR (e.g., sRGB PNG / sRGB ICC / CICP transfer=1 or 13)
    if transfer_function == "SDR" and (bit_depth is None or bit_depth <= 8):
        return _build_base(
            hdr_status="sdr_only",
            status_message=(
                "SDR-only 8-bit image (explicit sRGB/Rec.709 transfer): HDR luminance in nits is "
                "unverifiable (não verificável — imagem SDR sem curva HDR PQ/HLG)."
            ),
            fmt=fmt,
            bit_depth=bit_depth,
            transfer_function="SDR",
            color_primaries=color_primaries or "BT.709/sRGB",
            cicp=cicp,
            mastering_display=mdcv,
            clli_metadata=clli,
            icc_profile_name=icc_name,
            pixel_precision_bits=pixel_precision_bits,
        )

    # Case 3: Missing HDR transfer metadata (untagged 8-bit/16-bit image, or undecodable container)
    if rgb_norm is None:
        reason = warnings_list[-1] if warnings_list else f"Unable to decode {fmt} image."
        msg = f"HDR unverifiable (não verificável): {reason}"
        err_out: str | None = reason
    else:
        bd_label = f"{bit_depth}-bit " if bit_depth is not None else ""
        msg = (
            f"HDR unverifiable (não verificável): {bd_label}{fmt} image lacks verified HDR "
            "transfer metadata (no PQ ST 2084 or HLG ARIB STD-B67 CICP/ICC tags)."
        )
        err_out = None

    return _build_base(
        hdr_status="unverifiable",
        status_message=msg,
        fmt=fmt,
        bit_depth=bit_depth,
        transfer_function=transfer_function,
        color_primaries=color_primaries,
        cicp=cicp,
        mastering_display=mdcv,
        clli_metadata=clli,
        icc_profile_name=icc_name,
        pixel_precision_bits=pixel_precision_bits,
        error=err_out,
    )
