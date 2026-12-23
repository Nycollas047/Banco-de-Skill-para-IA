"""Radiograph / X-ray tonal, contrast, noise, and blur calibration reference (NOT medical diagnosis)."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from via.analyzers import gaussian_blur, sobel_gradients

MANDATORY_DISCLAIMER = (
    "NÃO É DIAGNÓSTICO MÉDICO — uso exclusivo para calibração de análise de tons, "
    "contraste, ruído e desfoque (NOT A MEDICAL DIAGNOSIS)."
)

NON_TRANSFERABLE_EXCLUDED: list[str] = [
    "color_temperature",
    "light_direction",
    "game_target_ranges",
]

NON_TRANSFERABLE_RATIONALE = (
    "X-ray / radiograph pixel intensities represent ionizing radiation attenuation (detector counts / "
    "radiodensity), NOT visible-light scene illumination, color temperature, light direction, or "
    "aesthetic game tonal targets."
)

# Standard DICOM PHI tag keywords checked for presence ONLY (values are NEVER read into output)
_DICOM_PHI_TAGS: tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "InstitutionName",
    "ReferringPhysicianName",
    "AccessionNumber",
    "StudyDate",
)

_PRIVACY_WARNINGS: tuple[str, ...] = (
    "Privacy/PHI reminder: use only properly anonymized public datasets and verify dataset license terms.",
    "Never commit patient radiographs or un-anonymized DICOM files to public repositories.",
    "Inspect pixel margins for burned-in text overlays (patient name/ID/date) that metadata scrubbers cannot remove.",
)

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _safe_float(val: float | None, ndigits: int = 4, *, lo: float | None = None, hi: float | None = None) -> float | None:
    """Return a JSON-safe rounded Python float or None if non-finite."""
    if val is None or not math.isfinite(val):
        return None
    v = float(val)
    if lo is not None and v < lo:
        v = lo
    if hi is not None and v > hi:
        v = hi
    out = round(v, ndigits)
    return 0.0 if out == 0.0 else out


def _is_dicom_file(path: Path, raw_head: bytes) -> bool:
    if len(raw_head) >= 132 and raw_head[128:132] == b"DICM":
        return True
    return path.suffix.lower() in (".dcm", ".dicom")


def _png_bit_depth_from_header(raw_head: bytes) -> tuple[int | None, int | None]:
    """Read PNG IHDR (bit_depth, color_type) directly from header bytes."""
    if len(raw_head) >= 26 and raw_head.startswith(_PNG_SIGNATURE) and raw_head[12:16] == b"IHDR":
        bit_depth = int(raw_head[24])
        color_type = int(raw_head[25])
        return bit_depth, color_type
    return None, None


def _decode_png_16bit_gray(raw: bytes) -> np.ndarray | None:
    """Decode non-interlaced 16-bit PNG directly to float32 grayscale in [0, 1] without 8-bit truncation."""
    if not raw.startswith(_PNG_SIGNATURE):
        return None

    pos = 8
    n = len(raw)
    w = h = bd = ct = interlace = None
    idat_parts: list[bytes] = []

    while pos + 12 <= n:
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        d0 = pos + 8
        d1 = d0 + length
        if d1 + 4 > n:
            break
        data = raw[d0:d1]
        pos = d1 + 4
        if ctype == b"IHDR" and len(data) >= 13:
            w, h, bd, ct, _, _, interlace = struct.unpack(">IIBBBBB", data[:13])
        elif ctype == b"IDAT":
            idat_parts.append(data)
        elif ctype == b"IEND":
            break

    if bd != 16 or interlace != 0 or not w or not h or not idat_parts:
        return None
    channels_map = {0: 1, 2: 3, 4: 2, 6: 4}
    if ct not in channels_map:
        return None
    ch = channels_map[ct]
    bpp = ch * 2
    stride = w * bpp

    try:
        uncomp = zlib.decompress(b"".join(idat_parts))
    except zlib.error:
        return None

    expected = h * (1 + stride)
    if len(uncomp) < expected:
        return None

    buf = np.frombuffer(uncomp[:expected], dtype=np.uint8).reshape(h, 1 + stride)
    filters = buf[:, 0]
    data_rows = buf[:, 1:]

    if np.all(filters == 0):
        recon = np.ascontiguousarray(data_rows)
    elif np.all((filters == 0) | (filters == 1) | (filters == 2)):
        recon = np.empty((h, stride), dtype=np.uint8)
        prev = np.zeros(stride, dtype=np.uint8)
        for y in range(h):
            ft = int(filters[y])
            row = data_rows[y]
            if ft == 0:
                cur = row
            elif ft == 1:
                cur = (np.cumsum(row.reshape(-1, bpp).astype(np.uint16), axis=0) & 0xFF).astype(np.uint8).ravel()
            else:
                cur = ((row.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
            recon[y] = cur
            prev = cur
    else:
        return None

    u16 = np.frombuffer(recon.tobytes(), dtype=">u2").reshape(h, w, ch)
    if ch == 1:
        gray = u16[:, :, 0].astype(np.float32) / np.float32(65535.0)
    elif ch == 2:
        gray = u16[:, :, 0].astype(np.float32) / np.float32(65535.0)
    else:
        rgb = u16[:, :, :3].astype(np.float32) / np.float32(65535.0)
        gray = (
            np.float32(0.2126) * rgb[:, :, 0]
            + np.float32(0.7152) * rgb[:, :, 1]
            + np.float32(0.0722) * rgb[:, :, 2]
        )
    return np.clip(gray, np.float32(0.0), np.float32(1.0))


def _load_dicom_radiograph(path: Path) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Load DICOM radiograph via optional pydicom with strict PHI-value isolation.

    Returns (payload_dict, error_code, error_message).
    """
    try:
        import pydicom  # type: ignore[import-not-found]
    except ImportError:
        return (
            None,
            "dependency_missing",
            "Optional dependency 'pydicom' is not installed; install 'pydicom' to inspect DICOM (.dcm) radiographs.",
        )

    try:
        ds = pydicom.dcmread(str(path))
    except Exception as exc:
        return None, "decode_error", f"Failed to parse DICOM file: {exc}"

    # PHI detection: record ONLY tag names, NEVER tag values!
    phi_detected: list[str] = []
    for tag_name in _DICOM_PHI_TAGS:
        elem = ds.get(tag_name, None)
        if elem is not None:
            val_str = str(elem).strip()
            if val_str:
                phi_detected.append(tag_name)

    try:
        px = ds.pixel_array
    except Exception as exc:
        return (
            {
                "phi_tags_detected": phi_detected,
                "phi_present": len(phi_detected) > 0,
                "phi_check_performed": True,
            },
            "pixel_decode_error",
            f"DICOM metadata read, but pixel_array decoding failed (compressed transfer syntax may require pylibjpeg/gdcm): {exc}",
        )

    arr = np.asarray(px)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):
            arr = arr[:, :, 0]
        else:
            # Multi-frame DICOM: take frame 0
            arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return None, "invalid_shape", f"Expected 2D grayscale radiograph pixel array, got shape {arr.shape}."

    bits_stored = int(getattr(ds, "BitsStored", 0) or 0)
    bits_allocated = int(getattr(ds, "BitsAllocated", 0) or 0)
    if bits_stored <= 0:
        if arr.dtype == np.uint8:
            bits_stored = 8
        elif arr.dtype in (np.uint16, np.int16):
            bits_stored = 16
        else:
            bits_stored = 16

    pixel_rep = int(getattr(ds, "PixelRepresentation", 0) or 0)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2") or "MONOCHROME2").upper()

    # Preserve full dynamic range in float32 normalized to sensor BitsStored
    f_arr = arr.astype(np.float32)
    max_code = float((1 << bits_stored) - 1) if 1 <= bits_stored <= 24 else 65535.0

    if pixel_rep == 1:
        # Signed integers: shift from [-2^(B-1), 2^(B-1)-1] into [0, 1]
        offset = float(1 << (bits_stored - 1)) if bits_stored > 1 else 0.0
        norm = np.clip((f_arr + np.float32(offset)) / np.float32(max(max_code, 1.0)), 0.0, 1.0)
    else:
        norm = np.clip(f_arr / np.float32(max(max_code, 1.0)), 0.0, 1.0)

    inverted_monochrome1 = False
    if photometric == "MONOCHROME1":
        # MONOCHROME1 encodes bright/dense as 0; invert to standard MONOCHROME2 polarity for consistent clipping metrics
        norm = np.float32(1.0) - norm
        inverted_monochrome1 = True

    return (
        {
            "gray_f32": norm.astype(np.float32),
            "source_bit_depth": bits_stored,
            "bits_allocated": bits_allocated or bits_stored,
            "photometric_interpretation": photometric,
            "monochrome1_inverted": inverted_monochrome1,
            "phi_tags_detected": phi_detected,
            "phi_present": len(phi_detected) > 0,
            "phi_check_performed": True,
        },
        None,
        None,
    )


def _load_raster_radiograph(path: Path, raw_bytes: bytes) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Load 16-bit or 8-bit grayscale PNG/TIFF radiograph preserving >8-bit precision in float32."""
    png_bd, png_ct = _png_bit_depth_from_header(raw_bytes[:32])
    if png_bd == 16 and png_ct in (2, 6):
        # Pillow silently truncates 16-bit RGB/RGBA PNG to 8-bit; decode true 16-bit natively first
        decoded_16 = _decode_png_16bit_gray(raw_bytes)
        if decoded_16 is not None:
            return (
                {
                    "gray_f32": decoded_16,
                    "format": "PNG",
                    "source_bit_depth": 16,
                    "color_mode": f"PNG16_CT{png_ct}",
                },
                None,
                None,
            )

    try:
        with Image.open(path) as img:
            fmt = (img.format or path.suffix.lstrip(".") or "UNKNOWN").upper()
            mode = img.mode
            if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                u16 = np.asarray(img, dtype=np.uint16)
                gray_f32 = u16.astype(np.float32) / np.float32(65535.0)
                src_bd = 16
            elif mode == "I":
                i32 = np.asarray(img, dtype=np.int32)
                mx = int(i32.max()) if i32.size > 0 else 65535
                if mx <= 255:
                    src_bd, denom = 8, 255.0
                elif mx <= 4095:
                    src_bd, denom = 12, 4095.0
                elif mx <= 16383:
                    src_bd, denom = 14, 16383.0
                else:
                    src_bd, denom = 16, 65535.0
                gray_f32 = np.clip(i32.astype(np.float32) / np.float32(denom), 0.0, 1.0)
            elif mode == "F":
                f_arr = np.asarray(img, dtype=np.float32)
                f_arr = np.nan_to_num(f_arr, nan=0.0, posinf=1.0, neginf=0.0)
                f_max = float(f_arr.max()) if f_arr.size > 0 else 1.0
                f_min = float(f_arr.min()) if f_arr.size > 0 else 0.0
                if f_max > 1.0 or f_min < 0.0:
                    span = max(f_max - f_min, 1e-6)
                    gray_f32 = np.clip((f_arr - np.float32(f_min)) / np.float32(span), 0.0, 1.0)
                else:
                    gray_f32 = np.clip(f_arr, 0.0, 1.0)
                src_bd = 32
            elif mode == "L":
                u8 = np.asarray(img, dtype=np.uint8)
                gray_f32 = u8.astype(np.float32) / np.float32(255.0)
                src_bd = 8
            else:
                rgb_img = img.convert("L")
                u8 = np.asarray(rgb_img, dtype=np.uint8)
                gray_f32 = u8.astype(np.float32) / np.float32(255.0)
                src_bd = png_bd if png_bd is not None else 8
    except (UnidentifiedImageError, OSError) as exc:
        return None, "decode_error", f"Unable to decode radiograph image: {exc}"

    if gray_f32.ndim != 2 or gray_f32.size == 0:
        return None, "invalid_shape", f"Decoded radiograph has invalid shape {gray_f32.shape}."

    return (
        {
            "gray_f32": gray_f32.astype(np.float32),
            "format": fmt,
            "source_bit_depth": int(src_bd),
            "color_mode": mode,
        },
        None,
        None,
    )


def _compute_immerkaer_noise_f32(gray: np.ndarray, grad_mag: np.ndarray) -> float:
    """Immerkaer (1996) separable 3x3 MAD noise sigma in normalized float32 [0, 1] units."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0

    v = gray[:-2, :] - np.float32(2.0) * gray[1:-1, :] + gray[2:, :]
    resp = np.abs(v[:, :-2] - np.float32(2.0) * v[:, 1:-1] + v[:, 2:])
    del v

    interior_g = grad_mag[1:-1, 1:-1]
    thr = float(np.percentile(interior_g, 85.0))
    non_edge = interior_g <= max(thr, 1e-4)
    if int(non_edge.sum()) >= max(64, int(0.35 * resp.size)):
        sample = resp[non_edge]
    else:
        sample = resp.ravel()

    if sample.size == 0:
        return 0.0
    mad = float(np.median(sample))
    return max(0.0, mad / (6.0 * 0.67448975))


def _compute_local_contrast_blocks(gray: np.ndarray) -> tuple[float, float, float, float]:
    """Compute local block contrast (p95-p05 and std) across a 16x16 adaptive grid."""
    h, w = gray.shape
    rows = max(1, min(16, h // 8 if h >= 16 else 1))
    cols = max(1, min(16, w // 8 if w >= 16 else 1))

    ranges: list[float] = []
    stds: list[float] = []
    for r in range(rows):
        y0 = int(round(r * h / rows))
        y1 = max(y0 + 1, int(round((r + 1) * h / rows)))
        for c in range(cols):
            x0 = int(round(c * w / cols))
            x1 = max(x0 + 1, int(round((c + 1) * w / cols)))
            patch = gray[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            p05, p95 = np.percentile(patch, [5.0, 95.0])
            ranges.append(float(p95 - p05))
            stds.append(float(patch.std(dtype=np.float64)))

    if not ranges:
        return 0.0, 0.0, 0.0, 0.0
    r_arr = np.asarray(ranges, dtype=np.float64)
    s_arr = np.asarray(stds, dtype=np.float64)
    return (
        float(r_arr.mean()),
        float(r_arr.std(ddof=0)),
        float(s_arr.mean()),
        float(s_arr.std(ddof=0)),
    )


def _compute_blur_and_sharpness_f32(gray: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Compute Sobel gradient sharpness, Laplacian variance, and edge-L2 re-blur score in [0, 1]."""
    gx, gy, grad_mag = sobel_gradients(gray)
    del gx, gy

    h, w = gray.shape
    if h >= 3 and w >= 3:
        lap = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - np.float32(4.0) * gray[1:-1, 1:-1]
        )
        lap_var = float(np.var(lap, dtype=np.float64))
    else:
        lap_var = 0.0

    grad_p95 = float(np.percentile(grad_mag, 95.0)) if grad_mag.size > 0 else 0.0
    orig_l2 = float(np.sum(grad_mag.astype(np.float64) ** 2, dtype=np.float64))

    if orig_l2 <= 1e-10 or h < 7 or w < 7:
        blur_score = 0.0
    else:
        # Re-blur with sigma=1.5 and measure L2 gradient energy retention on strong edges
        # (unlike L1 sum, L2 gradient energy drops sharply on crisp step edges and stays high on blurred edges).
        reblurred = gaussian_blur(gray, 1.5)
        _, _, blur_grad = sobel_gradients(reblurred)
        edge_thr = max(float(np.percentile(grad_mag, 85.0)), 1e-4)
        edge_mask = grad_mag >= edge_thr
        if int(edge_mask.sum()) >= 16:
            orig_e = float(np.sum(grad_mag[edge_mask].astype(np.float64) ** 2, dtype=np.float64))
            blur_e = float(np.sum(blur_grad[edge_mask].astype(np.float64) ** 2, dtype=np.float64))
        else:
            orig_e = orig_l2
            blur_e = float(np.sum(blur_grad.astype(np.float64) ** 2, dtype=np.float64))

        retention = math.sqrt(min(1.0, max(0.0, blur_e / max(orig_e, 1e-12))))
        # Sharp edges retain ~0.35-0.50 of L2 gradient energy under sigma=1.5; blurred edges retain ~0.80-0.96
        blur_score = min(1.0, max(0.0, (retention - 0.35) / (0.92 - 0.35)))

    return grad_p95, lap_var, blur_score, grad_mag


def analyze_radiograph_reference(
    path: str | Path,
    *,
    allow_8bit_downscale: bool = False,
) -> dict[str, Any]:
    """Analyze tonal range, contrast, noise, and blur on a grayscale radiograph for calibration ONLY.

    Strictly NOT a medical diagnostic tool. Preserves >8-bit dynamic range in normalized float32
    by default, checks DICOM PHI tag presence without ever exposing tag values, and explicitly
    excludes non-transferable visible-light metrics (color temperature, light direction, game targets).
    """
    p = Path(path)
    warnings_list: list[str] = list(_PRIVACY_WARNINGS)

    def _build_response(
        *,
        status: str,
        measurable: bool,
        fmt: str = "UNKNOWN",
        source_bit_depth: int | None = None,
        effective_bit_depth: int | None = None,
        downscaled_to_8bit: bool = False,
        resolution: dict[str, int] | None = None,
        phi_check_performed: bool = False,
        phi_present: bool | None = None,
        phi_tags_detected: list[str] | None = None,
        measurements: dict[str, Any] | None = None,
        dependency_missing: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        return {
            "disclaimer": MANDATORY_DISCLAIMER,
            "is_medical_diagnosis": False,
            "status": status,
            "measurable": measurable,
            "format": fmt,
            "resolution": resolution,
            "source_bit_depth": source_bit_depth,
            "effective_bit_depth": effective_bit_depth,
            "bit_depth_preserved": (
                bool(source_bit_depth is not None and effective_bit_depth == source_bit_depth and not downscaled_to_8bit)
                if measurable
                else False
            ),
            "downscaled_to_8bit": bool(downscaled_to_8bit),
            "phi_check_performed": bool(phi_check_performed),
            "phi_present": phi_present,
            "phi_tags_detected": list(phi_tags_detected or []),
            "non_transferable_excluded": list(NON_TRANSFERABLE_EXCLUDED),
            "non_transferable_rationale": NON_TRANSFERABLE_RATIONALE,
            "measurements": measurements,
            "dependency_missing": dependency_missing,
            "warnings": warnings_list,
            "error": error,
        }

    if not p.exists() or not p.is_file():
        return _build_response(
            status="error",
            measurable=False,
            error=f"Radiograph file not found: {p}",
        )

    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        return _build_response(
            status="error",
            measurable=False,
            error=f"Failed to read file: {exc}",
        )

    if len(raw_bytes) < 8:
        return _build_response(
            status="error",
            measurable=False,
            error="Radiograph file is empty or truncated.",
        )

    is_dicom = _is_dicom_file(p, raw_bytes[:140])
    phi_check_performed = False
    phi_present: bool | None = False
    phi_tags_detected: list[str] = []

    if is_dicom:
        payload, err_code, err_msg = _load_dicom_radiograph(p)
        if err_code == "dependency_missing":
            warnings_list.append(err_msg or "pydicom not installed.")
            return _build_response(
                status="dependency_missing",
                measurable=False,
                fmt="DICOM",
                phi_check_performed=False,
                phi_present=None,
                phi_tags_detected=[],
                dependency_missing="pydicom",
                error=err_msg,
            )
        if err_code is not None or payload is None or "gray_f32" not in payload:
            p_tags = (payload or {}).get("phi_tags_detected", [])
            p_pres = (payload or {}).get("phi_present", None)
            p_chk = bool((payload or {}).get("phi_check_performed", False))
            if p_pres:
                warnings_list.append(
                    f"PHI metadata tags detected ({', '.join(p_tags)}): values were withheld from output. "
                    "De-identify before sharing."
                )
            return _build_response(
                status="error",
                measurable=False,
                fmt="DICOM",
                phi_check_performed=p_chk,
                phi_present=p_pres,
                phi_tags_detected=p_tags,
                error=err_msg or "Failed to load DICOM radiograph.",
            )

        gray_f32: np.ndarray = payload["gray_f32"]
        fmt = "DICOM"
        source_bd = int(payload["source_bit_depth"])
        phi_check_performed = bool(payload["phi_check_performed"])
        phi_present = bool(payload["phi_present"])
        phi_tags_detected = list(payload["phi_tags_detected"])
        if phi_present:
            warnings_list.append(
                f"DICOM PHI tags present ({', '.join(phi_tags_detected)}): tag values were strictly "
                "excluded from output. Anonymize dataset before sharing or storing."
            )
        if payload.get("monochrome1_inverted"):
            warnings_list.append(
                "DICOM PhotometricInterpretation=MONOCHROME1 inverted to standard luminance polarity "
                "for consistent clipping and tonal calibration."
            )
    else:
        payload, err_code, err_msg = _load_raster_radiograph(p, raw_bytes)
        if err_code is not None or payload is None:
            return _build_response(
                status="error",
                measurable=False,
                fmt=p.suffix.lstrip(".").upper() or "UNKNOWN",
                error=err_msg or "Failed to load radiograph image.",
            )
        gray_f32 = payload["gray_f32"]
        fmt = str(payload["format"])
        source_bd = int(payload["source_bit_depth"])

    # Bit-depth integrity guard
    downscaled_to_8bit = False
    effective_bd = source_bd
    if source_bd <= 8:
        warnings_list.append(
            f"Source radiograph is already {source_bd}-bit: dynamic range is already reduced compared "
            "to native 12/14/16-bit medical sensors; subtle low-contrast tonal gradations may be lost."
        )
    elif allow_8bit_downscale:
        warnings_list.append(
            f"Explicit allow_8bit_downscale=True applied: {source_bd}-bit radiograph was quantized "
            "to 8-bit, discarding fine tonal precision (not recommended for high-bit-depth calibration)."
        )
        gray_f32 = np.rint(np.clip(gray_f32, 0.0, 1.0) * np.float32(255.0)) / np.float32(255.0)
        effective_bd = 8
        downscaled_to_8bit = True

    h, w = gray_f32.shape
    flat = gray_f32.ravel()
    total_px = max(1, flat.size)

    # Transferable measurements ONLY (computed in normalized float32)
    clipped_blacks_pct = 100.0 * float(np.sum(flat <= np.float32(0.004))) / float(total_px)
    clipped_whites_pct = 100.0 * float(np.sum(flat >= np.float32(0.996))) / float(total_px)

    p01, p05, p50, p95, p99 = [float(x) for x in np.percentile(flat, [1.0, 5.0, 50.0, 95.0, 99.0])]
    mean_val = float(flat.mean(dtype=np.float64))
    std_val = float(flat.std(dtype=np.float64))
    global_p99_p01 = max(0.0, p99 - p01)
    global_p95_p05 = max(0.0, p95 - p05)

    local_range_mean, local_range_std, local_std_mean, local_std_std = _compute_local_contrast_blocks(gray_f32)
    grad_p95, lap_var, blur_score, grad_mag = _compute_blur_and_sharpness_f32(gray_f32)
    noise_sigma = _compute_immerkaer_noise_f32(gray_f32, grad_mag)

    if noise_sigma > 1e-7 and std_val > 1e-7:
        snr_db: float | None = 20.0 * math.log10(std_val / noise_sigma)
    else:
        snr_db = None

    measurements: dict[str, Any] = {
        "clipped_blacks_pct": _safe_float(clipped_blacks_pct, 2, lo=0.0, hi=100.0),
        "clipped_whites_pct": _safe_float(clipped_whites_pct, 2, lo=0.0, hi=100.0),
        "mean_intensity": _safe_float(mean_val, 4, lo=0.0, hi=1.0),
        "median_intensity": _safe_float(p50, 4, lo=0.0, hi=1.0),
        "std_intensity": _safe_float(std_val, 4, lo=0.0),
        "percentiles": {
            "p01": _safe_float(p01, 4, lo=0.0, hi=1.0),
            "p05": _safe_float(p05, 4, lo=0.0, hi=1.0),
            "p50": _safe_float(p50, 4, lo=0.0, hi=1.0),
            "p95": _safe_float(p95, 4, lo=0.0, hi=1.0),
            "p99": _safe_float(p99, 4, lo=0.0, hi=1.0),
        },
        "global_contrast_p99_p01": _safe_float(global_p99_p01, 4, lo=0.0, hi=1.0),
        "global_contrast_p95_p05": _safe_float(global_p95_p05, 4, lo=0.0, hi=1.0),
        "local_contrast_mean": _safe_float(local_range_mean, 4, lo=0.0, hi=1.0),
        "local_contrast_std": _safe_float(local_range_std, 4, lo=0.0),
        "local_block_std_mean": _safe_float(local_std_mean, 4, lo=0.0),
        "local_block_std_std": _safe_float(local_std_std, 4, lo=0.0),
        "noise_sigma_norm": _safe_float(noise_sigma, 5, lo=0.0),
        "noise_snr_db": _safe_float(snr_db, 2),
        "edge_sharpness_grad_p95": _safe_float(grad_p95, 4, lo=0.0),
        "edge_sharpness_lap_var": _safe_float(lap_var, 6, lo=0.0),
        "blur_score": _safe_float(blur_score, 4, lo=0.0, hi=1.0),
    }

    return _build_response(
        status="ok",
        measurable=True,
        fmt=fmt,
        source_bit_depth=source_bd,
        effective_bit_depth=effective_bd,
        downscaled_to_8bit=downscaled_to_8bit,
        resolution={"width": int(w), "height": int(h)},
        phi_check_performed=phi_check_performed,
        phi_present=phi_present,
        phi_tags_detected=phi_tags_detected,
        measurements=measurements,
        dependency_missing=None,
        error=None,
    )
