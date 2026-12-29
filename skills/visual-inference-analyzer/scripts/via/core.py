"""Core image I/O, validation, preprocessing, atomic writes, and lazy feature cache."""

from __future__ import annotations

import json
import math
import os
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from via.analyzers import laplacian_response, sobel_gradients

ALPHA_MATTE_COLORS: dict[str, tuple[int, int, int]] = {
    "gray": (128, 128, 128),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}

DEFAULT_MAX_MEGAPIXELS = 50.0
DEFAULT_ANALYSIS_WIDTH = 1280


class VIAError(Exception):
    """Base structured exception for Visual Inference Analyzer."""

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            payload["details"] = self.details
        return payload


class ValidationError(VIAError):
    """Invalid CLI arguments, geometry, or input parameters."""


class ImageLoadError(VIAError):
    """Failed to safely load, decode, or preprocess an input image."""


class OutputWriteError(VIAError):
    """Failed to write output artifacts atomically."""


# ---------------------------------------------------------------------------
# Input validation parsers
# ---------------------------------------------------------------------------


def parse_grid(spec: str) -> tuple[int, int]:
    """Parse and validate grid specification 'COLSxROWS' (2..64 each)."""
    try:
        parts = spec.lower().split("x")
        if len(parts) != 2:
            raise ValueError
        cols, rows = int(parts[0].strip()), int(parts[1].strip())
        if cols < 2 or rows < 2 or cols > 64 or rows > 64:
            raise ValueError
        return cols, rows
    except ValueError as exc:
        raise ValidationError(
            "invalid_grid",
            f"Grid must be COLSxROWS between 2x2 and 64x64 (e.g., 16x9); got {spec!r}.",
            {"grid": spec},
        ) from exc


def parse_crop(spec: str) -> tuple[float, float, float, float]:
    """Parse and validate percentage crop 'top,right,bottom,left' with finiteness checks."""
    try:
        raw_parts = spec.split(",")
        if len(raw_parts) != 4:
            raise ValueError("expected 4 comma-separated values")
        parts = [float(x.strip()) for x in raw_parts]
        if not all(math.isfinite(v) for v in parts):
            raise ValueError("crop values must be finite numbers")
        t, r, b, l = parts
        if any(v < 0.0 or v >= 50.0 for v in parts):
            raise ValueError("each crop percentage must be in [0, 50)")
        if (t + b) >= 85.0 or (l + r) >= 85.0:
            raise ValueError("opposing crop percentages must sum to < 85%")
        return (t, r, b, l)
    except ValueError as exc:
        raise ValidationError(
            "invalid_crop",
            f"Crop must be 4 finite percentages 'top,right,bottom,left' (each in [0,50), opposing sum < 85): {exc}.",
            {"crop": spec},
        ) from exc


def parse_analysis_width(value: int | str) -> int:
    """Validate --analysis-width (0 for native viewport, or >= 64)."""
    try:
        width = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "invalid_analysis_width",
            f"--analysis-width must be an integer (0 or >= 64); got {value!r}.",
            {"analysis_width": value},
        ) from exc
    if width != 0 and width < 64:
        raise ValidationError(
            "invalid_analysis_width",
            f"--analysis-width must be 0 (native) or >= 64; got {width}.",
            {"analysis_width": width},
        )
    return width


def parse_max_megapixels(value: float | str) -> float:
    """Validate --max-megapixels (finite float > 0)."""
    try:
        mp = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(
            "invalid_max_megapixels",
            f"--max-megapixels must be a positive finite number; got {value!r}.",
            {"max_megapixels": value},
        ) from exc
    if not math.isfinite(mp) or mp <= 0.0:
        raise ValidationError(
            "invalid_max_megapixels",
            f"--max-megapixels must be a positive finite number; got {value!r}.",
            {"max_megapixels": value},
        )
    return mp


def parse_roi_spec(spec: str) -> tuple[str, tuple[float, float, float, float] | None]:
    """Parse --roi mode: 'off', 'auto', 'thirds', or explicit 'x,y,w,h' percentages."""
    s = spec.strip().lower()
    if s in ("off", "auto", "thirds"):
        return s, None
    try:
        raw_parts = s.split(",")
        if len(raw_parts) != 4:
            raise ValueError("expected 'off', 'auto', 'thirds', or 'x,y,w,h'")
        x, y, w, h = [float(p.strip()) for p in raw_parts]
        if not all(math.isfinite(v) for v in (x, y, w, h)):
            raise ValueError("ROI box values must be finite")
        if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0 or (x + w) > 100.0 or (y + h) > 100.0:
            raise ValueError("ROI box must satisfy x,y>=0, w,h>0, x+w<=100, y+h<=100")
        return "box", (x, y, w, h)
    except ValueError as exc:
        raise ValidationError(
            "invalid_roi",
            f"Invalid --roi specification {spec!r}: {exc}.",
            {"roi": spec},
        ) from exc


def parse_exclude_rects(
    specs: Sequence[str] | str | None,
) -> list[tuple[float, float, float, float]]:
    """Parse one or more '--exclude-rect x,y,w,h' percentage specs (supports ';' separators)."""
    if specs is None:
        return []
    raw_items: list[str] = [specs] if isinstance(specs, str) else list(specs)
    rects: list[tuple[float, float, float, float]] = []
    for item in raw_items:
        for chunk in item.split(";"):
            s = chunk.strip()
            if not s:
                continue
            try:
                raw_parts = s.split(",")
                if len(raw_parts) != 4:
                    raise ValueError("expected 4 comma-separated percentages 'x,y,w,h'")
                x, y, w, h = [float(p.strip()) for p in raw_parts]
                if not all(math.isfinite(v) for v in (x, y, w, h)):
                    raise ValueError("exclude rect values must be finite")
                if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0 or (x + w) > 100.0 or (y + h) > 100.0:
                    raise ValueError("exclude rect must satisfy x,y>=0, w,h>0, x+w<=100, y+h<=100")
                rects.append((x, y, w, h))
            except ValueError as exc:
                raise ValidationError(
                    "invalid_exclude_rect",
                    f"Invalid --exclude-rect specification {s!r}: {exc}.",
                    {"exclude_rect": s},
                ) from exc
    return rects


def build_exclude_mask(
    width: int,
    height: int,
    rects_pct: Sequence[tuple[float, float, float, float]] | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Build a boolean exclude_mask (True = excluded pixel) on (height, width) canvas.

    Returns (mask_or_none, metadata_dict). Raises ValidationError if excluded area >= 99%.
    """
    if width < 1 or height < 1:
        raise ValidationError("invalid_dimensions", f"Invalid canvas dimensions: {width}x{height}.")
    if not rects_pct:
        return None, {
            "exclude_rects_pct": [],
            "exclude_rects_px": [],
            "excluded_area_pct": 0.0,
        }

    mask = np.zeros((height, width), dtype=np.bool_)
    rects_pct_out: list[list[float]] = []
    rects_px_out: list[list[int]] = []

    for x, y, w, h in rects_pct:
        x0 = max(0, min(width - 1, int(round(width * x / 100.0))))
        y0 = max(0, min(height - 1, int(round(height * y / 100.0))))
        x1 = max(x0 + 1, min(width, int(round(width * (x + w) / 100.0))))
        y1 = max(y0 + 1, min(height, int(round(height * (y + h) / 100.0))))
        mask[y0:y1, x0:x1] = True
        rects_pct_out.append([round(float(x), 3), round(float(y), 3), round(float(w), 3), round(float(h), 3)])
        rects_px_out.append([x0, y0, x1, y1])

    excluded_pct = round(100.0 * float(mask.mean()), 2)
    if excluded_pct >= 99.0 or bool(mask.all()):
        raise ValidationError(
            "exclude_mask_too_large",
            f"Excluded rectangles cover {excluded_pct:.2f}% of the canvas; at least 1% must remain for analysis.",
            {"excluded_area_pct": excluded_pct, "exclude_rects_pct": rects_pct_out},
        )

    return mask, {
        "exclude_rects_pct": rects_pct_out,
        "exclude_rects_px": rects_px_out,
        "excluded_area_pct": excluded_pct,
    }


def parse_neutral_sample(
    spec: str,
) -> tuple[str, tuple[float, float] | tuple[float, float, float, float]]:
    """Parse --neutral-sample: 'x,y' (point %) or 'x,y,w,h' (box %)."""
    s = spec.strip()
    try:
        raw_parts = [p.strip() for p in s.split(",")]
        if len(raw_parts) == 2:
            x, y = float(raw_parts[0]), float(raw_parts[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError("point coordinates must be finite")
            if x < 0.0 or x > 100.0 or y < 0.0 or y > 100.0:
                raise ValueError("point coordinates must be in [0, 100]")
            return "point", (x, y)
        if len(raw_parts) == 4:
            x, y, w, h = [float(p) for p in raw_parts]
            if not all(math.isfinite(v) for v in (x, y, w, h)):
                raise ValueError("box values must be finite")
            if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0 or (x + w) > 100.0 or (y + h) > 100.0:
                raise ValueError("box must satisfy x,y>=0, w,h>0, x+w<=100, y+h<=100")
            return "box", (x, y, w, h)
        raise ValueError("expected 'x,y' or 'x,y,w,h' in percentages")
    except ValueError as exc:
        raise ValidationError(
            "invalid_neutral_sample",
            f"Invalid --neutral-sample specification {spec!r}: {exc}.",
            {"neutral_sample": spec},
        ) from exc


# ---------------------------------------------------------------------------
# Color & preprocessing helpers
# ---------------------------------------------------------------------------


def to_luma(rgb: np.ndarray) -> np.ndarray:
    """Compute Rec.709 float32 luminance in [0, 1] without allocating a 3-channel float32 copy."""
    h, w = rgb.shape[:2]
    out = np.empty((h, w), dtype=np.float32)
    tmp = np.empty((h, w), dtype=np.float32)
    np.multiply(rgb[:, :, 0], np.float32(0.2126 / 255.0), out=out)
    np.multiply(rgb[:, :, 1], np.float32(0.7152 / 255.0), out=tmp)
    out += tmp
    np.multiply(rgb[:, :, 2], np.float32(0.0722 / 255.0), out=tmp)
    out += tmp
    return out


def auto_trim_black_bars(img: Image.Image, threshold: int = 12) -> tuple[Image.Image, dict[str, int] | None]:
    """Detect and trim letterbox/pillarbox black bars without allocating extra float arrays."""
    arr = np.asarray(img, dtype=np.uint8)
    gray = np.maximum(np.maximum(arr[:, :, 0], arr[:, :, 1]), arr[:, :, 2])
    h, w = gray.shape
    row_active = (gray > threshold).mean(axis=1) > 0.04
    col_active = (gray > threshold).mean(axis=0) > 0.04

    ys = np.nonzero(row_active)[0]
    xs = np.nonzero(col_active)[0]
    if len(ys) < 32 or len(xs) < 32:
        return img, None

    y0, y1 = int(ys[0]), int(ys[-1]) + 1
    x0, x1 = int(xs[0]), int(xs[-1]) + 1
    if (x0 + (w - x1)) < int(w * 0.02) and (y0 + (h - y1)) < int(h * 0.02):
        return img, None

    trimmed = img.crop((x0, y0, x1, y1))
    return trimmed, {"left": x0, "top": y0, "right": w - x1, "bottom": h - y1}


def apply_pct_crop(img: Image.Image, crop_pct: tuple[float, float, float, float]) -> Image.Image:
    """Apply validated percentage crop (top, right, bottom, left) to an image."""
    top_p, right_p, bottom_p, left_p = crop_pct
    if not all(math.isfinite(v) for v in crop_pct):
        raise ValidationError("invalid_crop", "Crop percentages must be finite numbers.")
    w, h = img.size
    x0 = int(round(w * left_p / 100.0))
    y0 = int(round(h * top_p / 100.0))
    x1 = int(round(w * (100.0 - right_p) / 100.0))
    y1 = int(round(h * (100.0 - bottom_p) / 100.0))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        raise ValidationError(
            "crop_too_small",
            f"Crop leaves too little image area ({x1 - x0}x{y1 - y0} < 32px).",
            {"resulting_width": x1 - x0, "resulting_height": y1 - y0},
        )
    return img.crop((x0, y0, x1, y1))


def compute_target_size(
    width: int,
    height: int,
    analysis_width: int,
    max_analysis_mp: float | None = None,
) -> tuple[int, int]:
    """Compute aspect-preserving analysis size capping BOTH width and height (and optional MP).

    Never distorts aspect ratio (no forced min-height clamp).
    When analysis_width == 0, keeps native dimensions unless max_analysis_mp is explicitly exceeded.
    """
    if width < 1 or height < 1:
        raise ValidationError("invalid_dimensions", f"Invalid image dimensions: {width}x{height}.")

    scale = 1.0
    if analysis_width > 0:
        if width > analysis_width or height > analysis_width:
            scale = min(analysis_width / float(width), analysis_width / float(height))

    nw = max(1, int(round(width * scale)))
    nh = max(1, int(round(height * scale)))

    if max_analysis_mp is not None and max_analysis_mp > 0.0:
        max_px = max_analysis_mp * 1e6
        if nw * nh > max_px:
            mp_scale = math.sqrt(max_px / float(nw * nh))
            nw = max(1, int(round(nw * mp_scale)))
            nh = max(1, int(round(nh * mp_scale)))

    return nw, nh


def resize_image_safe(img: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    """Resize image without negative ringing lobes (BOX for downscale, BILINEAR otherwise)."""
    if img.size == target_size:
        return img
    tw, th = target_size
    if tw <= img.width and th <= img.height:
        return img.resize(target_size, Image.Resampling.BOX)
    return img.resize(target_size, Image.Resampling.BILINEAR)


def letterbox_to_size(
    img: Image.Image,
    target_size: tuple[int, int],
    fill: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """Scale image preserving aspect ratio and center-pad onto target_size."""
    tw, th = target_size
    scale = min(tw / max(1, img.width), th / max(1, img.height))
    nw = max(1, int(round(img.width * scale)))
    nh = max(1, int(round(img.height * scale)))
    resized = resize_image_safe(img, (nw, nh))
    canvas = Image.new("RGB", (tw, th), fill)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


# ---------------------------------------------------------------------------
# Safe image loading
# ---------------------------------------------------------------------------


@contextmanager
def _pillow_pixel_limit(max_megapixels: float) -> Iterator[None]:
    """Temporarily raise Pillow's pixel guard above our explicit limit so we emit VIAError."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    # Allow opening header for images up to 2x max_megapixels (still prevents extreme zip bombs)
    ceiling = max(int(math.ceil(max_megapixels * 1e6)) * 2, 10_000_000)
    try:
        Image.MAX_IMAGE_PIXELS = ceiling
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            yield
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def _exif_to_float(value: Any) -> float | None:
    """Safely coerce a Pillow EXIF numeric/rational value into a finite float."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
            num, den = float(value[0]), float(value[1])
            if den == 0.0:
                return None
            val = num / den
            return val if math.isfinite(val) else None
        if len(value) >= 1:
            return _exif_to_float(value[0])
        return None
    try:
        val = float(value)
        return val if math.isfinite(val) else None
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _exif_to_str(value: Any) -> str | None:
    """Safely clean an EXIF string/bytes field."""
    if value is None:
        return None
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="replace")
        except Exception:
            return None
    else:
        text = str(value)
    cleaned = text.replace("\x00", "").strip()
    return cleaned if cleaned else None


def extract_camera_exif(img: Image.Image) -> dict[str, Any] | None:
    """Extract camera EXIF fields cleanly without failing on images lacking EXIF.

    Returns dict with keys (iso, exposure_time_s, f_number, focal_length_mm, camera_model)
    when at least one field is present, or None otherwise.
    """
    try:
        exif = img.getexif()
    except Exception:
        return None
    if not exif:
        return None

    exif_ifd: Any = {}
    try:
        if hasattr(exif, "get_ifd"):
            exif_ifd = exif.get_ifd(0x8769) or {}
    except Exception:
        exif_ifd = {}

    def _get_tag(*tag_ids: int) -> Any:
        for tid in tag_ids:
            if tid in exif_ifd and exif_ifd[tid] is not None:
                return exif_ifd[tid]
            if tid in exif and exif[tid] is not None:
                return exif[tid]
        return None

    # ISO: 34855 (ISOSpeedRatings/PhotographicSensitivity), 34866 (REI), 34867 (ISOSpeed)
    raw_iso = _get_tag(34855, 34866, 34867)
    iso_f = _exif_to_float(raw_iso)
    iso: int | None = int(round(iso_f)) if (iso_f is not None and iso_f > 0) else None

    # ExposureTime: 33434 (seconds)
    exp_f = _exif_to_float(_get_tag(33434))
    exposure_time_s: float | None = (
        round(exp_f, 6) if (exp_f is not None and exp_f > 0.0) else None
    )

    # FNumber: 33437
    fn_f = _exif_to_float(_get_tag(33437))
    f_number: float | None = round(fn_f, 2) if (fn_f is not None and fn_f > 0.0) else None

    # FocalLength: 37386 (mm)
    fl_f = _exif_to_float(_get_tag(37386))
    focal_length_mm: float | None = round(fl_f, 2) if (fl_f is not None and fl_f > 0.0) else None

    # Make (271) & Model (272)
    make = _exif_to_str(_get_tag(271))
    model = _exif_to_str(_get_tag(272))
    camera_model: str | None = None
    if model and make:
        camera_model = model if make.lower() in model.lower() else f"{make} {model}"
    elif model:
        camera_model = model
    elif make:
        camera_model = make

    if all(v is None for v in (iso, exposure_time_s, f_number, focal_length_mm, camera_model)):
        return None

    return {
        "iso": iso,
        "exposure_time_s": exposure_time_s,
        "f_number": f_number,
        "focal_length_mm": focal_length_mm,
        "camera_model": camera_model,
    }


def _detect_lossy_format(image_path: Path, orig_format: str, info: dict[str, Any]) -> tuple[bool, bool]:
    """Return (lossy_jpeg_input, lossy_input) including JPEG, lossy WEBP, and AVIF/HEIF."""
    fmt = orig_format.upper()
    if fmt in ("JPEG", "JPG", "MPO"):
        return True, True
    if fmt == "WEBP":
        if "lossless" in info:
            return False, not bool(info["lossless"])
        try:
            with open(image_path, "rb") as fh:
                hdr = fh.read(32)
            # Standard RIFF/WEBP chunks: VP8L = lossless, "VP8 " = lossy
            if b"VP8L" in hdr:
                return False, False
            if b"VP8 " in hdr:
                return False, True
        except OSError:
            pass
        return False, True
    if fmt in ("AVIF", "HEIF", "HEIC", "JXL"):
        if info.get("lossless") is True:
            return False, False
        return False, True
    return False, False


def _convert_mode_safely(
    img: Image.Image,
    orig_mode: str,
    alpha_bg: str,
    warnings_list: list[str],
) -> tuple[Image.Image, dict[str, Any]]:
    """Safely convert 16-bit, 32-bit float, grayscale, palette, and alpha images to 8-bit RGB."""
    meta: dict[str, Any] = {
        "has_alpha": False,
        "bit_depth_scaled": False,
    }
    matte_rgb = ALPHA_MATTE_COLORS.get(alpha_bg, ALPHA_MATTE_COLORS["gray"])
    mode = img.mode

    # 16-bit integer modes (I;16, I;16B, I;16L, I;16N) or 32-bit integer mode (I)
    if mode.startswith("I;16") or mode == "I":
        arr = np.asarray(img)
        if arr.dtype == np.uint16 or mode.startswith("I;16"):
            u8 = np.clip(np.rint(arr.astype(np.float32) / 257.0), 0.0, 255.0).astype(np.uint8)
        else:
            arr_f = arr.astype(np.float32)
            amax = float(arr_f.max()) if arr_f.size else 0.0
            amin = float(arr_f.min()) if arr_f.size else 0.0
            if amin >= 0.0 and amax <= 255.0:
                u8 = np.clip(np.rint(arr_f), 0.0, 255.0).astype(np.uint8)
            elif amin >= 0.0 and amax <= 65535.0:
                u8 = np.clip(np.rint(arr_f / 257.0), 0.0, 255.0).astype(np.uint8)
            else:
                span = max(amax - amin, 1.0)
                u8 = np.clip(np.rint(((arr_f - amin) / span) * 255.0), 0.0, 255.0).astype(np.uint8)
        rgb_img = Image.fromarray(u8, mode="L").convert("RGB")
        meta["bit_depth_scaled"] = True
        warnings_list.append(
            f"High-bit-depth mode ({orig_mode}) scaled to 8-bit RGB (divided by 257.0) for analysis."
        )
        return rgb_img, meta

    # 32-bit floating-point grayscale (F)
    if mode == "F":
        arr_f = np.asarray(img, dtype=np.float32)
        if not np.all(np.isfinite(arr_f)):
            warnings_list.append("Non-finite float pixels (NaN/Inf) replaced during 32-bit float conversion.")
            arr_f = np.nan_to_num(arr_f, nan=0.0, posinf=1.0, neginf=0.0)
        u8 = np.clip(np.rint(np.clip(arr_f, 0.0, 1.0) * 255.0), 0.0, 255.0).astype(np.uint8)
        rgb_img = Image.fromarray(u8, mode="L").convert("RGB")
        meta["bit_depth_scaled"] = True
        warnings_list.append(
            f"Floating-point mode ({orig_mode}) clamped to [0,1] and scaled to 8-bit RGB."
        )
        return rgb_img, meta

    # Alpha / transparency handling (RGBA, LA, PA, RGBa, La, or P/L/RGB with transparency chunk)
    has_transparency = (
        mode in ("RGBA", "LA", "PA", "RGBa", "La")
        or ("transparency" in img.info and img.info["transparency"] is not None)
    )
    if has_transparency:
        rgba = img.convert("RGBA")
        if rgba.getchannel("A").getextrema()[0] == 255:
            meta["alpha_channel_opaque"] = True  # game captures often carry an alpha that hides nothing
            return rgba.convert("RGB"), meta
        matte = Image.new("RGBA", rgba.size, (*matte_rgb, 255))
        composited = Image.alpha_composite(matte, rgba).convert("RGB")
        meta["has_alpha"] = True
        meta["alpha_composited_bg"] = alpha_bg
        meta["alpha_matte_rgb"] = list(matte_rgb)
        warnings_list.append(
            f"Transparent image ({orig_mode}) alpha-composited onto {alpha_bg} matte {matte_rgb}."
        )
        return composited, meta

    if mode == "RGB":
        return img.copy(), meta

    return img.convert("RGB"), meta


def load_and_prepare_image(
    image_path: Path,
    auto_trim: bool = False,
    crop_pct: tuple[float, float, float, float] | None = None,
    alpha_bg: str = "gray",
    max_megapixels: float = DEFAULT_MAX_MEGAPIXELS,
) -> tuple[Image.Image, dict[str, Any]]:
    """Safely open, validate, EXIF-transpose, normalize bit-depth/alpha, crop, and trim an image."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise ImageLoadError(
            "file_not_found",
            f"File not found: {image_path}",
            {"path": str(image_path)},
        )
    if not image_path.is_file():
        raise ImageLoadError(
            "not_a_file",
            f"Input path is not a regular file: {image_path}",
            {"path": str(image_path)},
        )
    if alpha_bg not in ALPHA_MATTE_COLORS:
        raise ValidationError(
            "invalid_alpha_bg",
            f"--alpha-bg must be one of {sorted(ALPHA_MATTE_COLORS)}; got {alpha_bg!r}.",
            {"alpha_bg": alpha_bg},
        )

    validation_warnings: list[str] = []

    try:
        with _pillow_pixel_limit(max_megapixels):
            with Image.open(image_path) as orig:
                raw_w, raw_h = orig.size
                raw_px = raw_w * raw_h
                max_px = int(math.floor(max_megapixels * 1e6))
                if raw_w < 1 or raw_h < 1:
                    raise ImageLoadError(
                        "invalid_dimensions",
                        f"Image has invalid dimensions ({raw_w}x{raw_h}): {image_path}",
                        {"path": str(image_path), "width": raw_w, "height": raw_h},
                    )
                if raw_px > max_px:
                    raise ImageLoadError(
                        "max_megapixels_exceeded",
                        (
                            f"Image {image_path.name} ({raw_w}x{raw_h} = {raw_px / 1e6:.2f} MP) "
                            f"exceeds --max-megapixels limit ({max_megapixels:.2f} MP)."
                        ),
                        {
                            "path": str(image_path),
                            "width": raw_w,
                            "height": raw_h,
                            "megapixels": round(raw_px / 1e6, 2),
                            "max_megapixels": max_megapixels,
                        },
                    )

                orig_format = (orig.format or image_path.suffix.lstrip(".") or "UNKNOWN").upper()
                orig_mode = orig.mode
                n_frames = int(getattr(orig, "n_frames", 1) or 1)
                if n_frames > 1:
                    validation_warnings.append(
                        f"Multi-frame {orig_format} ({n_frames} frames); only frame 0 analyzed."
                    )

                exif_orientation = 1
                try:
                    exif = orig.getexif()
                    if exif:
                        exif_orientation = int(exif.get(274, 1))
                except Exception:
                    exif_orientation = 1

                camera_exif = extract_camera_exif(orig)

                lossy_jpeg, lossy_input = _detect_lossy_format(image_path, orig_format, orig.info)
                if lossy_input and not lossy_jpeg:
                    validation_warnings.append(
                        f"Lossy {orig_format} input detected; micro-detail and fidelity confidence capped."
                    )

                # Decode pixel data inside try block so truncated/corrupt files fail cleanly
                orig.load()

                exif_transposed = False
                if exif_orientation != 1:
                    oriented = ImageOps.exif_transpose(orig)
                    exif_transposed = True
                    validation_warnings.append(
                        f"EXIF orientation ({exif_orientation}) applied before analysis/cropping."
                    )
                else:
                    oriented = orig

                native_w, native_h = oriented.size
                img, conv_meta = _convert_mode_safely(
                    oriented, orig_mode, alpha_bg, validation_warnings
                )
    except VIAError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageLoadError(
            "decompression_bomb",
            f"Image exceeds safe pixel decompression limit ({max_megapixels:.2f} MP): {image_path}",
            {"path": str(image_path), "max_megapixels": max_megapixels},
        ) from exc
    except UnidentifiedImageError as exc:
        raise ImageLoadError(
            "unidentified_image",
            f"Cannot decode image (corrupt or unsupported format): {image_path}",
            {"path": str(image_path)},
        ) from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageLoadError(
            "image_decode_error",
            f"Failed to read or decode image {image_path}: {exc}",
            {"path": str(image_path)},
        ) from exc

    prep_meta: dict[str, Any] = {
        "native_resolution": {
            "width": native_w,
            "height": native_h,
            "megapixels": round((native_w * native_h) / 1e6, 2),
        },
        "format": orig_format,
        "color_mode": orig_mode,
        "lossy_jpeg_input": lossy_jpeg,
        "lossy_input": lossy_input,
        "exif_orientation": exif_orientation,
        "exif_transposed": exif_transposed,
        "n_frames": n_frames,
        "has_alpha": conv_meta["has_alpha"],
        "bit_depth_scaled": conv_meta["bit_depth_scaled"],
        "camera_exif": camera_exif,
    }
    if "alpha_composited_bg" in conv_meta:
        prep_meta["alpha_composited_bg"] = conv_meta["alpha_composited_bg"]

    if crop_pct is not None:
        img = apply_pct_crop(img, crop_pct)
        prep_meta["applied_crop_pct"] = {
            "top": crop_pct[0],
            "right": crop_pct[1],
            "bottom": crop_pct[2],
            "left": crop_pct[3],
        }

    if auto_trim:
        img, trimmed = auto_trim_black_bars(img)
        if trimmed is not None:
            prep_meta["auto_trimmed_bars_px"] = trimmed

    if img.size != (native_w, native_h):
        prep_meta["effective_viewport"] = {
            "width": img.width,
            "height": img.height,
            "megapixels": round((img.width * img.height) / 1e6, 2),
        }

    prep_meta["validation_warnings"] = validation_warnings
    return img, prep_meta


def prepare_image(
    image_path: Path,
    auto_trim: bool = False,
    crop_pct: tuple[float, float, float, float] | None = None,
    alpha_bg: str = "gray",
    max_megapixels: float = DEFAULT_MAX_MEGAPIXELS,
) -> tuple[Image.Image, dict[str, Any]]:
    """Backward-compatible alias for load_and_prepare_image."""
    return load_and_prepare_image(
        image_path,
        auto_trim=auto_trim,
        crop_pct=crop_pct,
        alpha_bg=alpha_bg,
        max_megapixels=max_megapixels,
    )


# ---------------------------------------------------------------------------
# Atomic writes & strict JSON
# ---------------------------------------------------------------------------


# Files read by this run. No writer may replace one of them, with or without --overwrite.
_PROTECTED: set[tuple[int, int]] = set()


def _file_key(path: Path) -> tuple[int, int] | None:
    try:
        status = Path(path).stat()
    except (OSError, ValueError):
        return None
    return (status.st_dev, status.st_ino)


@contextmanager
def protected_inputs(paths: list[Path]):
    """Refuse, while inside, to write over any of ``paths`` (compared as files, so links count)."""
    added = {key for key in map(_file_key, paths) if key is not None} - _PROTECTED
    _PROTECTED.update(added)
    try:
        yield
    finally:
        _PROTECTED.difference_update(added)


def ensure_not_input(path: Path) -> Path:
    if _PROTECTED and _file_key(path) in _PROTECTED:
        raise ValidationError(
            "output_is_input",
            f"Refusing to write over a file this run reads: {path}. Choose another output name.",
            {"path": str(path)},
        )
    return Path(path)


def resolve_output_path(out_dir: Path, filename: str, overwrite: bool = False) -> Path:
    """Return a collision-safe output path inside out_dir unless overwrite=True."""
    candidate = out_dir / filename
    if overwrite or not candidate.exists():
        return ensure_not_input(candidate)
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        alt = out_dir / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


def _read_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask


_UMASK = _read_umask()  # read once, at import: os.umask is not safe to toggle while threads run


def _usual_mode(temporary: Path, target: Path) -> None:
    """A temporary file is private (0600). Give it the mode of the file it replaces, or of an ordinary new file."""
    mode = target.stat().st_mode & 0o777 if target.exists() else 0o666 & ~_UMASK
    os.chmod(temporary, mode)


def atomic_save_png(img: Image.Image, out_path: Path) -> Path:
    """Atomically save a PIL image as PNG via a temporary file in the target directory."""
    out_path = ensure_not_input(out_path)
    tmp_path: Path | None = None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=out_path.parent,
            prefix=f".{out_path.stem}_",
            suffix=".tmp.png",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            img.save(tmp_fh, format="PNG")
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        _usual_mode(tmp_path, out_path)
        os.replace(tmp_path, out_path)
        return out_path
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise OutputWriteError(
            "png_write_failed",
            f"Failed to save PNG to {out_path}: {exc}",
            {"path": str(out_path)},
        ) from exc


def dumps_strict_json(payload: Any) -> str:
    """Serialize payload to JSON with allow_nan=False."""
    try:
        return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    except ValueError as exc:
        raise VIAError(
            "json_serialization_error",
            f"Failed strict JSON serialization (non-finite value detected): {exc}",
        ) from exc


def atomic_write_json(payload: Any, out_path: Path) -> Path:
    """Atomically write strict JSON (allow_nan=False) via temp file + os.replace."""
    out_path = ensure_not_input(out_path)
    text = dumps_strict_json(payload)
    tmp_path: Path | None = None
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.stem}_",
            suffix=".tmp.json",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            tmp_fh.write(text)
            tmp_fh.write("\n")
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        _usual_mode(tmp_path, out_path)
        os.replace(tmp_path, out_path)
        return out_path
    except OSError as exc:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise OutputWriteError(
            "json_write_failed",
            f"Failed to write JSON to {out_path}: {exc}",
            {"path": str(out_path)},
        ) from exc


# ---------------------------------------------------------------------------
# Lazy shared feature cache
# ---------------------------------------------------------------------------


class FeatureCache:
    """Lazy, memory-conscious feature cache shared across analyzers for a single image."""

    def __init__(self, rgb_u8: np.ndarray) -> None:
        self.rgb_u8: np.ndarray | None = rgb_u8
        self.height, self.width = rgb_u8.shape[:2]
        self._luma_f32: np.ndarray | None = None
        self._luma_u8: np.ndarray | None = None
        self._gx: np.ndarray | None = None
        self._gy: np.ndarray | None = None
        self._grad_mag: np.ndarray | None = None
        self._lap: np.ndarray | None = None
        self._tracker_mask: np.ndarray | None = None

    @property
    def luma_f32(self) -> np.ndarray:
        if self._luma_f32 is None:
            if self.rgb_u8 is None:
                raise RuntimeError("FeatureCache rgb_u8 was already released.")
            self._luma_f32 = to_luma(self.rgb_u8)
        return self._luma_f32

    @property
    def luma_u8(self) -> np.ndarray:
        if self._luma_u8 is None:
            self._luma_u8 = np.clip(np.rint(self.luma_f32 * 255.0), 0.0, 255.0).astype(np.uint8)
        return self._luma_u8

    def _ensure_sobel(self) -> None:
        if self._gx is None or self._gy is None or self._grad_mag is None:
            gx, gy, mag = sobel_gradients(self.luma_f32, return_mag=True)
            self._gx = gx
            self._gy = gy
            self._grad_mag = mag

    @property
    def gx(self) -> np.ndarray:
        self._ensure_sobel()
        assert self._gx is not None
        return self._gx

    @property
    def gy(self) -> np.ndarray:
        self._ensure_sobel()
        assert self._gy is not None
        return self._gy

    @property
    def grad_mag(self) -> np.ndarray:
        self._ensure_sobel()
        assert self._grad_mag is not None
        return self._grad_mag

    @property
    def lap(self) -> np.ndarray:
        if self._lap is None:
            self._lap = laplacian_response(self.luma_f32)
        return self._lap

    @property
    def tracker_mask(self) -> np.ndarray:
        if self._tracker_mask is None:
            self._tracker_mask = (self.grad_mag > 0.065) | (np.abs(self.lap) > 0.115)
        return self._tracker_mask

    def release(self, *names: str) -> None:
        """Release all or named cached arrays to reduce peak RAM."""
        if not names:
            self.rgb_u8 = None
            self._luma_f32 = None
            self._luma_u8 = None
            self._gx = None
            self._gy = None
            self._grad_mag = None
            self._lap = None
            self._tracker_mask = None
            return
        mapping = {
            "rgb_u8": "rgb_u8",
            "luma_f32": "_luma_f32",
            "luma_u8": "_luma_u8",
            "gx": "_gx",
            "gy": "_gy",
            "grad_mag": "_grad_mag",
            "lap": "_lap",
            "tracker_mask": "_tracker_mask",
        }
        for name in names:
            attr = mapping.get(name)
            if attr is not None:
                setattr(self, attr, None)
