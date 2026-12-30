"""Conservative, deterministic filename normalization helpers."""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path


def normalize_filename(filename: str, *, max_stem_length: int = 120) -> str:
    """Normalize separators and invalid characters without inventing semantics."""
    path = Path(filename)
    suffix = path.suffix
    stem = path.name[: -len(suffix)] if suffix else path.name
    stem = unicodedata.normalize("NFC", stem).strip()
    keep_start, keep_end = stem.startswith("_"), stem.endswith("_")
    # Only underscores that touch a replaced character are merged, so __init__ stays as it is.
    bad = r"[<>:\"/\\|?*\x00-\x1f\s]"
    stem = re.sub(rf"_*{bad}(?:{bad}|_)*", "_", stem).rstrip(" .")
    # A leading dot or underscore carries meaning (.env, _config); keep it.
    if not keep_start:
        stem = stem.lstrip("_")
    if not keep_end:
        stem = stem.rstrip(" ._")
    if not stem:
        stem = "Arquivo"
    if len(stem) > max_stem_length:
        stem = stem[:max_stem_length].rstrip(" ._") or "Arquivo"
    # Windows reserves these names even when the caller runs on another OS.
    if stem.casefold() in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}:
        stem = f"_{stem}"
    return f"{stem}{suffix}"
