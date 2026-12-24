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
    stem = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "_", stem)
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip(" ._")
    if not stem:
        stem = "Arquivo"
    stem = stem[:max_stem_length].rstrip(" ._") or "Arquivo"
    # Windows reserves these names even when the caller runs on another OS.
    if stem.casefold() in {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}:
        stem = f"_{stem}"
    return f"{stem}{suffix}"
