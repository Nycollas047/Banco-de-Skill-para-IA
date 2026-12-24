"""Bounded, metadata-first directory scanning without following symlinks."""

from __future__ import annotations

import os
import stat as stat_module
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator


DEFAULT_EXCLUDED_DIRS = {".git", ".ifa", ".codex", ".agents", ".aws", ".ssh", ".gnupg", ".kube", ".azure", ".config"}


@dataclass(frozen=True)
class FileRecord:
    path: str
    name: str
    extension: str
    size: int
    modified_ns: int
    category: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


EXTENSION_CATEGORIES = {
    ".pdf": "Documents", ".doc": "Documents", ".docx": "Documents",
    ".odt": "Documents", ".rtf": "Documents", ".txt": "Documents",
    ".md": "Documents", ".csv": "Spreadsheets", ".xls": "Spreadsheets",
    ".xlsx": "Spreadsheets", ".ods": "Spreadsheets", ".ppt": "Presentations",
    ".pptx": "Presentations", ".odp": "Presentations", ".jpg": "Images",
    ".jpeg": "Images", ".png": "Images", ".gif": "Images", ".webp": "Images",
    ".tif": "Images", ".tiff": "Images", ".svg": "Images", ".heic": "Images",
    ".mp3": "Audio", ".wav": "Audio", ".flac": "Audio", ".m4a": "Audio",
    ".ogg": "Audio", ".mp4": "Video", ".mov": "Video", ".mkv": "Video",
    ".avi": "Video", ".webm": "Video", ".zip": "Archives", ".7z": "Archives",
    ".tar": "Archives", ".gz": "Archives", ".bz2": "Archives", ".xz": "Archives",
    ".py": "Code", ".rs": "Code", ".js": "Code", ".ts": "Code",
    ".jsx": "Code", ".tsx": "Code", ".java": "Code", ".c": "Code",
    ".h": "Code", ".cpp": "Code", ".go": "Code", ".json": "Data",
    ".yaml": "Data", ".yml": "Data", ".toml": "Data", ".xml": "Data",
}


def classify_extension(filename: str) -> str:
    return EXTENSION_CATEGORIES.get(Path(filename).suffix.casefold(), "Unclassified")


def scan_files(
    root: str | Path,
    *,
    include_hidden: bool = False,
    excluded_dirs: set[str] | None = None,
    batch_size: int = 512,
) -> Iterator[FileRecord]:
    """Yield regular files in batches of directory entries; never follows links."""
    base = Path(root).expanduser().resolve(strict=True)
    if not base.is_dir():
        raise NotADirectoryError(str(base))
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    excluded = DEFAULT_EXCLUDED_DIRS | (excluded_dirs or set())
    pending = [base]

    while pending:
        directory = pending.pop()
        try:
            with os.scandir(directory) as entries:
                batch: list[os.DirEntry[str]] = []
                for entry in entries:
                    batch.append(entry)
                    if len(batch) >= batch_size:
                        yield from _process_batch(base, batch, pending, excluded, include_hidden)
                        batch.clear()
                if batch:
                    yield from _process_batch(base, batch, pending, excluded, include_hidden)
        except (PermissionError, FileNotFoundError, NotADirectoryError):
            continue


def _process_batch(
    root: Path,
    entries: list[os.DirEntry[str]],
    pending: list[Path],
    excluded: set[str],
    include_hidden: bool,
) -> Iterator[FileRecord]:
    for entry in entries:
        try:
            info = entry.stat(follow_symlinks=False)
            attributes = getattr(info, "st_file_attributes", 0)
            hidden = entry.name.startswith(".") or bool(attributes & 0x2)
            system = bool(attributes & 0x4)
            if system or (hidden and not include_hidden):
                continue
            if stat_module.S_ISDIR(info.st_mode):
                if entry.name not in excluded:
                    pending.append(Path(entry.path))
                continue
            if not stat_module.S_ISREG(info.st_mode):
                continue
        except (PermissionError, FileNotFoundError, OSError):
            continue
        path = Path(entry.path)
        yield FileRecord(
            path=path.relative_to(root).as_posix(),
            name=entry.name,
            extension=path.suffix.casefold(),
            size=info.st_size,
            modified_ns=info.st_mtime_ns,
            category=classify_extension(entry.name),
        )
