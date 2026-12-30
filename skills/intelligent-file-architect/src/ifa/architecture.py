"""Validated directory profiles and idempotent architecture planning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from importlib.resources import files
from pathlib import Path, PureWindowsPath

from .operations import OperationError, OperationManager


BUILTIN_PROFILES = ("personal", "corporate", "education", "church", "software-development")
PROTECTED_COMPONENTS = {".ifa", ".git", ".codex", ".agents", ".aws", ".ssh", ".gnupg", ".kube", ".azure", ".config"}
WINDOWS_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


@dataclass(frozen=True)
class DirectoryPlan:
    path: str
    status: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def validate_directory(value: str) -> Path:
    """A portable relative folder that stays inside the root and out of protected metadata."""
    path = Path(value)
    windows_path = PureWindowsPath(value)
    if not value.strip() or path.is_absolute() or windows_path.is_absolute() or windows_path.drive or "\\" in value or ".." in path.parts or any(part in {"", "."} for part in path.parts):
        raise ValueError(f"unsafe directory path: {value!r}")
    if any(part.casefold() in PROTECTED_COMPONENTS for part in path.parts):
        raise ValueError(f"path enters a protected metadata directory: {value!r}")
    if any(part.endswith((".", " ")) or part.split(".")[0].casefold() in WINDOWS_RESERVED or any(char in part for char in '<>:"|?*') for part in path.parts):
        raise ValueError(f"directory path is not portable across supported filesystems: {value!r}")
    return path


def load_directories(profile: str, custom_file: str | Path | None = None) -> list[str]:
    profile = profile.casefold()
    if profile == "custom":
        if custom_file is None:
            raise ValueError("custom profile requires --from-json")
        raw = json.loads(Path(custom_file).expanduser().read_text(encoding="utf-8"))
    else:
        if profile not in BUILTIN_PROFILES:
            raise ValueError(f"unknown profile {profile!r}; available: {', '.join(BUILTIN_PROFILES)}, custom")
        resource = files("ifa").joinpath("profiles", f"{profile}.json")
        raw = json.loads(resource.read_text(encoding="utf-8"))
    directories = raw.get("directories") if isinstance(raw, dict) else None
    if not isinstance(directories, list) or not all(isinstance(item, str) for item in directories):
        raise ValueError("profile must contain a string array named 'directories'")

    validated: list[str] = []
    seen: set[str] = set()
    for value in directories:
        path = validate_directory(value)
        normalized = path.as_posix()
        key = normalized.casefold()
        if key not in seen:
            validated.append(normalized)
            seen.add(key)
    return sorted(validated, key=lambda item: (item.count("/"), item.casefold()))


def plan_architecture(root: str | Path, profile: str, custom_file: str | Path | None = None) -> list[DirectoryPlan]:
    base = Path(root).expanduser().resolve(strict=True)
    result: list[DirectoryPlan] = []
    for relative in load_directories(profile, custom_file):
        target = base / relative
        if target.is_symlink() or (target.exists() and not target.is_dir()):
            status = "collision"
        elif target.is_dir():
            status = "already_exists"
        else:
            status = "ready"
        result.append(DirectoryPlan(relative, status))
    return result


def apply_architecture(root: str | Path, profile: str, custom_file: str | Path | None = None) -> dict[str, object]:
    manager = OperationManager(root)
    plan = plan_architecture(root, profile, custom_file)
    created = 0
    failed: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    for item in plan:
        if item.status != "ready":
            skipped.append(item.to_dict())
            if item.status == "collision":
                manager.record_conflict("create_directory", item.path, item.path, "directory destination is occupied")
            continue
        try:
            manager.create_directory(item.path)
            created += 1
        except OperationError as exc:
            failed.append({"path": item.path, "error": str(exc)})
    return {"created": created, "failed": failed, "skipped": skipped, "manifest": str(manager.manifest)}
