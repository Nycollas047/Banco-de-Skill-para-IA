"""Dry-run organization plans: by extension, or by folders chosen explicitly for each file."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .architecture import validate_directory
from .naming import normalize_filename
from .scanner import FileRecord, scan_files


# Files or folders that mean "moving things here breaks a program".
PROJECT_MARKERS = {".git", ".hg", ".svn", "package.json", "pyproject.toml", "setup.py", "requirements.txt",
                   "cargo.toml", "go.mod", "pom.xml", "build.gradle", "build.gradle.kts", "cmakelists.txt",
                   "makefile", "composer.json", "gemfile", "skill.md", "project.godot", "projectsettings"}
PROJECT_SUFFIXES = (".sln", ".csproj", ".uproject", ".xcodeproj")


def _in_use(name: str) -> bool:
    """Office lock files and unfinished downloads must stay where their program expects them."""
    return name.startswith("~$") or name.casefold().endswith((".part", ".crdownload"))


@dataclass(frozen=True)
class PlannedMove:
    source: str
    destination: str
    category: str
    status: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def project_marker(directory: Path) -> str | None:
    """Name of the entry that shows a folder is a code project, whose files refer to each other by path."""
    try:
        names = sorted(entry.name for entry in directory.iterdir())
    except OSError:
        return None
    for name in names:
        if name.casefold() in PROJECT_MARKERS or name.casefold().endswith(PROJECT_SUFFIXES):
            return name
    return None


def enclosing_project(root: Path) -> str | None:
    """Marker found at the root or above it, stopping before the home folder (which may hold dotfile repositories)."""
    home = Path.home().resolve()
    for directory in (root, *root.parents):
        if directory == home and directory != root:
            return None
        marker = project_marker(directory)
        if marker:
            return f"{directory / marker}"
    return None


def _nested_project(base: Path, relative: str) -> bool:
    return any(project_marker(base / parent) for parent in Path(relative).parents if parent != Path("."))


def _status(base: Path, path: str, collision: bool, root_project: str | None, allow_project: bool) -> str:
    if root_project:
        return "project_root"
    if not allow_project and _nested_project(base, path):
        return "inside_project"
    return "collision" if collision else "ready"


def plan_organization(
    root: str | Path,
    *,
    include_hidden: bool = False,
    recursive: bool = False,
    overrides: dict[str, str] | None = None,
    allow_project: bool = False,
    ignore: set[str] | None = None,
) -> list[PlannedMove]:
    """Plan moves by extension. `overrides` maps a file to a folder chosen after reading it ("." keeps it)."""
    base = Path(root).expanduser().resolve(strict=True)
    records = list(scan_files(base, include_hidden=include_hidden))
    existing_paths = {Path(item.path).as_posix().casefold() for item in records}
    scope = [item for item in records
             if not _in_use(item.name) and item.path not in (ignore or set())
             and (recursive or Path(item.path).parent == Path("."))]
    overrides = overrides or {}
    unknown = sorted(set(overrides) - {item.path for item in scope})
    if unknown:
        raise ValueError(f"files in the map were not found in the planned scope (subfolders need --recursive): {unknown}")
    targets = {}
    for item in scope:
        if item.path in overrides:
            chosen = overrides[item.path]
            targets[item.path] = "." if chosen == "." else validate_directory(chosen).as_posix()
        else:
            targets[item.path] = None if item.category == "Unclassified" else item.category

    def moves(item) -> bool:
        target = targets[item.path]
        return target not in (None, ".") and Path(item.path).parent.as_posix() != target

    destination_counts = Counter((Path(targets[item.path]) / item.name).as_posix().casefold()
                                 for item in scope if moves(item))
    root_project = None if allow_project else enclosing_project(base)

    result: list[PlannedMove] = []
    for item in scope:
        target = targets[item.path]
        if target is None:
            result.append(PlannedMove(item.path, item.path, item.category, "unclassified"))
            continue
        if not moves(item):
            if item.path in overrides:
                result.append(PlannedMove(item.path, item.path, target, "kept"))
            continue
        destination = (Path(target) / item.name).as_posix()
        key = destination.casefold()
        occupied_by_other = key in existing_paths and key != item.path.casefold()
        collision = (base / destination).exists() or occupied_by_other or destination_counts[key] > 1
        status = _status(base, item.path, collision, root_project, allow_project)
        result.append(PlannedMove(item.path, destination, target, status))
    return result


def plan_renames(root: str | Path, *, include_hidden: bool = False, recursive: bool = False,
                 allow_project: bool = False) -> list[PlannedMove]:
    base = Path(root).expanduser().resolve(strict=True)
    root_project = None if allow_project else enclosing_project(base)
    sibling_names: dict[str, set[str]] = {}
    normalized_counts: Counter[tuple[str, str]] = Counter()
    for item in scan_files(base, include_hidden=include_hidden):
        parent = Path(item.path).parent.as_posix()
        sibling_names.setdefault(parent, set()).add(item.name.casefold())
        normalized = normalize_filename(item.name)
        if normalized != item.name:
            normalized_counts[(parent, normalized.casefold())] += 1

    result: list[PlannedMove] = []
    for item in scan_files(base, include_hidden=include_hidden):
        if _in_use(item.name) or (not recursive and Path(item.path).parent != Path(".")):
            continue
        normalized = normalize_filename(item.name)
        if normalized == item.name:
            continue
        parent = Path(item.path).parent
        destination = (parent / normalized).as_posix()
        names = sibling_names.get(parent.as_posix(), set())
        key = (parent.as_posix(), normalized.casefold())
        collision = (
            normalized.casefold() in names and normalized.casefold() != item.name.casefold()
        ) or normalized_counts[key] > 1
        status = _status(base, item.path, (base / destination).exists() or collision, root_project, allow_project)
        result.append(PlannedMove(item.path, destination, item.category, status))
    return result
