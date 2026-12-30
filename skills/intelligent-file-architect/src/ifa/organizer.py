"""Dry-run organization plans based only on high-confidence extensions."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .naming import normalize_filename
from .scanner import FileRecord, scan_files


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


def plan_organization(root: str | Path, *, include_hidden: bool = False, recursive: bool = False) -> list[PlannedMove]:
    base = Path(root).expanduser().resolve(strict=True)
    existing_paths: set[str] = set()
    destination_counts: Counter[str] = Counter()
    for item in scan_files(base, include_hidden=include_hidden):
        normalized_source = Path(item.path).as_posix().casefold()
        existing_paths.add(normalized_source)
        if item.category != "Unclassified" and Path(item.path).parent.as_posix() != item.category:
            destination_counts[(Path(item.category) / item.name).as_posix().casefold()] += 1

    result: list[PlannedMove] = []
    for item in scan_files(base, include_hidden=include_hidden):
        if _in_use(item.name) or (not recursive and Path(item.path).parent != Path(".")):
            continue
        if item.category == "Unclassified":
            result.append(PlannedMove(item.path, item.path, item.category, "unclassified"))
            continue
        destination = (Path(item.category) / item.name).as_posix()
        if Path(item.path).parent.as_posix() == item.category:
            continue
        normalized_destination = destination.casefold()
        occupied_by_other = normalized_destination in existing_paths and normalized_destination != item.path.casefold()
        collision = (base / destination).exists() or occupied_by_other or destination_counts[normalized_destination] > 1
        status = "collision" if collision else "ready"
        result.append(PlannedMove(item.path, destination, item.category, status))
    return result


def plan_renames(root: str | Path, *, include_hidden: bool = False, recursive: bool = False) -> list[PlannedMove]:
    base = Path(root).expanduser().resolve(strict=True)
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
        if (base / destination).exists() or collision:
            status = "collision"
        else:
            status = "ready"
        result.append(PlannedMove(item.path, destination, item.category, status))
    return result
