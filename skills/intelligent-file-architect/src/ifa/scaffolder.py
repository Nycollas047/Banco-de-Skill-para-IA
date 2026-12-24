"""Versioned starter templates, created through OperationManager only."""

from __future__ import annotations

import re
from importlib.resources import files
from pathlib import Path
from typing import Iterator

from .operations import OperationManager


TEMPLATE_IDS = ("python", "rust")


def _project_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-_").lower()
    if not slug:
        raise ValueError("project name must contain letters or numbers")
    return slug


def scaffold(template_id: str, destination: str | Path, *, name: str) -> list[str]:
    template_id = template_id.casefold()
    if template_id not in TEMPLATE_IDS:
        raise ValueError(f"unknown template {template_id!r}; available: {', '.join(TEMPLATE_IDS)}")
    dest = Path(destination).expanduser().absolute()
    parent = dest.parent.resolve(strict=True)
    if not parent.is_dir():
        raise NotADirectoryError(str(parent))
    dest = parent / dest.name
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"destination already exists: {dest}")
    manager = OperationManager(parent)
    manager.create_directory(dest.name)
    slug = _project_slug(name)
    display_name = name.strip()
    module_name = slug.replace("-", "_")
    template_root = files("ifa").joinpath("templates", template_id)
    operation_ids: list[str] = []

    def walk(directory, prefix: Path = Path()) -> Iterator[tuple[object, Path]]:
        for item in sorted(directory.iterdir(), key=lambda entry: entry.name):
            relative = prefix / item.name
            yield item, relative
            if item.is_dir():
                yield from walk(item, relative)

    for item, relative in walk(template_root):
        relative_text = relative.as_posix()
        rendered_relative = Path(relative_text.replace("__project__", module_name))
        if item.is_dir():
            if not (dest / rendered_relative).exists():
                operation_ids.append(manager.create_directory((Path(dest.name) / rendered_relative).as_posix()))
            continue
        content = item.read_bytes().replace(b"{{PROJECT_SLUG}}", slug.encode("utf-8"))
        content = content.replace(b"{{PYTHON_MODULE}}", module_name.encode("utf-8"))
        content = content.replace(b"{{PROJECT_NAME}}", display_name.encode("utf-8"))
        operation_ids.append(manager.create_file((Path(dest.name) / rendered_relative).as_posix(), content))
    return operation_ids
