"""Portable environment inspection; this module never changes the filesystem."""

from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path
from typing import Any


def inspect_environment(path: str | Path) -> dict[str, Any]:
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(str(root))

    usage = shutil.disk_usage(root)
    name_max: int | None = None
    if hasattr(os, "pathconf"):
        try:
            name_max = int(os.pathconf(root, "PC_NAME_MAX"))
        except (OSError, ValueError):
            pass

    return {
        "system": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "root": str(root),
        "readable": os.access(root, os.R_OK),
        "writable": os.access(root, os.W_OK),
        "free_bytes": usage.free,
        "name_max_bytes": name_max,
        "filesystem_type": None,
        "monitoring": "portable on-demand scan",
    }
