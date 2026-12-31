"""Build the .skill archive that a person installs.

Usage: python3 tools/package_skill.py OUTPUT.skill

claude.ai saves at most 200 files in a skill, so the tests, benchmarks, these tools and the experimental lab stay in the
repository and are not packed. Nothing here is compressed inside the skill: a saved skill cannot hold another archive.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

SKILL = Path(__file__).resolve().parents[1]
DEVELOPMENT_ONLY = {"evaluations", "benchmarks", "tools", "lab"}
CACHES = {"__pycache__", ".pytest_cache", "dist"}
MAX_FILES = 200


def packaged_files() -> list[Path]:
    files = []
    for path in sorted(SKILL.rglob("*")):
        parts = path.relative_to(SKILL).parts
        if not path.is_file() or parts[0] in DEVELOPMENT_ONLY or CACHES & set(parts) or path.suffix == ".pyc":
            continue
        files.append(path)
    return files


def main(output: str) -> int:
    files = packaged_files()
    if len(files) > MAX_FILES:
        print(f"{len(files)} files; a saved skill holds at most {MAX_FILES}.", file=sys.stderr)
        return 1
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, Path(SKILL.name) / path.relative_to(SKILL))
    print(f"{len(files)} files -> {output}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1]))
