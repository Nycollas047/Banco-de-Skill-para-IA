#!/usr/bin/env python3
"""List the skills that really exist in some folders, with their size. Reads only."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def frontmatter(text: str) -> dict[str, str]:
    block = re.match(r"---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
    fields: dict[str, str] = {}
    key = None
    for line in (block.group(1).splitlines() if block else []):
        found = re.match(r"([\w-]+):[ \t]*(.*)$", line)
        if found:
            key, value = found.group(1), found.group(2).strip()
            fields[key] = "" if re.fullmatch(r"[>|][+-]?", value) else value.strip("\"'")
        elif key and line[:1] in (" ", "\t"):
            fields[key] = f"{fields[key]} {line.strip()}".strip()
    return fields


def catalog(roots: list[Path]) -> dict:
    skills, problems = [], []
    for root in roots:
        if not root.is_dir():
            problems.append(f"not a folder: {root}")
            continue
        for path in sorted({*root.glob("SKILL.md"), *root.glob("*/SKILL.md")}):
            if path.is_symlink():
                problems.append(f"skipped link: {path}")
                continue
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                problems.append(f"unreadable: {path}: {type(exc).__name__}")
                continue
            fields = frontmatter(text)
            if not fields.get("name") or not fields.get("description"):
                problems.append(f"missing name or description: {path}")
                continue
            skills.append({
                "name": fields["name"],
                "description": fields["description"],
                "path": str(path),
                "approx_instruction_tokens": len(text) // 4,
            })
    return {"skills": skills, "count": len(skills), "problems": problems,
            "note": "token figures are a rough estimate (characters / 4) of SKILL.md alone"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="folders that hold skill folders")
    report = catalog(parser.parse_args(argv).folders)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["skills"] else 1


if __name__ == "__main__":
    sys.exit(main())
