#!/usr/bin/env python3
"""List the skills that really exist in some folders, with their size. Reads only."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

IGNORED = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "build"}
TEXT_DOCS = ("references", "docs")


def read_header(text: str) -> tuple[dict[str, str], list[str]]:
    """Read the simple YAML subset used in SKILL.md headers and report what looks broken."""
    block = re.match(r"---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)", text, re.S)
    fields: dict[str, str] = {}
    quoted: dict[str, str] = {}
    warnings: list[str] = []
    key = None
    for line in (block.group(1).splitlines() if block else []):
        found = re.match(r"([\w-]+):[ \t]*(.*)$", line)
        if found:
            key, value = found.group(1), found.group(2).strip()
            if re.fullmatch(r"[>|][+\-0-9]*", value):
                value = ""
            elif value[:1] in ("'", '"'):
                quoted[key] = value[0]
            else:
                value = re.split(r"\s#", value)[0].rstrip()
                if ": " in value:
                    warnings.append(f"'{key}' has ': ' without quotes, which strict YAML rejects")
            fields[key] = value
        elif key and line[:1] in (" ", "\t"):
            fields[key] = f"{fields[key]} {line.strip()}".strip()
    for name, mark in quoted.items():
        value = fields[name]
        if len(value) > 1 and value.endswith(mark):
            value = value[1:-1]
            value = value.replace("''", "'") if mark == "'" else re.sub(r'\\(["\\])', r"\1", value)
        fields[name] = value
    return fields, warnings


def frontmatter(text: str) -> dict[str, str]:
    return read_header(text)[0]


def find_skill_files(root: Path) -> list[Path]:
    found = []
    for folder, subfolders, files in os.walk(root):  # does not follow linked folders
        subfolders[:] = [name for name in subfolders if name not in IGNORED]
        linked = [name for name in subfolders if (Path(folder) / name).is_symlink()]
        found.extend(Path(folder) / name / "SKILL.md" for name in linked
                     if (Path(folder) / name / "SKILL.md").is_file())
        if "SKILL.md" in files:
            found.append(Path(folder) / "SKILL.md")
    return sorted(found)


def extras(folder: Path) -> dict[str, int]:
    """Size of what SKILL.md can pull in later: reading material and scripts."""
    reference_chars = scripts = 0
    for name in TEXT_DOCS:
        for path in (folder / name).rglob("*.md"):
            if path.is_file() and not path.is_symlink():
                reference_chars += path.stat().st_size
    for path in (folder / "scripts").rglob("*.py"):
        scripts += path.is_file()
    return {"approx_reference_tokens": reference_chars // 4, "script_files": scripts}


def catalog(roots: list[Path]) -> dict:
    skills, problems, seen = [], [], set()
    for root in roots:
        if not root.is_dir():
            problems.append(f"not a folder: {root}")
            continue
        files = find_skill_files(root)
        if not files:
            problems.append(f"no SKILL.md found under: {root}")
        for path in files:
            if path.is_symlink() or path.parent.is_symlink():
                problems.append(f"skipped link: {path}")
                continue
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                problems.append(f"unreadable: {path}: {type(exc).__name__}")
                continue
            fields, warnings = read_header(text)
            if not fields.get("name") or not fields.get("description"):
                problems.append(f"missing name or description: {path}")
                continue
            problems.extend(f"{path}: {warning}" for warning in warnings)
            folder = path.resolve().parent
            if fields["name"] != folder.name:
                problems.append(f"{path}: name '{fields['name']}' differs from folder '{folder.name}'")
            skills.append({
                "name": fields["name"],
                "description": fields["description"],
                "path": str(path),
                "approx_instruction_tokens": len(text) // 4,
                **extras(folder),
            })
    names = [skill["name"] for skill in skills]
    problems.extend(f"name used by more than one skill: {name}"
                    for name in sorted({n for n in names if names.count(n) > 1}))
    return {"skills": skills, "count": len(skills), "problems": problems,
            "note": "token figures are rough (size / 4); references cost context only when read, "
                    "scripts only when their source is read"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="folders to search for SKILL.md files")
    report = catalog(parser.parse_args(argv).folders)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["skills"] else 1


if __name__ == "__main__":
    sys.exit(main())
