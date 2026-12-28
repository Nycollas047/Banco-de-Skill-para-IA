"""Documentation that can be followed: links lead somewhere, the entry page stays short, nothing is orphaned."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

SKILL = Path(__file__).resolve().parents[2]
PAGES = [SKILL / "SKILL.md", *sorted((SKILL / "references").rglob("*.md"))]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(SKILL)))
def test_every_relative_link_exists(page):
    broken = [x for x in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8"))
              if not x.startswith(("http", "#", "mailto")) and not (page.parent / x.split("#")[0]).exists()]
    assert not broken, broken


def test_the_entry_page_is_short_enough_to_follow():
    assert len((SKILL / "SKILL.md").read_text(encoding="utf-8")) < 9000


def test_the_map_names_every_document():
    listed = (SKILL / "references" / "README.md").read_text(encoding="utf-8")
    missing = [p.name for p in PAGES[1:] if p.name != "README.md" and "licenses/" not in str(p.relative_to(SKILL)) and p.name not in listed]
    assert not missing, missing


def test_every_script_named_in_the_entry_page_exists():
    named = set(re.findall(r"\b([a-z_]+\.py)\b", (SKILL / "SKILL.md").read_text(encoding="utf-8")))
    assert named and all((SKILL / "scripts" / n).is_file() for n in named), named
