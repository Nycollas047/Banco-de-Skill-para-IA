import json
from pathlib import Path

import pytest

from ifa.architecture import apply_architecture, load_directories, plan_architecture


def test_builtin_profile_creation_is_idempotent(tmp_path: Path):
    plan = plan_architecture(tmp_path, "church")
    assert any(item.path == "Ministries" for item in plan)
    first = apply_architecture(tmp_path, "church")
    second = apply_architecture(tmp_path, "church")
    assert first["created"] == len(plan)
    assert second["created"] == 0
    assert (tmp_path / "Finance").is_dir()


def test_custom_profile_is_validated_and_deduplicated(tmp_path: Path):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"directories": ["Work", "Work/Notes", "work"]}), encoding="utf-8")
    assert load_directories("custom", profile) == ["Work", "Work/Notes"]
    plan = plan_architecture(tmp_path, "custom", profile)
    assert [item.path for item in plan] == ["Work", "Work/Notes"]


@pytest.mark.parametrize("bad_path", ["../outside", "/absolute", "C:\\Windows", ".git/config", ".ifa/private", "CON/data"])
def test_custom_profile_rejects_escaping_or_protected_paths(tmp_path: Path, bad_path: str):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps({"directories": [bad_path]}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_directories("custom", profile)
