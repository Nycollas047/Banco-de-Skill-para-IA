from pathlib import Path

import pytest

from ifa.environment import inspect_environment
from ifa.scaffolder import scaffold


def test_environment_reports_platform_and_space(tmp_path: Path):
    info = inspect_environment(tmp_path)
    assert info["system"]
    assert info["free_bytes"] > 0
    assert info["root"] == str(tmp_path.resolve())


def test_python_scaffold_is_created_without_running_code(tmp_path: Path):
    destination = tmp_path / "my-project"
    operation_ids = scaffold("python", destination, name="My Project")
    assert operation_ids
    assert (destination / "pyproject.toml").is_file()
    assert (destination / "src" / "my_project" / "__init__.py").is_file()
    smoke = (destination / "tests" / "test_smoke.py").read_text()
    assert "import my_project" in smoke
    assert "{{" not in smoke
    assert (tmp_path / ".ifa" / "operations.jsonl").is_file()


def test_scaffold_refuses_existing_destination_and_unknown_template(tmp_path: Path):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        scaffold("rust", existing, name="Rust Project")
    with pytest.raises(ValueError, match="unknown template"):
        scaffold("unity", tmp_path / "new", name="New")
    assert (existing / "keep.txt").read_text() == "keep"
