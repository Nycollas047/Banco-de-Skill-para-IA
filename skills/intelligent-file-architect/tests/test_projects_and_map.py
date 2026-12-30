import json

import pytest

from ifa.cli import main
from ifa.organizer import plan_organization, plan_renames


def make(root, *names):
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")


def snapshot(root):
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".ifa" not in p.parts)


@pytest.mark.parametrize("command", ["organize", "rename"])
def test_project_folder_is_not_changed_without_permission(tmp_path, command, capsys):
    make(tmp_path, "pyproject.toml", "My Script.py", "docs/Guide One.md")
    before = snapshot(tmp_path)
    assert main([command, str(tmp_path), "--apply", "--recursive"]) == 2
    assert snapshot(tmp_path) == before and not (tmp_path / ".ifa").exists()
    assert "code project" in capsys.readouterr().err


def test_folder_inside_a_project_is_protected_and_permission_releases_it(tmp_path):
    make(tmp_path, "repo/SKILL.md", "repo/docs/a.md")
    docs = tmp_path / "repo" / "docs"
    assert [item.status for item in plan_organization(docs)] == ["project_root"]
    assert [item.status for item in plan_organization(docs, allow_project=True)] == ["ready"]


def test_project_subfolder_is_skipped_and_loose_files_still_move(tmp_path):
    make(tmp_path, "photo.png", "game/package.json", "game/sprite.png")
    statuses = {item.source: item.status for item in plan_organization(tmp_path, recursive=True)}
    assert statuses["photo.png"] == "ready"
    assert statuses["game/sprite.png"] == "inside_project"
    assert {item.status for item in plan_renames(tmp_path, recursive=True) if item.source.startswith("game/")} <= {"inside_project"}


def test_same_name_in_an_untouched_subfolder_is_not_a_collision(tmp_path):
    make(tmp_path, "notes.md", "old/notes.md")
    assert [(item.source, item.status) for item in plan_organization(tmp_path)] == [("notes.md", "ready")]


def test_map_chooses_folders_applies_and_undoes(tmp_path):
    root = tmp_path / "downloads"
    make(root, "boleto.pdf", "curriculo.docx", "misterio.bin", "foto.png")
    chosen = tmp_path / "map.json"
    chosen.write_text(json.dumps({"boleto.pdf": "Financeiro/Boletos", "curriculo.docx": ".", "misterio.bin": "Revisar"}))
    before = snapshot(root)
    assert main(["organize", str(root), "--map", str(chosen), "--apply"]) == 0
    assert snapshot(root) == ["Financeiro/Boletos/boleto.pdf", "Images/foto.png", "Revisar/misterio.bin", "curriculo.docx"]
    assert main(["undo", str(root)]) == 0
    assert snapshot(root) == before
    assert [p.name for p in root.iterdir() if p.is_dir()] == [".ifa"]


def test_undo_keeps_a_created_folder_that_received_new_content(tmp_path):
    make(tmp_path, "foto.png")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    make(tmp_path, "Images/depois.png")
    assert main(["undo", str(tmp_path)]) == 0
    assert snapshot(tmp_path) == ["Images/depois.png", "foto.png"]


@pytest.mark.parametrize("chosen", [{"a.pdf": "../fora"}, {"a.pdf": "/etc"}, {"a.pdf": ".git/x"}, {"nao-existe.pdf": "X"}])
def test_map_rejects_unsafe_folders_and_unknown_files(tmp_path, chosen):
    make(tmp_path, "a.pdf")
    with pytest.raises(ValueError):
        plan_organization(tmp_path, overrides=chosen)
