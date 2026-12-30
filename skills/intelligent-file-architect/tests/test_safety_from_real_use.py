import json
from pathlib import Path

import pytest

from ifa.cli import main
from ifa.naming import normalize_filename
from ifa.operations import OperationManager, _is_protected_system_root


@pytest.mark.parametrize("name", ["__init__.py", "__main__.py", "_config.yml", ".env", ".bashrc", "a__b.txt", "nota_.md"])
def test_meaningful_underscores_and_dots_are_kept(name: str):
    assert normalize_filename(name) == name


def test_bad_characters_are_still_cleaned():
    assert normalize_filename("Relatório   final?.pdf") == "Relatório_final.pdf"


def test_torn_journal_line_does_not_break_undo(tmp_path: Path, capsys):
    (tmp_path / "a.pdf").write_text("a")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    with (tmp_path / ".ifa" / "operations.jsonl").open("ab") as stream:
        stream.write(b'{"operation_id":"op-x","opera')
    (tmp_path / "b.pdf").write_text("b")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "b.pdf").exists()


def test_undo_after_an_empty_run_says_so_before_touching_older_ones(tmp_path: Path, capsys):
    (tmp_path / "a.pdf").write_text("a")
    main(["organize", str(tmp_path), "--apply"])
    main(["organize", str(tmp_path), "--apply"])
    capsys.readouterr()
    assert main(["undo", str(tmp_path)]) == 0
    assert "moved nothing" in json.loads(capsys.readouterr().out)["message"]
    assert (tmp_path / "Documents" / "a.pdf").exists()
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "a.pdf").exists()


def test_a_changed_file_does_not_block_older_runs_forever(tmp_path: Path, capsys):
    (tmp_path / "a.pdf").write_text("a")
    main(["organize", str(tmp_path), "--apply"])
    (tmp_path / "b.pdf").write_text("b")
    main(["organize", str(tmp_path), "--apply"])
    (tmp_path / "Documents" / "b.pdf").write_text("edited")
    assert main(["undo", str(tmp_path)]) == 1
    assert main(["undo", str(tmp_path), "--skip-failed"]) == 1
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "a.pdf").exists()
    assert (tmp_path / "Documents" / "b.pdf").read_text() == "edited"


def test_undo_recreates_removed_subfolders(tmp_path: Path, capsys):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.pdf").write_text("a")
    main(["organize", str(tmp_path), "--apply", "--recursive"])
    (tmp_path / "sub").rmdir()
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "sub" / "a.pdf").exists()


def test_apply_lists_files_and_skips_lock_files(tmp_path: Path, capsys):
    (tmp_path / "a.pdf").write_text("a")
    (tmp_path / "~$report.docx").write_text("lock")
    main(["organize", str(tmp_path), "--apply"])
    report = json.loads(capsys.readouterr().out)
    assert report["files"] == [{"from": "a.pdf", "to": "Documents/a.pdf"}]
    assert "undo" in report and (tmp_path / "~$report.docx").exists()


def test_removable_drives_are_not_system_folders():
    assert not _is_protected_system_root(Path("/run/media/user/usb"))
    assert _is_protected_system_root(Path("/run/user"))
    assert OperationManager
