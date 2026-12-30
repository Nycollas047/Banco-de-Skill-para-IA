from pathlib import Path

from ifa.cli import main


def test_organize_keeps_subfolders_unless_recursive(tmp_path: Path, capsys):
    (tmp_path / "project" / "src").mkdir(parents=True)
    (tmp_path / "project" / "src" / "main.py").write_text("x")
    (tmp_path / "loose.pdf").write_text("y")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    assert (tmp_path / "project" / "src" / "main.py").exists()
    assert (tmp_path / "Documents" / "loose.pdf").exists()


def test_undo_restores_the_whole_last_run_only(tmp_path: Path, capsys):
    (tmp_path / "a.pdf").write_text("a")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    (tmp_path / "b.png").write_text("b")
    (tmp_path / "c.txt").write_text("c")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "b.png").exists() and (tmp_path / "c.txt").exists()
    assert (tmp_path / "Documents" / "a.pdf").exists()
    assert main(["undo", str(tmp_path)]) == 0
    assert (tmp_path / "a.pdf").exists()
    assert main(["undo", str(tmp_path)]) == 2
