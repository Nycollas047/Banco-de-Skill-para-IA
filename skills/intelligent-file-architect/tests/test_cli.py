import json
from pathlib import Path

from ifa.cli import main
from ifa.operations import OperationManager


def test_organize_cli_logs_collision_without_touching_either_file(tmp_path: Path, capsys):
    (tmp_path / "invoice.pdf").write_text("source")
    (tmp_path / "Documents").mkdir()
    (tmp_path / "Documents" / "invoice.pdf").write_text("existing")
    assert main(["organize", str(tmp_path), "--apply"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["moved"] == 0
    assert report["skipped"][0]["status"] == "collision"
    events = OperationManager(tmp_path).read_manifest()
    assert any(event["status"] == "conflict" for event in events)
    assert (tmp_path / "invoice.pdf").read_text() == "source"
    assert (tmp_path / "Documents" / "invoice.pdf").read_text() == "existing"


def test_organize_cli_defaults_to_dry_run(tmp_path: Path, capsys):
    (tmp_path / "note.txt").write_text("note")
    assert main(["organize", str(tmp_path)]) == 0
    capsys.readouterr()
    assert (tmp_path / "note.txt").exists()
    assert not (tmp_path / "Documents").exists()
