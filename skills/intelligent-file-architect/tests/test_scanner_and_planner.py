from pathlib import Path

import pytest

from ifa.organizer import plan_organization
from ifa.organizer import plan_renames
from ifa.scanner import classify_extension, scan_files


def test_scanner_classifies_metadata_and_preserves_unicode(tmp_path: Path):
    (tmp_path / "Relatório final.pdf").write_bytes(b"not inspected")
    (tmp_path / "mystery.bin").write_bytes(b"x")
    (tmp_path / ".private.txt").write_text("hidden", encoding="utf-8")
    found = {record.name: record for record in scan_files(tmp_path)}
    assert found["Relatório final.pdf"].category == "Documents"
    assert found["mystery.bin"].category == "Unclassified"
    assert ".private.txt" not in found
    assert classify_extension("FOO.PDF") == "Documents"


def test_scanner_does_not_follow_directory_or_file_symlinks(tmp_path: Path):
    inside = tmp_path / "inside"
    inside.mkdir()
    (inside / "safe.txt").write_text("safe")
    outside = tmp_path.parent / f"{tmp_path.name}-outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    try:
        (tmp_path / "linked-dir").symlink_to(outside, target_is_directory=True)
        (tmp_path / "linked-file.txt").symlink_to(outside / "secret.txt")
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    try:
        names = {record.name for record in scan_files(tmp_path)}
        assert "safe.txt" in names
        assert "secret.txt" not in names
        assert "linked-file.txt" not in names
    finally:
        (outside / "secret.txt").unlink(missing_ok=True)
        outside.rmdir()


def test_plan_reports_collision_and_unknown_without_moving(tmp_path: Path):
    (tmp_path / "one.pdf").write_text("one")
    (tmp_path / "Documents").mkdir()
    (tmp_path / "Documents" / "one.pdf").write_text("two")
    (tmp_path / "opaque.bin").write_text("x")
    plan = {item.source: item for item in plan_organization(tmp_path)}
    assert plan["one.pdf"].status == "collision"
    assert plan["opaque.bin"].status == "unclassified"
    assert (tmp_path / "one.pdf").read_text() == "one"
    assert (tmp_path / "Documents" / "one.pdf").read_text() == "two"


def test_plan_preserves_casefold_collisions_for_other_platforms(tmp_path: Path):
    (tmp_path / "Receipt.pdf").write_text("one")
    (tmp_path / "receipt.PDF").write_text("two")
    plan = plan_organization(tmp_path)
    assert len(plan) == 2
    assert all(item.status == "collision" for item in plan)


def test_organized_location_is_idempotent(tmp_path: Path):
    (tmp_path / "receipt.csv").write_text("amount")
    from ifa.operations import OperationManager

    manager = OperationManager(tmp_path)
    manager.create_directory("Spreadsheets")
    manager.move_file("receipt.csv", "Spreadsheets/receipt.csv")
    assert plan_organization(tmp_path) == []


def test_rename_plan_normalizes_only_mechanical_parts_and_detects_collisions(tmp_path: Path):
    (tmp_path / "Relatório final?.pdf").write_text("a")
    (tmp_path / "Relatório final*.pdf").write_text("b")
    plan = plan_renames(tmp_path)
    assert len(plan) == 2
    assert {item.destination for item in plan} == {"Relatório_final.pdf"}
    assert all(item.status == "collision" for item in plan)
    assert (tmp_path / "Relatório final?.pdf").exists()


def test_scanner_handles_one_hundred_thousand_files_in_a_stream(tmp_path: Path):
    import os

    for index in range(100_000):
        fd = os.open(tmp_path / f"f{index:06}.txt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(fd)
    count = sum(1 for _ in scan_files(tmp_path, batch_size=256))
    assert count == 100_000
