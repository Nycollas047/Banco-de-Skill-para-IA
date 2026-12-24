from pathlib import Path

import pytest

from ifa.operations import OperationError, OperationManager


def test_move_is_manifested_and_can_be_rolled_back(tmp_path: Path):
    (tmp_path / "source.txt").write_text("original bytes", encoding="utf-8")
    manager = OperationManager(tmp_path)
    manager.create_directory("Documents")
    operation_id = manager.move_file("source.txt", "Documents/source.txt")
    assert not (tmp_path / "source.txt").exists()
    assert (tmp_path / "Documents/source.txt").read_text() == "original bytes"
    events = [e for e in manager.read_manifest() if e["operation_id"] == operation_id]
    assert [e["status"] for e in events] == ["started", "completed"]
    assert events[-1]["reversible"] is True
    manager.rollback(operation_id)
    assert (tmp_path / "source.txt").read_text() == "original bytes"
    assert not (tmp_path / "Documents/source.txt").exists()


def test_collision_never_overwrites(tmp_path: Path):
    (tmp_path / "source.txt").write_text("source")
    (tmp_path / "target.txt").write_text("target")
    manager = OperationManager(tmp_path)
    with pytest.raises(OperationError, match="overwrite"):
        manager.move_file("source.txt", "target.txt")
    assert (tmp_path / "source.txt").read_text() == "source"
    assert (tmp_path / "target.txt").read_text() == "target"


def test_rollback_refuses_a_file_changed_after_move(tmp_path: Path):
    (tmp_path / "source.txt").write_text("before")
    manager = OperationManager(tmp_path)
    operation_id = manager.move_file("source.txt", "renamed.txt")
    (tmp_path / "renamed.txt").write_text("after")
    with pytest.raises(OperationError, match="changed"):
        manager.rollback(operation_id)
    assert (tmp_path / "renamed.txt").read_text() == "after"


def test_rollback_refuses_a_replacement_with_identical_bytes(tmp_path: Path):
    (tmp_path / "source.txt").write_bytes(b"same bytes")
    manager = OperationManager(tmp_path)
    operation_id = manager.move_file("source.txt", "renamed.txt")
    replacement = tmp_path / "replacement.tmp"
    replacement.write_bytes(b"same bytes")
    replacement.replace(tmp_path / "renamed.txt")
    with pytest.raises(OperationError, match="changed"):
        manager.rollback(operation_id)
    assert (tmp_path / "renamed.txt").read_bytes() == b"same bytes"


def test_operation_paths_reject_symlinks_and_parent_traversal(tmp_path: Path):
    (tmp_path / "real.txt").write_text("safe")
    other = tmp_path.parent / f"{tmp_path.name}-other.txt"
    other.write_text("outside")
    manager = OperationManager(tmp_path)
    try:
        (tmp_path / "link.txt").symlink_to(other)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    with pytest.raises(OperationError, match="symbolic links"):
        manager.move_file("link.txt", "copy.txt")
    with pytest.raises(OperationError, match="traverse"):
        manager.move_file("../other.txt", "copy.txt")
    with pytest.raises(OperationError, match="protected"):
        manager.create_file(".git/config", b"blocked")
    assert other.read_text() == "outside"


def test_operation_manager_refuses_sensitive_directory_roots(tmp_path: Path):
    sensitive = tmp_path / ".ssh"
    sensitive.mkdir()
    with pytest.raises(OperationError, match="protected"):
        OperationManager(sensitive)


def test_recover_finishes_move_interrupted_after_link(tmp_path: Path):
    (tmp_path / "source.txt").write_text("payload")
    manager = OperationManager(tmp_path)
    (tmp_path / "target.txt").parent.mkdir(exist_ok=True)
    # Create the state that can occur after destination linking but before source unlink.
    import os
    os.link(tmp_path / "source.txt", tmp_path / "target.txt")
    import hashlib
    checksum = hashlib.sha256(b"payload").hexdigest()
    identity = (tmp_path / "source.txt").stat()
    operation_id = "op-interrupted"
    manager._record(operation_id, "move", "started", original_path="source.txt", new_path="target.txt", content_sha256=checksum, file_device=identity.st_dev, file_inode=identity.st_ino)
    result = manager.recover_pending()
    assert result == [{"operation_id": operation_id, "status": "completed", "detail": ""}]
    assert not (tmp_path / "source.txt").exists()
    assert (tmp_path / "target.txt").read_text() == "payload"


def test_create_file_rollback_only_removes_unchanged_created_file(tmp_path: Path):
    manager = OperationManager(tmp_path)
    operation_id = manager.create_file("new.txt", b"starter")
    manager.rollback(operation_id)
    assert not (tmp_path / "new.txt").exists()
    operation_id = manager.create_file("another.txt", b"starter")
    (tmp_path / "another.txt").write_bytes(b"user edit")
    with pytest.raises(OperationError, match="changed"):
        manager.rollback(operation_id)
    assert (tmp_path / "another.txt").read_bytes() == b"user edit"


def test_manifest_ignores_only_a_torn_final_record(tmp_path: Path):
    manager = OperationManager(tmp_path)
    manager.create_file("known.txt", b"safe")
    valid_records = len(manager.read_manifest())
    with manager.manifest.open("ab") as stream:
        stream.write(b'{"operation_id":"op-torn"')
    assert len(manager.read_manifest()) == valid_records
