"""Audited, no-overwrite file operations and integrity-checked rollback."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class OperationError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class OperationManager:
    """All path arguments are relative to one explicit, existing directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(str(self.root))
        if _is_protected_system_root(self.root) or any(part.casefold() in _PROTECTED_COMPONENTS for part in self.root.parts):
            raise OperationError("selected root is a protected operating-system location")
        self.state_dir = self.root / ".ifa"
        self.manifest = self.state_dir / "operations.jsonl"
        # Groups every operation of one run so it can be undone together.
        self.batch_id: str | None = None

    def _path(self, relative: str | Path, *, must_exist: bool = False) -> Path:
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise OperationError("path must be relative and cannot traverse parents")
        protected = _PROTECTED_COMPONENTS
        if any(part.casefold() in protected for part in candidate.parts):
            raise OperationError("operation path enters a protected metadata directory")
        current = self.root
        for index, part in enumerate(candidate.parts):
            if part in {"", "."}:
                continue
            current = current / part
            try:
                mode = current.lstat().st_mode
            except FileNotFoundError:
                if must_exist:
                    raise OperationError("source path does not exist")
                continue
            except NotADirectoryError as exc:
                raise OperationError("a parent path component is not a directory") from exc
            if stat.S_ISLNK(mode):
                raise OperationError("symbolic links are not allowed in operation paths")
            if index < len(candidate.parts) - 1 and not stat.S_ISDIR(mode):
                raise OperationError("a parent path component is not a directory")
        return current

    def _record(self, operation_id: str, operation: str, status: str, **fields: Any) -> None:
        # The operation ledger is the manager's own state directory.
        if self.state_dir.is_symlink() or (self.state_dir.exists() and not self.state_dir.is_dir()):
            raise OperationError("IFA state path is not a regular directory")
        self.state_dir.mkdir(mode=0o700, exist_ok=True)
        if self.manifest.is_symlink() or (self.manifest.exists() and not self.manifest.is_file()):
            raise OperationError("manifest path is not a regular file")
        event = {
            "operation_id": operation_id,
            "operation": operation,
            "status": status,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "reversible": operation in {"move", "create_file"} and status == "completed",
            **({"batch_id": self.batch_id} if self.batch_id else {}),
            **fields,
        }
        data = (json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self._repair_torn_tail()
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(self.manifest, flags, 0o600)
        try:
            with os.fdopen(fd, "ab", closefd=True) as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        except Exception:
            raise

    def _repair_torn_tail(self) -> None:
        """An interrupted write can leave an unfinished last line; keep it from joining the next one."""
        if not self.manifest.exists():
            return
        fd = os.open(self.manifest, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0))
        with os.fdopen(fd, "r+b") as stream:
            size = stream.seek(0, os.SEEK_END)
            if size == 0:
                return
            stream.seek(size - 1)
            if stream.read(1) == b"\n":
                return
            stream.seek(0)
            data = stream.read()
            start = data.rfind(b"\n") + 1
            try:
                json.loads(data[start:])
                stream.write(b"\n")
            except (UnicodeDecodeError, json.JSONDecodeError):
                stream.truncate(start)

    def create_directory(self, relative: str | Path) -> str:
        target = self._path(relative)
        if target == self.root:
            raise OperationError("the selected root already exists")
        if target.exists():
            if target.is_dir() and not target.is_symlink():
                return "already_exists"
            raise OperationError("destination exists and is not a safe directory")
        parent = target.parent
        if not parent.is_dir():
            raise OperationError("parent directory does not exist")
        operation_id = f"op-{uuid.uuid4().hex}"
        base = {"path": target.relative_to(self.root).as_posix()}
        self._record(operation_id, "create_directory", "started", **base)
        try:
            target.mkdir()
        except OSError as exc:
            self._record(operation_id, "create_directory", "failed", **base, error=f"{type(exc).__name__}: {exc}")
            raise OperationError(str(exc)) from exc
        self._record(operation_id, "create_directory", "completed", **base)
        return operation_id

    def record_conflict(self, operation: str, source: str, destination: str, reason: str) -> str:
        operation_id = f"op-{uuid.uuid4().hex}"
        self._record(
            operation_id,
            operation,
            "conflict",
            original_path=source,
            new_path=destination,
            error=reason,
        )
        return operation_id

    def create_file(self, relative: str | Path, content: bytes) -> str:
        target = self._path(relative)
        if not target.parent.is_dir():
            raise OperationError("parent directory does not exist")
        if target.exists() or target.is_symlink():
            raise OperationError("destination exists; refusing to overwrite")
        operation_id = f"op-{uuid.uuid4().hex}"
        content_hash = hashlib.sha256(content).hexdigest()
        temp = target.parent / f".ifa-tmp-{uuid.uuid4().hex}"
        fields = {
            "path": target.relative_to(self.root).as_posix(),
            "temp_path": temp.relative_to(self.root).as_posix(),
            "content_sha256": content_hash,
        }
        self._record(operation_id, "create_file", "started", **fields)
        try:
            fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            temp_stat = temp.lstat()
            fields["file_device"] = temp_stat.st_dev
            fields["file_inode"] = temp_stat.st_ino
            self._record(operation_id, "create_file", "started", **fields)
            os.link(temp, target)
            if _sha256(target) != content_hash or not os.path.samefile(temp, target):
                raise OperationError("created file failed its integrity check")
            self._record(operation_id, "create_file", "completed", **fields)
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass
        except Exception as exc:
            linked = False
            try:
                linked = temp.exists() and target.exists() and os.path.samefile(temp, target)
            except OSError:
                pass
            if not linked:
                try:
                    temp.unlink(missing_ok=True)
                except OSError:
                    pass
                self._record(operation_id, "create_file", "failed", **fields, error=f"{type(exc).__name__}: {exc}")
            raise OperationError(str(exc)) from exc
        return operation_id

    def move_file(self, source: str | Path, destination: str | Path) -> str:
        src = self._path(source, must_exist=True)
        dst = self._path(destination)
        if src == dst:
            raise OperationError("source and destination are identical")
        source_stat = src.lstat()
        if not stat.S_ISREG(source_stat.st_mode):
            raise OperationError("only regular non-symlink files can be moved")
        if getattr(source_stat, "st_file_attributes", 0) & 0x4:
            raise OperationError("system-attribute files are protected")
        if not dst.parent.is_dir():
            raise OperationError("destination parent directory does not exist")
        if dst.exists() or dst.is_symlink():
            raise OperationError("destination exists; refusing to overwrite")

        try:
            content_hash = _sha256(src)
        except OSError as exc:
            raise OperationError(f"cannot read the source file: {exc.strerror}") from exc
        fields = {
            "original_path": src.relative_to(self.root).as_posix(),
            "new_path": dst.relative_to(self.root).as_posix(),
            "content_sha256": content_hash,
            "file_device": source_stat.st_dev,
            "file_inode": source_stat.st_ino,
        }
        operation_id = f"op-{uuid.uuid4().hex}"
        self._record(operation_id, "move", "started", **fields)
        try:
            # link() creates the destination atomically only if it does not exist.
            # Refuse cross-volume moves rather than falling back to a copy/replace.
            os.link(src, dst, follow_symlinks=False)
            if _sha256(dst) != content_hash or not os.path.samefile(src, dst):
                dst.unlink()
                raise OperationError("file changed during move; original path was preserved")
            src.unlink()
        except Exception as exc:
            partially_linked = False
            try:
                destination_matches = dst.exists() and _matches_identity(dst, (source_stat.st_dev, source_stat.st_ino)) and _sha256(dst) == content_hash
                partially_linked = destination_matches and (not src.exists() or os.path.samefile(src, dst))
            except OSError:
                pass
            if not partially_linked:
                self._record(operation_id, "move", "failed", **fields, error=f"{type(exc).__name__}: {exc}")
            raise OperationError(str(exc)) from exc
        self._record(operation_id, "move", "completed", **fields)
        return operation_id

    def rollback(self, operation_id: str) -> str:
        matching: list[dict[str, Any]] = []
        already_rolled_back = False
        for event in self.iter_manifest():
            if event.get("operation_id") == operation_id:
                matching.append(event)
            if event.get("operation") == "rollback" and event.get("reverses") == operation_id and event.get("status") == "completed":
                already_rolled_back = True
        if not matching:
            raise OperationError("operation id not found")
        completed = next((e for e in reversed(matching) if e.get("status") == "completed"), None)
        if completed is None:
            raise OperationError("operation has no completed event")
        if already_rolled_back:
            raise OperationError("operation was already rolled back")

        kind = completed.get("operation")
        rollback_id = f"op-{uuid.uuid4().hex}"
        if kind == "move":
            current = self._path(completed["new_path"], must_exist=True)
            original = self._path(completed["original_path"])
            self._require_unchanged(current, completed["content_sha256"], completed["file_device"], completed["file_inode"])
            if original.exists() or original.is_symlink():
                raise OperationError("original path is occupied; rollback refused")
            try:
                original.parent.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                raise OperationError(f"cannot recreate the original folder: {exc.strerror}") from exc
            self._record(rollback_id, "rollback", "started", reverses=operation_id, original_path=completed["new_path"], new_path=completed["original_path"])
            try:
                os.link(current, original, follow_symlinks=False)
                self._require_unchanged(original, completed["content_sha256"], completed["file_device"], completed["file_inode"])
                current.unlink()
            except Exception as exc:
                self._record(rollback_id, "rollback", "failed", reverses=operation_id, error=f"{type(exc).__name__}: {exc}")
                raise OperationError(str(exc)) from exc
        elif kind == "create_file":
            current = self._path(completed["path"], must_exist=True)
            self._require_unchanged(current, completed["content_sha256"], completed["file_device"], completed["file_inode"])
            self._record(rollback_id, "rollback", "started", reverses=operation_id, original_path=completed["path"])
            try:
                current.unlink()
            except OSError as exc:
                self._record(rollback_id, "rollback", "failed", reverses=operation_id, error=f"{type(exc).__name__}: {exc}")
                raise OperationError(str(exc)) from exc
        else:
            raise OperationError(f"rollback is not supported for operation type: {kind}")

        self._record(rollback_id, "rollback", "completed", reverses=operation_id)
        return rollback_id

    def record_run(self) -> None:
        """Mark that a run happened, even if it ends up moving nothing."""
        if self.batch_id:
            self._record(self.batch_id, "run", "completed")

    def undo_last_batch(self, *, skip_failed: bool = False) -> dict[str, Any]:
        """Roll back, newest first, the moves of the latest run that was not undone yet."""
        recovered = self.recover_pending() if self.manifest.exists() else []
        runs: dict[str, list[tuple[str, str]]] = {}
        folders: dict[str, list[str]] = {}
        reversed_ids: set[str] = set()
        closed: set[str] = set()
        for event in self.iter_manifest():
            if event.get("status") != "completed":
                continue
            kind = event.get("operation")
            if kind == "rollback":
                reversed_ids.add(event.get("reverses"))
            elif kind == "close_run":
                closed.add(event.get("closes"))
            elif event.get("batch_id"):
                moves = runs.setdefault(event["batch_id"], [])
                if kind == "move":
                    moves.append((event["operation_id"], event["new_path"]))
                elif kind == "create_directory":
                    folders.setdefault(event["batch_id"], []).append(event["path"])
        open_runs = [run for run in runs if run not in closed]
        if not open_runs:
            raise OperationError("there is no run left to undo")
        last = open_runs[-1]
        restored: list[str] = []
        failed: list[dict[str, str]] = []
        for operation_id, path in reversed(runs[last]):
            if operation_id in reversed_ids:
                continue
            try:
                self.rollback(operation_id)
                restored.append(path)
            except (OperationError, OSError) as exc:
                failed.append({"path": path, "operation_id": operation_id, "error": str(exc)})
        removed: list[str] = []
        for folder in reversed(folders.get(last, [])):  # children were created after their parents
            try:
                self._path(folder, must_exist=True).rmdir()  # only succeeds while the folder is empty
                removed.append(folder)
            except (OperationError, OSError):
                continue
        if not failed or skip_failed:
            self._record(f"op-{uuid.uuid4().hex}", "close_run", "completed", closes=last)
        result: dict[str, Any] = {"batch_id": last, "restored": len(restored), "restored_from": restored, "removed_folders": removed, "failed": failed}
        if recovered:
            result["recovered_first"] = recovered
        if not runs[last]:
            result["message"] = "the latest run moved nothing; run undo again to revert the one before it"
        elif failed and not skip_failed:
            result["message"] = "some files were left in place; use --skip-failed to move on to older runs"
        return result

    def recover_pending(self) -> list[dict[str, str]]:
        """Resolve interrupted journal entries only when file identity is provable."""
        pending: dict[str, dict[str, Any]] = {}
        for event in self.iter_manifest():
            operation_id = event["operation_id"]
            if event.get("status") == "started":
                pending[operation_id] = event
            elif operation_id in pending:
                pending.pop(operation_id)
        reversal_ids = {event.get("reverses") for event in pending.values() if event.get("operation") == "rollback"}
        completed_by_id: dict[str, dict[str, Any]] = {}
        if reversal_ids:
            for event in self.iter_manifest():
                if event.get("operation_id") in reversal_ids and event.get("operation") != "rollback" and event.get("status") == "completed":
                    completed_by_id[event["operation_id"]] = event

        outcomes: list[dict[str, str]] = []
        for operation_id, event in pending.items():
            kind = event.get("operation")
            result = "needs_review"
            error = "filesystem state does not match a safe recovery case"
            try:
                if kind == "move":
                    src = self._path(event["original_path"])
                    dst = self._path(event["new_path"])
                    expected = event["content_sha256"]
                    src_exists, dst_exists = src.exists(), dst.exists()
                    expected_identity = (event["file_device"], event["file_inode"])
                    if not src_exists and dst_exists and _matches_identity(dst, expected_identity) and _sha256(dst) == expected:
                        result, error = "completed", ""
                    elif src_exists and not dst_exists and _matches_identity(src, expected_identity) and _sha256(src) == expected:
                        result, error = "failed", "source remained unchanged; move did not finish"
                    elif src_exists and dst_exists and _matches_identity(src, expected_identity) and _matches_identity(dst, expected_identity) and _sha256(src) == expected and _sha256(dst) == expected and os.path.samefile(src, dst):
                        src.unlink()
                        result, error = "completed", ""
                elif kind == "create_file":
                    target = self._path(event["path"])
                    temp = self._path(event["temp_path"])
                    expected_identity = (event["file_device"], event["file_inode"]) if "file_device" in event and "file_inode" in event else None
                    if target.exists() and temp.exists() and os.path.samefile(target, temp) and (expected_identity is None or _matches_identity(target, expected_identity)) and _sha256(target) == event["content_sha256"]:
                        temp.unlink()
                        result, error = "completed", ""
                    elif not target.exists() and temp.exists() and _sha256(temp) == event["content_sha256"] and (expected_identity is None or _matches_identity(temp, expected_identity)):
                        temp.unlink()
                        result, error = "failed", "target was not created; staging file was removed"
                    elif not target.exists() and not temp.exists():
                        result, error = "failed", "target was not created"
                elif kind == "create_directory":
                    target = self._path(event["path"])
                    if not target.exists():
                        result, error = "failed", "directory was not created"
                    elif target.is_dir() and not target.is_symlink():
                        error = "directory exists; verify it was created by this operation"
                elif kind == "rollback":
                    reversed_event = completed_by_id.get(event.get("reverses", ""))
                    if reversed_event and reversed_event.get("operation") == "move":
                        old_path = self._path(event["new_path"])
                        current_path = self._path(event["original_path"])
                        expected = reversed_event["content_sha256"]
                        old_exists, current_exists = old_path.exists(), current_path.exists()
                        identity = (reversed_event["file_device"], reversed_event["file_inode"])
                        if old_exists and not current_exists and _matches_identity(old_path, identity) and _sha256(old_path) == expected:
                            result, error = "completed", ""
                        elif old_exists and current_exists and _matches_identity(old_path, identity) and _matches_identity(current_path, identity) and _sha256(old_path) == expected and _sha256(current_path) == expected and os.path.samefile(old_path, current_path):
                            current_path.unlink()
                            result, error = "completed", ""
                        elif not old_exists and current_exists and _matches_identity(current_path, identity) and _sha256(current_path) == expected:
                            result, error = "failed", "rollback did not move the file"
                    elif reversed_event and reversed_event.get("operation") == "create_file":
                        created = self._path(reversed_event["path"])
                        if not created.exists():
                            result, error = "completed", ""
                        elif _matches_identity(created, (reversed_event["file_device"], reversed_event["file_inode"])) and _sha256(created) == reversed_event["content_sha256"]:
                            result, error = "failed", "created file remains unchanged"
                else:
                    error = f"recovery is unsupported for {kind}"
            except (OSError, KeyError, OperationError) as exc:
                error = f"{type(exc).__name__}: {exc}"

            fields = {key: value for key, value in event.items() if key not in {"timestamp", "status", "operation", "operation_id", "reversible"}}
            self._record(operation_id, kind, result, **fields, **({"error": error} if error else {}))
            outcomes.append({"operation_id": operation_id, "status": result, "detail": error})
        return outcomes

    @staticmethod
    def _require_unchanged(path: Path, expected_hash: str, expected_device: int, expected_inode: int) -> None:
        if not path.is_file() or path.is_symlink():
            raise OperationError("file is missing or is no longer a regular file")
        if getattr(path.lstat(), "st_file_attributes", 0) & 0x4:
            raise OperationError("system-attribute files are protected")
        if not _matches_identity(path, (expected_device, expected_inode)) or _sha256(path) != expected_hash:
            raise OperationError("file changed after the operation; rollback refused")

    def read_manifest(self) -> list[dict[str, Any]]:
        return list(self.iter_manifest())

    def iter_manifest(self) -> Iterator[dict[str, Any]]:
        """Read journal rows incrementally; ignore only a torn final JSON line."""
        if self.state_dir.is_symlink():
            raise OperationError("IFA state path is a symbolic link")
        if self.manifest.is_symlink():
            raise OperationError("manifest path is a symbolic link")
        if not self.manifest.exists():
            return
        if not self.manifest.is_file():
            raise OperationError("manifest path is not a regular file")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(self.manifest, flags)
        except FileNotFoundError:
            return
        with os.fdopen(fd, "r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict):
                        raise OperationError(f"invalid manifest record at line {line_number}")
                    yield event
                except json.JSONDecodeError as exc:
                    if not line.endswith("\n"):
                        return
                    raise OperationError(f"invalid manifest record at line {line_number}") from exc


def _matches_identity(path: Path, expected: tuple[int, int]) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) == expected


_PROTECTED_COMPONENTS = {".ifa", ".git", ".codex", ".agents", ".aws", ".ssh", ".gnupg", ".kube", ".azure", ".config"}


def _is_protected_system_root(root: Path) -> bool:
    value = os.path.normcase(str(root)).rstrip(os.sep)
    anchors: set[str] = set()
    if os.name == "nt":
        anchors.update({
            os.path.normcase(os.environ.get("WINDIR", r"C:\Windows")).rstrip("\\/"),
            os.path.normcase(os.environ.get("ProgramFiles", r"C:\Program Files")).rstrip("\\/"),
            os.path.normcase(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")).rstrip("\\/"),
            os.path.normcase(os.environ.get("ProgramData", r"C:\ProgramData")).rstrip("\\/"),
        })
        drive, _ = os.path.splitdrive(value)
        if value == os.path.normcase(drive + os.sep).rstrip(os.sep):
            return True
    else:
        # Removable drives are mounted here; they are the user's own folders.
        if value.startswith("/run/media/"):
            return False
        anchors.update({
            "/bin", "/boot", "/dev", "/etc", "/lib", "/lib64", "/proc", "/root",
            "/run", "/sbin", "/sys", "/usr", "/var/lib", "/var/log", "/var/run",
            "/var/spool", "/var/cache", "/System", "/Library", "/Applications",
        })
        if value == "":
            return True
    for anchor in anchors:
        normalized = os.path.normcase(anchor).rstrip(os.sep)
        if value == normalized or value.startswith(normalized + os.sep):
            return True
    return value in {"", os.path.normcase(os.path.abspath(os.sep)).rstrip(os.sep)}
