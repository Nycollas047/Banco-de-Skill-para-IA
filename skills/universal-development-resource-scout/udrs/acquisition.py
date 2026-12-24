from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .models import Resource


class ApprovalRequired(PermissionError):
    pass


@dataclass(frozen=True)
class DownloadApproval:
    resource_id: str
    url: str
    destination: str
    version: str | None
    approved_by_user: bool
    approved_at: str
    expected_size: int | None = None
    expected_sha256: str | None = None


class ApprovalManager:
    """Create a narrowly scoped approval record after the user has explicitly agreed."""

    def record(self, *, resource_id: str, url: str, destination: str, version: str | None,
               approved_by_user: bool, expected_size: int | None = None,
               expected_sha256: str | None = None) -> DownloadApproval:
        if approved_by_user is not True:
            raise ApprovalRequired("Explicit user approval is required before downloading")
        if expected_size is not None and expected_size < 0:
            raise ValueError("expected_size cannot be negative")
        if expected_sha256 is not None and (len(expected_sha256) != 64 or
                                             any(char not in "0123456789abcdefABCDEF" for char in expected_sha256)):
            raise ValueError("expected_sha256 must be a 64-character hexadecimal SHA-256")
        return DownloadApproval(resource_id=resource_id, url=url, destination=destination,
                                version=version, approved_by_user=True,
                                approved_at=datetime.now(timezone.utc).isoformat(),
                                expected_size=expected_size,
                                expected_sha256=expected_sha256.lower() if expected_sha256 else None)


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise HTTPError(req.full_url, code, "download redirects require a new explicit approval", headers, fp)


class DownloadManager:
    """Stream an explicitly approved HTTPS file into an isolated staging directory."""

    def __init__(self, staging_root: str | Path, *, max_size_bytes: int = 50_000_000,
                 opener=None, chunk_size: int = 64 * 1024):
        if max_size_bytes < 1:
            raise ValueError("max_size_bytes must be positive")
        self.staging_root = Path(staging_root).expanduser().resolve()
        self.max_size_bytes = max_size_bytes
        self.opener = opener or build_opener(RejectRedirect())
        self.chunk_size = min(max(chunk_size, 1024), 1024 * 1024)

    def download(self, resource: Resource, approval: DownloadApproval) -> dict:
        if not approval.approved_by_user:
            raise ApprovalRequired("Download approval is missing")
        url = approval.url
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError("Approved download URL must be HTTPS without embedded credentials")
        decoded_parts = [unquote(part) for part in parsed.path.split("/")]
        if any(part in {".", ".."} for part in decoded_parts):
            raise ValueError("Path traversal segments are not allowed in a download URL")
        filename = decoded_parts[-1]
        if not filename or filename in {".", ".."} or "\\" in filename or "/" in filename:
            raise ValueError("URL does not provide a safe file name")
        if resource.id != approval.resource_id or resource.version != approval.version:
            raise ApprovalRequired("Approval does not match the selected resource and version")
        target = Path(approval.destination).expanduser().resolve(strict=False)
        try:
            target.relative_to(self.staging_root)
        except ValueError as exc:
            raise ValueError("Approved destination must remain inside the staging directory") from exc
        if target.name != filename:
            raise ApprovalRequired("Approved destination filename does not match the approved URL")
        if target.exists() or target.is_symlink():
            raise FileExistsError("Refusing to overwrite an existing staging file")

        self.staging_root.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.parent.resolve().relative_to(self.staging_root)
        request = Request(url, headers={"Accept": "application/octet-stream", "User-Agent": "UDRS/0.1"})
        temp_path: Path | None = None
        digest = hashlib.sha256()
        total = 0
        try:
            with self.opener.open(request, timeout=20) as response:
                content_length = response.headers.get("Content-Length")
                if content_length and content_length.isdigit() and int(content_length) > self.max_size_bytes:
                    raise ValueError("Download exceeds configured size limit")
                if approval.expected_size is not None and content_length and content_length.isdigit() and int(content_length) != approval.expected_size:
                    raise ValueError("Download size differs from the approved size")
                with tempfile.NamedTemporaryFile(prefix=".udrs-", suffix=".part", dir=target.parent,
                                                 delete=False) as staged:
                    temp_path = Path(staged.name)
                    while True:
                        chunk = response.read(self.chunk_size)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > self.max_size_bytes:
                            raise ValueError("Download exceeded configured size limit")
                        digest.update(chunk)
                        staged.write(chunk)
            if approval.expected_size is not None and total != approval.expected_size:
                raise ValueError("Downloaded size differs from the approved size")
            actual_hash = digest.hexdigest()
            if approval.expected_sha256 and actual_hash != approval.expected_sha256:
                raise ValueError("SHA-256 does not match the approved digest")
            # A same-directory hard link publishes the complete file without overwriting a target.
            os.link(temp_path, target)
            temp_path.unlink()
            temp_path = None
            return {"status": "download_completed", "path": str(target), "size": total,
                    "sha256": actual_hash, "resource_id": resource.id,
                    "version": resource.version, "source_url": url,
                    "approved_at": approval.approved_at,
                    "executed": False, "extracted": False}
        except (HTTPError, URLError, TimeoutError) as exc:
            raise RuntimeError("Approved download failed; no file was accepted") from exc
        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
