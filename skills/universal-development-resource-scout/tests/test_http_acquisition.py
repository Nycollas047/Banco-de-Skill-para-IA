import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from urllib.error import HTTPError

from udrs.acquisition import ApprovalManager, ApprovalRequired, DownloadManager
from udrs.http import JsonHttpClient, ProviderError, SameHostHTTPSRedirect
from udrs.models import Resource


class FakeResponse:
    def __init__(self, body, headers=None):
        self.body = io.BytesIO(body)
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size=-1):
        return self.body.read(size)


class FakeOpener:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request, timeout))
        if self.error:
            raise self.error
        return self.response


class HttpTests(unittest.TestCase):
    def test_json_client_accepts_array_responses_for_release_endpoints(self):
        opener = FakeOpener(FakeResponse(b"[{\"tag_name\":\"v1\"}]"))
        result = JsonHttpClient(opener=opener, retries=0).request_json("github", "https://api.github.com/releases")
        self.assertEqual(result[0]["tag_name"], "v1")

    def test_json_client_rejects_oversized_and_malformed_payloads(self):
        oversized = JsonHttpClient(opener=FakeOpener(FakeResponse(b"12345")), max_response_bytes=4, retries=0)
        with self.assertRaises(ProviderError) as caught:
            oversized.request_json("test", "https://example.org/api")
        self.assertEqual(caught.exception.status, "response_too_large")
        malformed = JsonHttpClient(opener=FakeOpener(FakeResponse(b"not json")), retries=0)
        with self.assertRaises(ProviderError) as caught:
            malformed.request_json("test", "https://example.org/api")
        self.assertEqual(caught.exception.status, "invalid_response")

    def test_external_redirect_is_rejected(self):
        handler = SameHostHTTPSRedirect()
        from urllib.request import Request
        with self.assertRaises(HTTPError) as caught:
            handler.redirect_request(Request("https://api.github.com/resource"), None, 302, "Found", {},
                                     "https://attacker.example/resource")
        caught.exception.close()


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.resource = Resource(id="asset:1", name="asset", category="image_asset", description=None,
                                 provider="openverse", url="https://creator.example/asset",
                                 registry_url="https://api.openverse.org/v1/images/1/", registry_verified=True,
                                 version=None)

    def test_download_denied_without_explicit_approval(self):
        with self.assertRaises(ApprovalRequired):
            ApprovalManager().record(resource_id=self.resource.id, url="https://media.example/a.png",
                                     destination="/tmp/stage/a.png", version=None, approved_by_user=False)

    def test_approved_download_streams_to_staging_and_records_integrity(self):
        data = b"approved image bytes"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "staging"
            destination = root / "asset.png"
            approval = ApprovalManager().record(resource_id=self.resource.id,
                                                url="https://media.example/asset.png",
                                                destination=str(destination), version=None,
                                                approved_by_user=True, expected_size=len(data),
                                                expected_sha256=hashlib.sha256(data).hexdigest())
            opener = FakeOpener(FakeResponse(data, {"Content-Length": str(len(data))}))
            result = DownloadManager(root, opener=opener).download(self.resource, approval)
            self.assertEqual(Path(result["path"]).read_bytes(), data)
            self.assertEqual(result["sha256"], hashlib.sha256(data).hexdigest())
            self.assertFalse(result["executed"])
            self.assertFalse(result["extracted"])

    def test_wrong_digest_removes_partial_staged_file(self):
        data = b"wrong digest"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "staging"
            approval = ApprovalManager().record(resource_id=self.resource.id,
                                                url="https://media.example/asset.png",
                                                destination=str(root / "asset.png"), version=None,
                                                approved_by_user=True, expected_sha256="0" * 64)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                DownloadManager(root, opener=FakeOpener(FakeResponse(data))).download(self.resource, approval)
            self.assertFalse((root / "asset.png").exists())
            self.assertEqual(list(root.iterdir()), [])

    def test_download_rejects_external_destination_and_url_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "staging"
            manager = DownloadManager(root, opener=FakeOpener(FakeResponse(b"x")))
            outside = ApprovalManager().record(resource_id=self.resource.id,
                                               url="https://media.example/asset.png",
                                               destination=str(Path(tmp) / "outside.png"), version=None,
                                               approved_by_user=True)
            with self.assertRaisesRegex(ValueError, "inside the staging"):
                manager.download(self.resource, outside)
            traversal = ApprovalManager().record(resource_id=self.resource.id,
                                                 url="https://media.example/%2e%2e/asset.png",
                                                 destination=str(root / "asset.png"), version=None,
                                                 approved_by_user=True)
            with self.assertRaisesRegex(ValueError, "traversal"):
                manager.download(self.resource, traversal)

    def test_oversized_download_is_rejected_before_acceptance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "staging"
            approval = ApprovalManager().record(resource_id=self.resource.id,
                                                url="https://media.example/asset.png",
                                                destination=str(root / "asset.png"), version=None,
                                                approved_by_user=True)
            manager = DownloadManager(root, max_size_bytes=4,
                                      opener=FakeOpener(FakeResponse(b"12345", {"Content-Length": "5"})))
            with self.assertRaisesRegex(ValueError, "size limit"):
                manager.download(self.resource, approval)
            self.assertFalse((root / "asset.png").exists())


if __name__ == "__main__":
    unittest.main()
