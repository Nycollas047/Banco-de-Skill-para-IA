from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
import threading
import time
from typing import Any

from ..cache import BoundedTTLCache
from ..http import JsonHttpClient, ProviderError
from ..models import Evidence, Resource


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def license_fields(identifier: str | None, url: str | None = None) -> dict:
    return {
        "license_id": identifier,
        "license_status": "provider_reported" if identifier else "unknown",
        "license_url": url,
    }


class SearchAdapter(ABC):
    provider: str
    registry_url: str

    def __init__(self, http: JsonHttpClient | None = None, cache: BoundedTTLCache | None = None):
        self.http = http or JsonHttpClient()
        self.cache = cache or BoundedTTLCache()
        self.minimum_request_interval = 0.0
        self._request_lock = threading.Lock()
        self._last_request = 0.0

    @abstractmethod
    def search(self, query: str, limit: int = 10) -> list[Resource]:
        raise NotImplementedError

    @abstractmethod
    def get_metadata(self, resource_id: str) -> Resource:
        raise NotImplementedError

    def get_versions(self, resource_id: str) -> dict:
        return {"status": "unsupported", "versions": None}

    def get_license(self, resource_id: str) -> dict:
        resource = self.get_metadata(resource_id)
        return {"status": resource.license_status, "identifier": resource.license_id,
                "source_url": resource.license_url}

    def get_documentation(self, resource_id: str) -> dict:
        resource = self.get_metadata(resource_id)
        return {"status": "available" if resource.provider_reported.get("documentation_url") else "unknown",
                "url": resource.provider_reported.get("documentation_url")}

    def check_availability(self, resource_id: str) -> dict:
        try:
            resource = self.get_metadata(resource_id)
        except ProviderError as exc:
            return {"status": exc.status, "available": False}
        return {"status": "available", "available": True, "version": resource.version}

    def _cached(self, category: str, key: str, fetch):
        scoped_key = f"{self.provider}:{key}"
        value = self.cache.get(category, scoped_key)
        if value is not None:
            return value
        value = fetch()
        self.cache.set(category, scoped_key, value)
        return value

    def _request_json(self, provider: str, url: str, **kwargs):
        if self.minimum_request_interval:
            with self._request_lock:
                elapsed = time.monotonic() - self._last_request
                if elapsed < self.minimum_request_interval:
                    time.sleep(self.minimum_request_interval - elapsed)
                self._last_request = time.monotonic()
                return self.http.request_json(provider, url, **kwargs)
        return self.http.request_json(provider, url, **kwargs)

    def _evidence(self, claim: str, url: str, source_type: str = "provider") -> Evidence:
        return Evidence(claim=claim, source_url=url, source_type=source_type, retrieved_at=utc_now())
