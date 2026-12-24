from __future__ import annotations

from urllib.parse import quote

from .base import SearchAdapter, safe_text
from ..http import ProviderError
from ..models import Resource


class OpenverseAdapter(SearchAdapter):
    provider = "openverse"
    registry_url = "https://api.openverse.org/v1"

    def search(self, query: str, limit: int = 10) -> list[Resource]:
        key = f"{query}|{limit}"
        def fetch():
            payload = self._request_json("openverse", f"{self.registry_url}/images/",
                                             params={"q": query[:200], "page_size": min(max(limit, 1), 20)})
            results = payload.get("results")
            if not isinstance(results, list):
                raise ProviderError("openverse", "invalid_response", "Openverse response omitted results")
            return [self._from_item(item) for item in results if isinstance(item, dict)]
        return self._cached("search", key, fetch)

    def get_metadata(self, resource_id: str) -> Resource:
        identifier = resource_id.removeprefix("openverse:").strip()
        if not identifier:
            raise ProviderError("openverse", "invalid_resource_id", "Openverse identifier is empty")
        payload = self._cached("metadata", identifier, lambda: self._request_json(
            "openverse", f"{self.registry_url}/images/{quote(identifier, safe='')}/"))
        return self._from_item(payload)

    def _from_item(self, item: dict) -> Resource:
        identifier = safe_text(item.get("id"))
        if not identifier:
            raise ProviderError("openverse", "invalid_response", "Openverse result omitted id")
        landing = safe_text(item.get("foreign_landing_url")) or safe_text(item.get("detail_url"))
        asset_url = safe_text(item.get("url"))
        license_id = safe_text(item.get("license"))
        license_url = safe_text(item.get("license_url"))
        api_url = safe_text(item.get("detail_url")) or f"{self.registry_url}/images/{quote(identifier, safe='')}/"
        return Resource(
            id=f"openverse:{identifier}", name=safe_text(item.get("title")) or identifier,
            category="image_asset", description=None, provider=self.provider,
            url=landing or api_url, registry_url=api_url, registry_verified=True,
            license_id=f"CC-{license_id.upper()}" if license_id and license_id.lower() not in {"pdm", "cc0"} else license_id,
            license_status="provider_reported" if license_id else "unknown", license_url=license_url,
            file_format=safe_text(item.get("filetype")), file_size=item.get("filesize") if isinstance(item.get("filesize"), int) else None,
            evidence=[self._evidence("Openverse indexed asset and license metadata", api_url)],
            provider_reported={"media_url": asset_url, "creator": safe_text(item.get("creator")),
                               "creator_url": safe_text(item.get("creator_url")),
                               "provider": safe_text(item.get("provider")), "source": safe_text(item.get("source")),
                               "license_version": safe_text(item.get("license_version")),
                               "attribution": safe_text(item.get("attribution")),
                               "indexed_on": safe_text(item.get("indexed_on")),
                               "mature": item.get("mature"), "width": item.get("width"), "height": item.get("height")},
        )
