from __future__ import annotations

from urllib.parse import quote

from .base import CANDIDATES, SearchAdapter, blend_popular, most_used, safe_text
from ..http import ProviderError
from ..models import Resource


class CratesAdapter(SearchAdapter):
    provider = "crates.io"
    registry_url = "https://crates.io/api/v1"

    def __init__(self, http=None, cache=None):
        super().__init__(http, cache)
        self.minimum_request_interval = 1.0

    def search(self, query: str, limit: int = 10) -> list[Resource]:
        key = f"{query}|{limit}"
        def fetch():
            relevant = self._search_page(query)
            try:
                # Relevance alone can leave out the libraries everyone uses (reqwest for "http").
                widely_used = self._search_page(query, sort="recent-downloads")
            except ProviderError:
                widely_used = []
            popular = most_used(relevant + widely_used, query, lambda item: item.get("recent_downloads") or item.get("downloads"),
                                lambda item: (item.get("id"), item.get("description"), *(item.get("keywords") or [])))
            found = blend_popular(relevant, popular, min(max(limit, 1), CANDIDATES),
                                  lambda item: item.get("id") or item.get("name"))
            return [self._with_license(self._from_item(item)) for item in found]
        return self._cached("search", key, fetch)

    def _search_page(self, query: str, **extra) -> list[dict]:
        payload = self._request_json("crates.io", f"{self.registry_url}/crates",
                                     params={"q": query, "per_page": CANDIDATES, **extra},
                                     headers={"User-Agent": self.http.user_agent})
        crates = payload.get("crates")
        if not isinstance(crates, list):
            raise ProviderError("crates.io", "invalid_response", "crates.io search omitted crates")
        return [item for item in crates if isinstance(item, dict)]

    def _with_license(self, resource: Resource) -> Resource:
        """The search endpoint omits licenses; the version record has them."""
        if resource.license_id or not resource.version:
            return resource
        url = f"{self.registry_url}/crates/{quote(resource.name, safe='')}/{quote(resource.version, safe='')}"
        try:
            payload = self._request_json("crates.io", url, headers={"User-Agent": self.http.user_agent})
        except ProviderError:
            return resource
        record = payload.get("version") if isinstance(payload, dict) else None
        license_id = safe_text(record.get("license")) if isinstance(record, dict) else None
        if license_id:
            resource.license_id, resource.license_status = license_id, "provider_reported"
            resource.evidence.append(self._evidence("crate version record", url))
        return resource

    def get_metadata(self, resource_id: str) -> Resource:
        name = resource_id.removeprefix("crates:").strip()
        payload = self._cached("metadata", name, lambda: self._request_json(
            "crates.io", f"{self.registry_url}/crates/{quote(name, safe='')}"))
        item = payload.get("crate")
        if not isinstance(item, dict):
            raise ProviderError("crates.io", "invalid_response", "crates.io metadata omitted crate")
        return self._from_item(item)

    def get_versions(self, resource_id: str) -> dict:
        name = resource_id.removeprefix("crates:").strip()
        payload = self._request_json("crates.io", f"{self.registry_url}/crates/{quote(name, safe='')}/versions",
                                         params={"per_page": 20})
        versions = payload.get("versions")
        if not isinstance(versions, list):
            return {"status": "invalid_response", "versions": None}
        return {"status": "available", "versions": [
            {"version": item.get("num"), "release_date": item.get("created_at"),
             "yanked": item.get("yanked")} for item in versions if isinstance(item, dict)
        ]}

    def _from_item(self, item: dict) -> Resource:
        name = safe_text(item.get("id")) or safe_text(item.get("name"))
        if not name:
            raise ProviderError("crates.io", "invalid_response", "Crate response omitted name")
        license_id = safe_text(item.get("license"))
        repository = safe_text(item.get("repository"))
        if repository and repository.startswith("git+"):
            repository = repository[4:]
        url = repository if repository and repository.startswith("https://") else f"https://crates.io/crates/{quote(name)}"
        metadata_url = f"{self.registry_url}/crates/{quote(name, safe='')}"
        return Resource(
            id=f"crates:{name}", name=name, category="library",
            description=safe_text(item.get("description")), provider=self.provider,
            url=url, registry_url=f"https://crates.io/crates/{quote(name)}", registry_verified=True,
            version=safe_text(item.get("max_stable_version")) or safe_text(item.get("max_version")) or safe_text(item.get("default_version")),
            license_id=license_id, license_status="provider_reported" if license_id else "unknown",
            license_url=None,
            last_activity=safe_text(item.get("updated_at")),
            maintenance_status="update_date_reported" if item.get("updated_at") else "unknown",
            evidence=[self._evidence("crate registry metadata", metadata_url)],
            provider_reported={"downloads": item.get("downloads"), "recent_downloads": item.get("recent_downloads"),
                               "created_at": item.get("created_at"), "updated_at": item.get("updated_at"),
                               "documentation_url": safe_text(item.get("documentation")),
                               "homepage": safe_text(item.get("homepage")),
                               "repository": safe_text(item.get("repository")),
                               "keywords": item.get("keywords") if isinstance(item.get("keywords"), list) else None},
        )
