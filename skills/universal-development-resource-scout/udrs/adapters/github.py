from __future__ import annotations

from urllib.parse import quote

from .base import CANDIDATES, SearchAdapter, blend_popular, license_fields, most_used, safe_text
from ..http import ProviderError
from ..models import Resource


class GitHubAdapter(SearchAdapter):
    provider = "github"
    registry_url = "https://api.github.com"

    def search(self, query: str, limit: int = 10) -> list[Resource]:
        key = f"{query}|{limit}"
        def fetch():
            payload = self._request_json("github", f"{self.registry_url}/search/repositories",
                                             params={"q": query, "per_page": CANDIDATES},
                                             headers={"Accept": "application/vnd.github+json"})
            items = payload.get("items")
            if not isinstance(items, list):
                raise ProviderError("github", "invalid_response", "GitHub search omitted items")
            relevant = [item for item in items if isinstance(item, dict)]
            popular = most_used(relevant, query, lambda item: item.get("stargazers_count"),
                                lambda item: (item.get("full_name"), item.get("description"), *(item.get("topics") or [])))
            found = blend_popular(relevant, popular, min(max(limit, 1), CANDIDATES), lambda item: item.get("full_name"))
            return [self._from_item(item) for item in found]
        return self._cached("search", key, fetch)

    def get_metadata(self, resource_id: str) -> Resource:
        key = resource_id.strip("/")
        if key.count("/") != 1:
            raise ProviderError("github", "invalid_resource_id", "Expected owner/repository")
        payload = self._cached("metadata", key, lambda: self._request_json(
            "github", f"{self.registry_url}/repos/{quote(key, safe='/')}"))
        return self._from_item(payload)

    def get_versions(self, resource_id: str) -> dict:
        key = resource_id.strip("/")
        if key.count("/") != 1:
            raise ProviderError("github", "invalid_resource_id", "Expected owner/repository")
        payload = self._request_json("github", f"{self.registry_url}/repos/{quote(key, safe='/')}/releases",
                                         params={"per_page": 20})
        return {"status": "available", "versions": [
            {"version": item.get("tag_name"), "release_date": item.get("published_at"),
             "url": item.get("html_url")} for item in payload if isinstance(item, dict)
        ]} if isinstance(payload, list) else {"status": "invalid_response", "versions": None}

    def _from_item(self, item: dict) -> Resource:
        full_name = safe_text(item.get("full_name"))
        if not full_name:
            raise ProviderError("github", "invalid_response", "Repository response omitted full_name")
        url = safe_text(item.get("html_url")) or f"https://github.com/{full_name}"
        license_info = item.get("license") if isinstance(item.get("license"), dict) else {}
        license_id = safe_text(license_info.get("spdx_id"))
        if license_id in {"NOASSERTION", "NONE"}:
            license_id = None
        lic_url = safe_text(license_info.get("url")) if license_id else None
        evidence = [self._evidence("repository metadata", f"{self.registry_url}/repos/{full_name}")]
        if license_id:
            evidence.append(self._evidence("license classification reported by GitHub", lic_url or url))
        archived = item.get("archived") if isinstance(item.get("archived"), bool) else None
        return Resource(
            id=f"github:{full_name}", name=full_name, category="repository",
            description=safe_text(item.get("description")), provider=self.provider,
            url=url, registry_url=f"https://github.com/{full_name}", registry_verified=True,
            version=None, language=safe_text(item.get("language")),
            license_id=license_id, license_status="provider_reported" if license_id else "unknown",
            license_url=lic_url, archived=archived,
            last_activity=safe_text(item.get("pushed_at")),
            maintenance_status="archived" if archived else ("activity_date_reported" if item.get("pushed_at") else "unknown"),
            evidence=evidence,
            provider_reported={"stars": item.get("stargazers_count"), "forks": item.get("forks_count"),
                               "default_branch": safe_text(item.get("default_branch")),
                               "homepage": safe_text(item.get("homepage")),
                               "documentation_url": None,
                               "repository_license": license_id},
        )
