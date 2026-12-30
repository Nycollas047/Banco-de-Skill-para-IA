from __future__ import annotations

from urllib.parse import quote

from .base import CANDIDATES, SearchAdapter, blend_popular, most_used, safe_text
from ..http import ProviderError
from ..models import Resource


def _monthly_downloads(item: dict):
    downloads = item.get("downloads")
    return downloads.get("monthly") if isinstance(downloads, dict) else None


class NpmAdapter(SearchAdapter):
    provider = "npm"
    registry_url = "https://registry.npmjs.org"
    search_url = "https://registry.npmjs.org/-/v1/search"

    def search(self, query: str, limit: int = 10) -> list[Resource]:
        key = f"{query}|{limit}"
        def fetch():
            payload = self._request_json("npm", self.search_url,
                                             params={"text": query, "size": CANDIDATES})
            objects = payload.get("objects")
            if not isinstance(objects, list):
                raise ProviderError("npm", "invalid_response", "npm search omitted objects")
            relevant = [item for item in objects if isinstance(item, dict) and isinstance(item.get("package"), dict)]
            popular = most_used(relevant, query, _monthly_downloads,
                                lambda item: (item["package"].get("name"), item["package"].get("description"),
                                              *(item["package"].get("keywords") or [])))
            found = blend_popular(relevant, popular, min(max(limit, 1), CANDIDATES),
                                  lambda item: item["package"].get("name"))
            return [self._from_search(item) for item in found]
        return self._cached("search", key, fetch)

    def get_metadata(self, resource_id: str) -> Resource:
        name = resource_id.removeprefix("npm:").strip()
        if not name or name.startswith("-"):
            raise ProviderError("npm", "invalid_resource_id", "Invalid npm package name")
        # The /latest route avoids retrieving a full packument with every historical version.
        encoded = quote(name, safe="")
        payload = self._cached("metadata", name, lambda: self._request_json(
            "npm", f"{self.registry_url}/{encoded}/latest"))
        return self._from_version(name, payload)

    def get_versions(self, resource_id: str) -> dict:
        name = resource_id.removeprefix("npm:").strip()
        payload = self._request_json("npm", f"{self.registry_url}/{quote(name, safe='')}" )
        times = payload.get("time")
        return {"status": "available", "versions": [
            {"version": version, "release_date": times.get(version) if isinstance(times, dict) else None}
            for version in (payload.get("versions") or {}).keys()
        ]} if isinstance(payload.get("versions"), dict) else {"status": "unsupported", "versions": None}

    def _from_search(self, item: dict) -> Resource:
        package = item.get("package") if isinstance(item.get("package"), dict) else {}
        name = safe_text(package.get("name"))
        if not name:
            raise ProviderError("npm", "invalid_response", "npm search item omitted package name")
        links = package.get("links") if isinstance(package.get("links"), dict) else {}
        repository = safe_text(links.get("repository"))
        project_url = repository.removeprefix("git+").removesuffix(".git") if repository else None
        url = project_url if project_url and project_url.startswith("https://") else f"https://www.npmjs.com/package/{quote(name, safe='')}"
        license_id = safe_text(package.get("license"))
        return Resource(
            id=f"npm:{name}", name=name, category="library", description=safe_text(package.get("description")),
            provider=self.provider, url=url, registry_url=f"https://www.npmjs.com/package/{quote(name, safe='')}",
            registry_verified=True, version=safe_text(package.get("version")),
            license_id=license_id, license_status="provider_reported" if license_id else "unknown",
            license_url=None,
            last_activity=safe_text(package.get("date")),
            maintenance_status="publish_date_reported" if package.get("date") else "unknown",
            evidence=[self._evidence("npm registry search metadata", self.search_url)],
            provider_reported={"publisher": package.get("publisher"), "repository": repository,
                               "monthly_downloads": _monthly_downloads(item),
                               "homepage": safe_text(links.get("homepage")),
                               "documentation_url": None,
                               "keywords": package.get("keywords") if isinstance(package.get("keywords"), list) else None},
        )

    def _from_version(self, name: str, item: dict) -> Resource:
        repository = item.get("repository")
        repository_url = repository.get("url") if isinstance(repository, dict) else repository
        repository_url = safe_text(repository_url)
        if repository_url:
            repository_url = repository_url.removeprefix("git+").removesuffix(".git")
        project_url = repository_url if repository_url and repository_url.startswith("https://") else (
            safe_text(item.get("homepage")) if safe_text(item.get("homepage")) and
            safe_text(item.get("homepage")).startswith("https://") else
            f"https://www.npmjs.com/package/{quote(name, safe='')}")
        license_id = safe_text(item.get("license"))
        dependencies = item.get("dependencies") if isinstance(item.get("dependencies"), dict) else None
        metadata_url = f"{self.registry_url}/{quote(name, safe='')}/latest"
        return Resource(
            id=f"npm:{name}", name=name, category="library", description=safe_text(item.get("description")),
            provider=self.provider, url=project_url,
            registry_url=f"https://www.npmjs.com/package/{quote(name, safe='')}", registry_verified=True,
            version=safe_text(item.get("version")), license_id=license_id,
            license_status="provider_reported" if license_id else "unknown",
            license_url=None, dependencies=list(dependencies or {}) if dependencies is not None else None,
            dependency_count=len(dependencies) if dependencies is not None else None,
            evidence=[self._evidence("npm package version metadata", metadata_url)],
            provider_reported={"repository": repository_url, "homepage": safe_text(item.get("homepage")),
                               "documentation_url": None,
                               "engines": item.get("engines") if isinstance(item.get("engines"), dict) else None},
        )
