from __future__ import annotations

import re
from urllib.parse import quote

from .base import SearchAdapter, safe_text
from ..http import ProviderError
from ..models import Resource


class PyPIAdapter(SearchAdapter):
    provider = "pypi"
    registry_url = "https://pypi.org/pypi"

    def search(self, query: str, limit: int = 10) -> list[Resource]:
        # PyPI's supported JSON API is project-name lookup, not full-text discovery.
        candidate = query.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", candidate):
            raise ProviderError("pypi", "unsupported_query",
                                "PyPI's public JSON API supports exact project lookup, not full-text search")
        try:
            return [self.get_metadata(candidate)]
        except ProviderError as exc:
            if exc.status == "not_found":
                return []
            raise

    def get_metadata(self, resource_id: str) -> Resource:
        name = resource_id.removeprefix("pypi:").strip()
        if not name:
            raise ProviderError("pypi", "invalid_resource_id", "Package name is empty")
        encoded = quote(name, safe="")
        payload = self._cached("metadata", name.lower(), lambda: self._request_json(
            "pypi", f"{self.registry_url}/{encoded}/json"))
        info = payload.get("info")
        if not isinstance(info, dict):
            raise ProviderError("pypi", "invalid_response", "PyPI response omitted project info")
        urls = payload.get("urls") if isinstance(payload.get("urls"), list) else []
        dates = [item.get("upload_time_iso_8601") for item in urls if isinstance(item, dict) and item.get("upload_time_iso_8601")]
        latest_date = max(dates) if dates else None
        project_urls = info.get("project_urls") if isinstance(info.get("project_urls"), dict) else {}
        homepage = safe_text(info.get("home_page")) or next(
            (safe_text(value) for key, value in project_urls.items()
             if "home" in key.lower() or "source" in key.lower()), None)
        license_id = safe_text(info.get("license_expression")) or safe_text(info.get("license"))
        license_url = next((safe_text(value) for key, value in project_urls.items()
                            if "license" in key.lower() and safe_text(value)), None)
        if license_id and len(license_id) > 120:
            license_id = None
        requires = info.get("requires_dist")
        name = safe_text(info.get("name")) or name
        metadata_url = f"{self.registry_url}/{encoded}/json"
        return Resource(
            id=f"pypi:{name}", name=name, category="library", description=safe_text(info.get("summary")),
            provider=self.provider, url=homepage or f"https://pypi.org/project/{quote(name, safe='')}/",
            registry_url=f"https://pypi.org/project/{quote(name, safe='')}/", registry_verified=True,
            version=safe_text(info.get("version")), release_date=latest_date, last_activity=latest_date,
            maintenance_status="latest_release_date_reported" if latest_date else "unknown",
            language="Python", runtime_requirement=safe_text(info.get("requires_python")),
            platforms=None, license_id=license_id,
            license_status="provider_reported" if license_id else "unknown",
            license_url=license_url,
            dependencies=list(requires) if isinstance(requires, list) else None,
            dependency_count=len(requires) if isinstance(requires, list) else None,
            evidence=[self._evidence("PyPI project JSON metadata", metadata_url)],
            provider_reported={"classifiers": info.get("classifiers") if isinstance(info.get("classifiers"), list) else [],
                               "project_urls": project_urls,
                               "documentation_url": next((safe_text(value) for key, value in project_urls.items()
                                                          if "doc" in key.lower()), None),
                               "latest_file_size": max((item.get("size", 0) for item in urls
                                                        if isinstance(item, dict) and isinstance(item.get("size"), int)), default=None),
                               "vulnerabilities": payload.get("vulnerabilities")},
        )
