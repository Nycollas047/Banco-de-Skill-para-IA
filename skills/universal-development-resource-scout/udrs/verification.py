from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .cache import BoundedTTLCache
from .http import JsonHttpClient, ProviderError
from .models import Evidence, Resource


KNOWN_LICENSES = {
    "MIT", "MIT-CMU", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "MPL-2.0",
    "GPL-2.0", "GPL-3.0", "LGPL-2.1", "LGPL-3.0", "AGPL-3.0", "CC0-1.0",
    "CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-NC-4.0", "CC-BY-NC-SA-4.0",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _license_kind(identifier: str | None) -> str | None:
    if not identifier:
        return None
    value = identifier.strip().upper().replace(" ", "")
    aliases = {"CC0": "CC0-1.0", "PDM": "CC0-1.0", "CC-BY": "CC-BY-4.0",
               "CC-BY-SA": "CC-BY-SA-4.0", "CC-BY-NC": "CC-BY-NC-4.0",
               "CC-BY-NC-SA": "CC-BY-NC-SA-4.0"}
    return aliases.get(value, identifier.strip())


class VerificationEngine:
    """Conservative metadata-based checks; never treats absent evidence as a pass."""

    def verify_license(self, resource: Resource, commercial_usage: bool | None = None) -> dict[str, Any]:
        identifier = _license_kind(resource.license_id)
        parts = [p.strip("() ") for p in re.split(r"\s+OR\s+|/", identifier or "")]
        if len(parts) > 1:
            permissive = [p for p in parts if p in {"MIT", "MIT-CMU", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"}]
            identifier = permissive[0] if permissive else identifier
        if not identifier:
            result = {"status": "unknown", "identifier": None, "commercial_use": "unknown",
                      "obligations": [], "source_url": resource.license_url}
        elif identifier not in KNOWN_LICENSES:
            result = {"status": "ambiguous_or_custom", "identifier": identifier,
                      "commercial_use": "unknown", "obligations": ["Review the license text and distribution terms"],
                      "source_url": resource.license_url}
        else:
            is_nc = "NC" in identifier.upper() or "NONCOMMERCIAL" in identifier.upper()
            obligations: list[str] = []
            if is_nc:
                obligations.append("Noncommercial restriction prohibits commercial use under this license")
            if identifier in {"MIT", "MIT-CMU", "ISC", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "CC-BY-4.0"}:
                obligations.append("Attribution or license notice obligations may apply; review the license text")
            if "SA" in identifier.upper():
                obligations.append("Share-alike terms may apply to adaptations or redistributed material")
            if identifier.startswith(("GPL-", "LGPL-", "AGPL-", "MPL-")):
                obligations.append("Copyleft or file-level reciprocity obligations may affect distribution")
            commercial = "restricted" if is_nc else "allowed_with_obligations"
            result = {"status": "provider_reported", "identifier": identifier,
                      "commercial_use": commercial, "obligations": obligations,
                      "source_url": resource.license_url}
        if commercial_usage is True and result["commercial_use"] == "unknown":
            result["decision"] = "requires_further_verification"
        elif commercial_usage is True and result["commercial_use"] == "restricted":
            result["decision"] = "incompatible"
        elif commercial_usage is False and result["commercial_use"] == "restricted":
            result["decision"] = "compatible_with_stated_noncommercial_use"
        elif result["commercial_use"] == "restricted":
            result["decision"] = "commercial_restriction_present"
        else:
            result["decision"] = "unresolved" if result["commercial_use"] == "unknown" else "review_obligations"
        resource.commercial_use = result["commercial_use"]
        resource.license_obligations = result["obligations"]
        resource.assessment["license"] = result
        return result

    def verify_compatibility(self, resource: Resource, context: dict[str, Any]) -> dict[str, Any]:
        required_languages = context.get("languages") or []
        required_platforms = context.get("platforms") or []
        language_status = "unknown"
        platform_status = "unknown"
        if required_languages:
            ecosystem_language = {"crates.io": "Rust", "npm": "JavaScript", "pypi": "Python"}.get(resource.provider)
            candidate_language = resource.language or ecosystem_language
            if candidate_language and any(candidate_language.lower() == language.lower() or
                                          (candidate_language == "JavaScript" and language == "TypeScript")
                                          for language in required_languages):
                language_status = "likely_compatible" if resource.provider == "github" else "verified_compatible"
            elif ecosystem_language:
                language_status = "incompatible"
        if required_platforms:
            if resource.platforms is None:
                platform_status = "unknown"
            else:
                missing = [platform for platform in required_platforms
                           if platform.lower() not in {item.lower() for item in resource.platforms}]
                platform_status = "incompatible" if missing else "verified_compatible"
        elif not required_languages:
            language_status = "not_required"
        hard_failure = "incompatible" in (language_status, platform_status)
        all_checked = (not required_languages or language_status in {"verified_compatible", "likely_compatible"}) and \
                      (not required_platforms or platform_status == "verified_compatible")
        if hard_failure:
            overall = "incompatible"
        elif all_checked and (required_languages or required_platforms):
            overall = "verified_compatible" if "likely_compatible" not in (language_status, platform_status) else "likely_compatible"
        else:
            overall = "unknown"
        result = {"status": overall, "language_status": language_status,
                  "platform_status": platform_status, "required_languages": required_languages,
                  "required_platforms": required_platforms,
                  "tested": False, "evidence_note": "Documentation or registry metadata only; no build was run"}
        resource.assessment["compatibility"] = result
        return result

    def verify_source(self, resource: Resource) -> dict[str, Any]:
        result = {"registry_verified": resource.registry_verified,
                  "official_project_status": resource.official_project_status,
                  "canonical_url": resource.registry_url,
                  "note": "Registry/API origin is identified; publisher or project ownership is not independently established"}
        resource.assessment["source"] = result
        return result

    def verify_maintenance(self, resource: Resource) -> dict[str, Any]:
        if resource.archived is True:
            status = "archived"
        elif resource.last_activity:
            status = "activity_date_reported"
        else:
            status = "unknown"
        result = {"status": status, "last_activity": resource.last_activity,
                  "archived": resource.archived,
                  "note": "A reported date is not, by itself, a maintenance-quality assessment"}
        resource.maintenance_status = status
        resource.assessment["maintenance"] = result
        return result


class OSVSecurityVerifier:
    ECOSYSTEMS = {"crates.io": "crates.io", "npm": "npm", "pypi": "PyPI"}

    def __init__(self, http: JsonHttpClient | None = None, cache: BoundedTTLCache | None = None,
                 max_batch_items: int = 100):
        self.http = http or JsonHttpClient()
        self.cache = cache or BoundedTTLCache()
        self.max_batch_items = max(1, min(max_batch_items, 100))

    def assess_many(self, resources: list[Resource]) -> None:
        pending: list[tuple[Resource, str, dict[str, Any]]] = []
        for resource in resources:
            ecosystem = self.ECOSYSTEMS.get(resource.provider)
            if not ecosystem or not resource.version:
                resource.security_status = "not_assessed"
                resource.assessment["security"] = {
                    "status": "not_assessed", "reason": "Provider ecosystem or exact version unavailable",
                    "sources_checked": ["OSV"], "verified_at": _utc_now(),
                }
                continue
            package_name = resource.name
            cache_key = f"{ecosystem}:{package_name}@{resource.version}"
            cached = self.cache.get("security", cache_key)
            if cached is not None:
                self._apply_result(resource, cached["status"], cached.get("vulnerabilities", []),
                                   cached=True, verified_at=cached.get("verified_at"))
            else:
                query = {"package": {"name": package_name, "ecosystem": ecosystem}, "version": resource.version}
                pending.append((resource, cache_key, query))
        for offset in range(0, len(pending), self.max_batch_items):
            batch = pending[offset:offset + self.max_batch_items]
            queries = [item[2] for item in batch]
            try:
                payload = self.http.request_json("osv", "https://api.osv.dev/v1/querybatch", method="POST",
                                                 body={"queries": queries})
                results = payload.get("results") if isinstance(payload, dict) else None
                if not isinstance(results, list) or len(results) != len(batch):
                    raise ProviderError("osv", "invalid_response", "OSV batch result did not match query count")
                for (resource, cache_key, _), item in zip(batch, results):
                    raw_vulns = item.get("vulns", []) if isinstance(item, dict) else []
                    raw_vulns = raw_vulns if isinstance(raw_vulns, list) else []
                    vulns = [{"id": vuln.get("id"), "summary": vuln.get("summary"),
                              "modified": vuln.get("modified"), "references": vuln.get("references", [])}
                             for vuln in raw_vulns if isinstance(vuln, dict)]
                    status = "known_vulnerability_found" if vulns else "no_known_vulnerability_found_in_osv"
                    verified_at = _utc_now()
                    self._apply_result(resource, status, vulns, verified_at=verified_at)
                    self.cache.set("security", cache_key, {"status": status, "vulnerabilities": vulns,
                                                            "verified_at": verified_at})
            except ProviderError as exc:
                for resource, _, _ in batch:
                    resource.security_status = "not_assessed"
                    resource.assessment["security"] = {
                        "status": "not_assessed", "reason": f"OSV check failed: {exc.status}",
                        "sources_checked": ["OSV"], "verified_at": _utc_now(),
                    }

    @staticmethod
    def _apply_result(resource: Resource, status: str, vulnerabilities: list[dict[str, Any]],
                      cached: bool = False, verified_at: str | None = None) -> None:
        stamp = verified_at or _utc_now()
        resource.vulnerabilities = vulnerabilities
        resource.security_status = status
        resource.evidence.append(Evidence(
            claim=f"OSV exact-version advisory query: {status}",
            source_url="https://api.osv.dev/v1/querybatch", source_type="independent", retrieved_at=stamp,
        ))
        resource.assessment["security"] = {
            "status": status, "vulnerabilities": vulnerabilities,
            "sources_checked": ["OSV"], "verified_at": stamp, "cached": cached,
            "limitation": "No match in OSV is not proof that a package is secure",
        }
