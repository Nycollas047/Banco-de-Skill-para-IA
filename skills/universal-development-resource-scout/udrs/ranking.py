from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from .query import plain
from .models import Recommendation, Resource


DEFAULT_WEIGHTS = {
    "functional_suitability": 0.25,
    "compatibility": 0.20,
    "source_reliability": 0.15,
    "maintenance": 0.10,
    "security_evidence": 0.10,
    "license_suitability": 0.10,
    "resource_efficiency": 0.10,
    "popularity": 0.15,
}

STOP_WORDS = {"a", "an", "and", "for", "of", "the", "to", "with", "find", "use", "library", "resource", "package"}


def _tokens(value: str) -> set[str]:
    return {word.lower() for word in re.findall(r"[a-zA-Z0-9+#.-]+", plain(value))
            if len(word) > 1 and word.lower() not in STOP_WORDS}


# Field, unit shown to the user, and the order of magnitude that counts as "as popular as it gets".
POPULARITY_FIELDS = (("downloads", "downloads", 8.0), ("monthly_downloads", "monthly downloads", 7.5),
                     ("stars", "stars", 4.7))


def popularity_of(resource: Resource) -> tuple[float, str | None]:
    """Log scale from 0 to 1; a neutral 0.5 when the provider reports no usage figure."""
    for field, unit, scale in POPULARITY_FIELDS:
        count = resource.provider_reported.get(field)
        if isinstance(count, (int, float)) and count >= 0:
            return min(1.0, math.log10(count + 1) / scale), f"{int(count):,} {unit}"
    return 0.5, None


class RankingEngine:
    def __init__(self, weights: dict[str, float] | None = None):
        configured = {**DEFAULT_WEIGHTS, **(weights or {})}
        if any(value < 0 for value in configured.values()) or sum(configured.values()) <= 0:
            raise ValueError("Ranking weights must be non-negative and have a positive sum")
        total = sum(configured.values())
        self.weights = {key: value / total for key, value in configured.items()}

    def rank(self, resources: list[Resource], query: str, context: dict) -> list[Recommendation]:
        recommendations = [self._score(resource, query, context) for resource in resources]
        recommendations.sort(key=lambda item: (item.score, item.status == "recommended"), reverse=True)
        by_id = {item.resource_id: item for item in recommendations}
        for resource in resources:
            recommendation = by_id[resource.id]
            resource.assessment["ranking"] = recommendation.to_dict()
        return recommendations

    def _score(self, resource: Resource, query: str, context: dict) -> Recommendation:
        query_terms = _tokens(query)
        text_terms = _tokens(" ".join(filter(None, (resource.name, resource.description or ""))))
        suitability = (len(query_terms & text_terms) / len(query_terms)) if query_terms else 0.35
        suitability = min(1.0, 0.15 + 0.85 * suitability)

        compatibility_status = resource.assessment.get("compatibility", {}).get("status", "unknown")
        compatibility = {"verified_compatible": 1.0, "likely_compatible": 0.7,
                         "unknown": 0.35, "incompatible": 0.0}.get(compatibility_status, 0.35)
        source = 0.9 if resource.assessment.get("source", {}).get("official_project_status") == "verified" else (
            0.7 if resource.registry_verified else 0.25)
        if resource.archived is True:
            maintenance = 0.0
        elif resource.last_activity:
            try:
                stamp = datetime.fromisoformat(resource.last_activity.replace("Z", "+00:00"))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                age_days = (datetime.now(timezone.utc) - stamp).days
                maintenance = 0.7 if age_days <= 730 else 0.4
            except ValueError:
                maintenance = 0.4
        else:
            maintenance = 0.3
        security = {"known_vulnerability_found": 0.0,
                    "no_known_vulnerability_found_in_osv": 0.8,
                    "not_assessed": 0.35,
                    "inconclusive": 0.25}.get(resource.security_status, 0.35)
        if resource.license_id is None or resource.commercial_use == "unknown":
            license_score = 0.1 if context.get("commercial_usage") is True else 0.3
        elif resource.commercial_use == "restricted" and context.get("commercial_usage") is True:
            license_score = 0.0
        elif resource.commercial_use == "restricted":
            license_score = 0.55
        elif resource.license_status == "verified_in_source":
            license_score = 0.9
        elif resource.license_status == "provider_reported":
            license_score = 0.65
        else:
            license_score = 0.35
        if resource.category == "image_asset":
            efficiency = 1.0
        elif resource.dependency_count is None:
            efficiency = 0.35
        elif resource.dependency_count <= 4:
            efficiency = 0.9
        elif resource.dependency_count <= 15:
            efficiency = 0.65
        else:
            efficiency = 0.3
        dimensions = {
            "functional_suitability": suitability, "compatibility": compatibility,
            "source_reliability": source, "maintenance": maintenance,
            "security_evidence": security, "license_suitability": license_score,
            "resource_efficiency": efficiency,
        }
        dimensions["popularity"], usage = popularity_of(resource)
        score = sum(self.weights[key] * dimensions[key] for key in self.weights)
        reasons = []
        if suitability >= 0.5:
            reasons.append("Name or description overlaps the requested capability")
        if compatibility_status in {"verified_compatible", "likely_compatible"}:
            reasons.append(f"Language compatibility is {compatibility_status.replace('_', ' ')}")
        if resource.registry_verified:
            reasons.append(f"Metadata came from the {resource.provider} registry/API")
        if resource.security_status == "no_known_vulnerability_found_in_osv":
            reasons.append("OSV returned no known vulnerability for this exact package version")
        if usage:
            reasons.append(f"Reported usage: {usage} (popularity is not proof of quality)")
        limitations = []
        if compatibility_status in {"unknown", "incompatible"}:
            limitations.append(f"Compatibility status: {compatibility_status}")
        if resource.license_id is None:
            limitations.append("License is unknown")
        elif resource.license_status == "provider_reported":
            limitations.append("License was reported by the provider and has not been independently reviewed")
        if resource.security_status == "not_assessed":
            limitations.append("Security advisories were not assessed")
        elif resource.security_status == "no_known_vulnerability_found_in_osv":
            limitations.append("No OSV match is not proof of security")
        if resource.dependency_count is None and resource.category != "image_asset":
            limitations.append("Dependency overhead is unknown")
        if resource.official_project_status == "unknown":
            limitations.append("Project ownership or official status is not established")

        if compatibility_status == "incompatible" or (resource.commercial_use == "restricted" and
                                                        context.get("commercial_usage") is True):
            status = "incompatible"
        elif resource.security_status == "known_vulnerability_found":
            status = "not_recommended"
        elif context.get("commercial_usage") is True and resource.commercial_use == "unknown":
            status = "requires_further_verification"
        elif score >= 0.72 and not limitations:
            status = "recommended"
        elif score >= 0.55:
            status = "recommended_with_limitations"
        else:
            status = "requires_further_verification"
        return Recommendation(resource_id=resource.id, status=status, score=round(score, 3),
                              reasons=reasons, limitations=limitations,
                              dimensions={key: round(value, 3) for key, value in dimensions.items()})
