from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from .query import keywords, provider_query
from .adapters.base import SearchAdapter
from .context import TaskContext
from .http import ProviderError
from .models import DiscoveryReport, ProviderResult, Resource, Requirement
from .ranking import RankingEngine
from .verification import OSVSecurityVerifier, VerificationEngine


class DiscoveryOrchestrator:
    def __init__(self, adapters: dict[str, SearchAdapter], *, max_parallel: int = 3,
                 verifier: VerificationEngine | None = None,
                 security_verifier: OSVSecurityVerifier | None = None,
                 ranking: RankingEngine | None = None):
        self.adapters = adapters
        self.max_parallel = max(1, min(max_parallel, 5))
        self.verifier = verifier or VerificationEngine()
        self.security_verifier = security_verifier or OSVSecurityVerifier()
        self.ranking = ranking or RankingEngine()

    def discover(self, query: str, context: TaskContext, requirement: Requirement,
                 limit: int = 5, check_security: bool = True) -> DiscoveryReport:
        providers = [name for name in requirement.providers if name in self.adapters]
        results: list[ProviderResult] = []
        found: list[Resource] = []
        with ThreadPoolExecutor(max_workers=min(self.max_parallel, max(1, len(providers)))) as pool:
            futures = {pool.submit(self.adapters[name].search, provider_query(query, context.languages, name), limit): name for name in providers}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    resources = future.result()
                    unique = {resource.id: resource for resource in resources}
                    batch = list(unique.values())
                    found.extend(batch)
                    results.append(ProviderResult(provider=name, status="completed", resources=batch))
                except ProviderError as exc:
                    results.append(ProviderResult(provider=name, status=exc.status, error=str(exc)))
                except Exception as exc:  # provider isolation: one adapter cannot cancel other results
                    results.append(ProviderResult(provider=name, status="provider_error",
                                                  error=f"Unexpected adapter failure: {type(exc).__name__}"))
        # De-duplicate repeated IDs while preserving the first provider response.
        unique_resources: dict[str, Resource] = {}
        for resource in found:
            unique_resources.setdefault(resource.id, resource)
        found = list(unique_resources.values())
        context_dict = context.to_dict()
        for resource in found:
            self.verifier.verify_source(resource)
            self.verifier.verify_license(resource, context.commercial_usage)
            self.verifier.verify_compatibility(resource, context_dict)
            self.verifier.verify_maintenance(resource)
        if check_security:
            self.security_verifier.assess_many(found)
        else:
            for resource in found:
                resource.security_status = "not_assessed"
                resource.assessment["security"] = {
                    "status": "not_assessed", "reason": "Security check skipped by request",
                    "sources_checked": [],
                }
        recommendations = self.ranking.rank(found, keywords(query), context_dict)
        if not providers:
            status = "failed"
        elif any(item.status != "completed" for item in results):
            status = "partial" if found else "failed"
        else:
            status = "completed"
        risks = []
        if any(resource.license_id is None for resource in found):
            risks.append("At least one candidate has unknown license information")
        if any(resource.security_status == "not_assessed" for resource in found):
            risks.append("At least one candidate has no completed security-advisory assessment")
        if any(resource.assessment.get("compatibility", {}).get("status") == "unknown" for resource in found):
            risks.append("At least one candidate has unverified platform or runtime compatibility")
        return DiscoveryReport(
            context=context_dict, requirements=[requirement], resources=found,
            recommendations=recommendations, provider_results=results, risks=risks,
            status=status, generated_at=datetime.now(timezone.utc).isoformat(),
        )
