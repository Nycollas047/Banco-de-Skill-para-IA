from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4


@dataclass
class Evidence:
    claim: str
    source_url: str
    source_type: str
    retrieved_at: str


@dataclass
class Resource:
    id: str
    name: str
    category: str
    description: str | None
    provider: str
    url: str
    registry_url: str
    registry_verified: bool
    official_project_status: str = "unknown"
    version: str | None = None
    release_date: str | None = None
    language: str | None = None
    platforms: list[str] | None = None
    architecture: list[str] | None = None
    runtime_requirement: str | None = None
    license_id: str | None = None
    license_status: str = "unknown"
    license_url: str | None = None
    commercial_use: str = "unknown"
    license_obligations: list[str] = field(default_factory=list)
    archived: bool | None = None
    last_activity: str | None = None
    maintenance_status: str = "unknown"
    security_status: str = "not_assessed"
    vulnerabilities: list[dict[str, Any]] = field(default_factory=list)
    dependencies: list[str] | None = None
    dependency_count: int | None = None
    file_format: str | None = None
    file_size: int | None = None
    evidence: list[Evidence] = field(default_factory=list)
    provider_reported: dict[str, Any] = field(default_factory=dict)
    assessment: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Requirement:
    id: str
    category: str
    purpose: str
    mandatory: dict[str, Any]
    preferred: list[str]
    compatibility: dict[str, Any]
    search_terms: list[str]
    exclusions: list[str]
    verification: list[str]
    providers: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProviderResult:
    provider: str
    status: str
    resources: list[Resource] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "status": self.status, "error": self.error,
                "resource_count": len(self.resources)}


@dataclass
class Recommendation:
    resource_id: str
    status: str
    score: float
    reasons: list[str]
    limitations: list[str]
    dimensions: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiscoveryReport:
    context: dict[str, Any]
    requirements: list[Requirement]
    resources: list[Resource]
    recommendations: list[Recommendation]
    provider_results: list[ProviderResult]
    risks: list[str]
    status: str
    generated_at: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    acquisition: dict[str, Any] = field(default_factory=lambda: {
        "requested": False, "authorized": False, "completed": False,
        "status": "not_downloaded",
    })

    def to_dict(self) -> dict[str, Any]:
        sources: dict[tuple[str, str], dict[str, str]] = {}
        for resource in self.resources:
            for item in resource.evidence:
                sources[(item.source_type, item.source_url)] = asdict(item)
        return {
            "schema_version": "1.0",
            "task_id": self.task_id,
            "status": self.status,
            "context": self.context,
            "requirements": [item.to_dict() for item in self.requirements],
            "resources": [item.to_dict() for item in self.resources],
            "recommendations": [item.to_dict() for item in self.recommendations],
            "provider_results": [item.to_dict() for item in self.provider_results],
            "sources": list(sources.values()),
            "risks": self.risks,
            "acquisition": self.acquisition,
            "generated_at": self.generated_at,
        }
