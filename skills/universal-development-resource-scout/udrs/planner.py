from __future__ import annotations

from .context import TaskContext
from .models import Requirement
from .query import keywords


class ResourceRequirementPlanner:
    def plan(self, request: str, context: TaskContext) -> list[Requirement]:
        category = context.resource_type or "development_resource"
        providers: list[str]
        if category == "visual_asset":
            providers = ["openverse", "github"]
        elif "Rust" in context.languages:
            providers = ["crates", "github"]
        elif "Python" in context.languages:
            providers = ["pypi", "github"]
        elif any(lang in context.languages for lang in ("JavaScript", "TypeScript")):
            providers = ["npm", "github"]
        else:
            providers = ["github", "crates", "npm"]
        if category == "development_tool" and "github" not in providers:
            providers.append("github")
        mandatory = {
            "languages": context.languages or None,
            "platforms": context.platforms or None,
            "architecture": context.architecture or None,
            "commercial_usage": context.commercial_usage,
            "required_format": context.required_format,
        }
        mandatory = {key: value for key, value in mandatory.items() if value is not None}
        preferred = list(context.performance_constraints)
        if category == "visual_asset":
            preferred.append("asset-level license information")
        return [Requirement(
            id="req-1", category=category,
            purpose=request.strip() or "Discover an existing solution for the development task",
            mandatory=mandatory, preferred=preferred,
            compatibility={"languages": context.languages, "platforms": context.platforms,
                           "architecture": context.architecture, "runtime": context.runtime,
                           "graphics_api": context.graphics_api},
            search_terms=[keywords(request)] if request.strip() else [], exclusions=[],
            verification=["source provenance", "license", "compatibility", "maintenance",
                          "security advisories", "dependency overhead"],
            providers=providers,
        )]
