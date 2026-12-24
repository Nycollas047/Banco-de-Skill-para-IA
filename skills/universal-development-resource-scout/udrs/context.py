from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field


@dataclass
class TaskContext:
    project_type: str | None = None
    languages: list[str] = field(default_factory=list)
    frameworks: list[str] = field(default_factory=list)
    platforms: list[str] = field(default_factory=list)
    architecture: list[str] = field(default_factory=list)
    runtime: str | None = None
    graphics_api: str | None = None
    resource_type: str | None = None
    performance_constraints: list[str] = field(default_factory=list)
    memory_constraints: str | None = None
    commercial_usage: bool | None = None
    required_format: str | None = None
    stated_requirements: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class TaskContextAnalyzer:
    LANGUAGES = {
        "rust": "Rust", "python": "Python", "javascript": "JavaScript",
        "typescript": "TypeScript", "c++": "C++", "cpp": "C++", "c#": "C#",
        "java": "Java", "go": "Go", "golang": "Go", "swift": "Swift",
        "kotlin": "Kotlin", "ruby": "Ruby", "php": "PHP",
    }

    def analyze(self, request: str) -> TaskContext:
        text = request.lower()
        context = TaskContext()
        for term, language in self.LANGUAGES.items():
            if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text):
                if language not in context.languages:
                    context.languages.append(language)
        for system in ("Linux", "Windows", "macOS", "Android", "iOS"):
            if system.lower() in text:
                context.platforms.append(system)
        for arch in ("x86_64", "x64", "arm64", "aarch64", "x86"):
            if re.search(rf"(?<![a-z0-9_]){re.escape(arch)}(?![a-z0-9_])", text):
                context.architecture.append(arch)
        for api in ("Vulkan", "DirectX 12", "Direct3D 12", "OpenGL", "Metal", "WebGPU"):
            if api.lower() in text:
                context.graphics_api = api
                break
        for framework in ("React", "Django", "FastAPI", "Bevy", "Godot", "Unreal Engine", "Unity"):
            if framework.lower() in text:
                context.frameworks.append(framework)
        if any(term in text for term in ("commercial", "commercial use", "sell", "redistribute commercially")):
            context.commercial_usage = True
        elif any(term in text for term in ("non-commercial", "noncommercial", "personal project", "not commercial")):
            context.commercial_usage = False
        if any(term in text for term in ("image", "icon", "texture", "illustration", "photo", "asset")):
            context.resource_type = "visual_asset" if any(term in text for term in ("image", "icon", "texture", "illustration", "photo", "asset")) else None
        elif any(term in text for term in ("sdk", "library", "crate", "package", "dependency", "framework")):
            context.resource_type = "development_library"
        elif any(term in text for term in ("model", "pretrained", "dataset")):
            context.resource_type = "model_or_dataset"
        elif any(term in text for term in ("profiler", "debugger", "compiler", "build tool")):
            context.resource_type = "development_tool"
        if "game" in text:
            context.project_type = "game"
        elif any(term in text for term in ("web app", "website", "web application")):
            context.project_type = "web_application"
        elif "mobile app" in text or "android app" in text or "ios app" in text:
            context.project_type = "mobile_application"
        if any(term in text for term in ("lightweight", "low overhead", "low-overhead", "low memory")):
            context.performance_constraints.append("low_overhead")
        if "low memory" in text or "memory constrained" in text:
            context.memory_constraints = "low"
        context.stated_requirements = [request.strip()] if request.strip() else []
        return context
