from __future__ import annotations

import json

from .models import DiscoveryReport


def to_json(report: DiscoveryReport) -> str:
    return json.dumps(report.to_dict(), ensure_ascii=False, indent=2)


def to_text(report: DiscoveryReport) -> str:
    lines = ["# Resource Discovery Report", "", f"Status: **{report.status}**", "",
             "## Development context", ""]
    known = {key: value for key, value in report.context.items() if value not in (None, [], "")}
    if known:
        lines.extend(f"- {key.replace('_', ' ').title()}: {value}" for key, value in known.items())
    else:
        lines.append("- No explicit technical constraints were identified.")
    unknown_labels = {
        "languages": "language", "frameworks": "framework", "platforms": "platform",
        "architecture": "architecture", "runtime": "runtime", "graphics_api": "graphics API",
        "commercial_usage": "commercial-use requirement", "required_format": "required format",
    }
    unknown = [label for key, label in unknown_labels.items() if report.context.get(key) in (None, [], "")]
    if unknown:
        lines.append(f"- Unknown or unspecified: {', '.join(unknown)}")
    lines.extend(["", "## Candidates", ""])
    if not report.resources:
        lines.append("No candidates were returned by the available providers.")
    recommendations = {item.resource_id: item for item in report.recommendations}
    order = [item.resource_id for item in report.recommendations]
    for resource in sorted(report.resources, key=lambda r: order.index(r.id) if r.id in order else len(order)):
        recommendation = recommendations.get(resource.id)
        lines.extend([
            f"### {resource.name}", "",
            f"- Recommendation: **{recommendation.status if recommendation else 'unranked'}**"
            + (f" ({recommendation.score:.3f})" if recommendation else ""),
            f"- Description: {resource.description or 'none'}",
            f"- Provider: {resource.provider}", f"- Project/source: {resource.url}",
            f"- Registry: {resource.registry_url}", f"- Version: {resource.version or 'unknown'}",
            f"- License: {resource.license_id or 'unknown'} ({resource.license_status})",
            f"- Compatibility: {resource.assessment.get('compatibility', {}).get('status', 'unknown')}",
            f"- Maintenance: {resource.maintenance_status}",
            f"- Security: {resource.security_status}",
            f"- Dependencies: {resource.dependency_count if resource.dependency_count is not None else 'unknown'}",
        ])
        if recommendation:
            lines.append(f"- Why: {'; '.join(recommendation.reasons) or 'Insufficient positive evidence'}")
            lines.append(f"- Limitations: {'; '.join(recommendation.limitations) or 'None reported'}")
        doc_url = resource.provider_reported.get("documentation_url")
        if doc_url:
            lines.append(f"- Documentation: {doc_url}")
        lines.append("")
    lines.extend(["## Provider coverage", ""])
    if report.provider_results:
        lines.extend(f"- {item.provider}: {item.status} ({len(item.resources)} results)"
                     + (f" — {item.error}" if item.error else "") for item in report.provider_results)
    else:
        lines.append("- No configured provider was available for this requirement.")
    lines.extend(["", "## Risks", ""])
    lines.extend(f"- {risk}" for risk in report.risks) if report.risks else lines.append("- No additional report-level risks.")
    lines.extend(["", f"Acquisition: **{report.acquisition['status']}**", ""])
    return "\n".join(lines)
