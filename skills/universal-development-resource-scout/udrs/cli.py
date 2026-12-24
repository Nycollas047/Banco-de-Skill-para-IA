from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .adapters import CratesAdapter, GitHubAdapter, NpmAdapter, OpenverseAdapter, PyPIAdapter
from .cache import BoundedTTLCache
from .context import TaskContextAnalyzer
from .http import JsonHttpClient
from .orchestrator import DiscoveryOrchestrator
from .planner import ResourceRequirementPlanner
from .reporting import to_json, to_text
from .ranking import RankingEngine
from .verification import OSVSecurityVerifier


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Discover and evaluate development resources")
    parser.add_argument("query", help="Focused natural-language resource request")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--limit", type=int, help="Maximum results per provider (1-30)")
    parser.add_argument("--providers", help="Comma-separated override: github,crates,npm,pypi,openverse")
    parser.add_argument("--context-json", help="Explicit context JSON object; values override extracted context")
    parser.add_argument("--skip-security", action="store_true", help="Skip the bounded OSV batch lookup")
    parser.add_argument("--timeout", type=float, help="Provider request timeout in seconds")
    parser.add_argument("--config", help="Path to a JSON configuration file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    default_config_path = Path(__file__).resolve().parents[1] / "config" / "default.json"
    config_path = Path(args.config).expanduser() if args.config else default_config_path
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError("configuration must be a JSON object")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Cannot read configuration: {exc}", file=sys.stderr)
        return 2
    limit = args.limit if args.limit is not None else int(config.get("default_result_limit", 5))
    timeout = args.timeout if args.timeout is not None else float(config.get("request_timeout_seconds", 8))
    if limit < 1 or limit > int(config.get("maximum_result_limit", 30)):
        print(f"--limit must be between 1 and {config.get('maximum_result_limit', 30)}", file=sys.stderr)
        return 2
    context = TaskContextAnalyzer().analyze(args.query)
    if args.context_json:
        try:
            supplied = json.loads(args.context_json)
            if not isinstance(supplied, dict):
                raise ValueError("context JSON must be an object")
            for key, value in supplied.items():
                if hasattr(context, key):
                    setattr(context, key, value)
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"Invalid --context-json: {exc}", file=sys.stderr)
            return 2
    requirement = ResourceRequirementPlanner().plan(args.query, context)[0]
    if args.providers:
        requirement.providers = [name.strip().lower() for name in args.providers.split(",") if name.strip()]
    if len(args.query) > 2000:
        print("Query must be 2000 characters or fewer", file=sys.stderr)
        return 2
    http = JsonHttpClient(timeout=max(0.2, min(timeout, 30.0)),
                          max_response_bytes=max(1024, min(int(config.get("maximum_response_bytes", 1_500_000)), 5_000_000)))
    cache = BoundedTTLCache(max_entries=int(config.get("cache_entries", 256)),
                            ttls=config.get("cache_ttl_seconds", {}),
                            max_total_bytes=int(config.get("maximum_cache_bytes", 16 * 1024 * 1024)),
                            max_entry_bytes=int(config.get("maximum_cache_entry_bytes", 2 * 1024 * 1024)))
    adapters = {
        "github": GitHubAdapter(http, cache), "crates": CratesAdapter(http, cache),
        "npm": NpmAdapter(http, cache), "pypi": PyPIAdapter(http, cache),
        "openverse": OpenverseAdapter(http, cache),
    }
    ranking_path = config_path.parent / "ranking.json"
    try:
        ranking_weights = json.loads(ranking_path.read_text(encoding="utf-8"))
        if not isinstance(ranking_weights, dict):
            ranking_weights = None
    except (OSError, json.JSONDecodeError):
        ranking_weights = None
    security_path = config_path.parent / "security.json"
    try:
        security_config = json.loads(security_path.read_text(encoding="utf-8"))
        max_batch_items = int(security_config.get("maximum_batch_items", 100))
    except (OSError, json.JSONDecodeError, AttributeError, TypeError, ValueError):
        max_batch_items = 100
    report = DiscoveryOrchestrator(adapters,
                                   max_parallel=int(config.get("max_parallel", 3)),
                                   security_verifier=OSVSecurityVerifier(http, cache, max_batch_items),
                                   ranking=RankingEngine(ranking_weights)).discover(
        args.query, context, requirement, limit=limit, check_security=not args.skip_security)
    print(to_json(report) if args.format == "json" else to_text(report))
    return 0 if report.status in {"completed", "partial"} else 1
