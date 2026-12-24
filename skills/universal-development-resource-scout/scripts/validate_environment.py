from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    if sys.version_info < (3, 10):
        print("UDRS requires Python 3.10 or newer")
        return 1
    for name in ("default.json", "ranking.json", "security.json"):
        path = ROOT / "config" / name
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"Invalid configuration {path}: {exc}")
            return 1
        if not isinstance(value, dict):
            print(f"Configuration must be a JSON object: {path}")
            return 1
    from udrs.adapters import CratesAdapter, GitHubAdapter, NpmAdapter, OpenverseAdapter, PyPIAdapter
    from udrs.orchestrator import DiscoveryOrchestrator

    adapters = {adapter.provider for adapter in (GitHubAdapter(), CratesAdapter(), NpmAdapter(),
                                                  PyPIAdapter(), OpenverseAdapter())}
    if len(adapters) != 5:
        print("Provider adapter registration is incomplete")
        return 1
    print(f"Environment OK: Python {sys.version.split()[0]}, {len(adapters)} adapters, standard library only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
