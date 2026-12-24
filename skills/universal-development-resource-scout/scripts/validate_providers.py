from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    from udrs.adapters import CratesAdapter, GitHubAdapter, NpmAdapter, OpenverseAdapter, PyPIAdapter

    adapters = (GitHubAdapter(), CratesAdapter(), NpmAdapter(), PyPIAdapter(), OpenverseAdapter())
    for adapter in adapters:
        required = ("search", "get_metadata", "get_versions", "get_license", "get_documentation", "check_availability")
        missing = [name for name in required if not callable(getattr(adapter, name, None))]
        if missing:
            print(f"{adapter.provider}: missing operations {', '.join(missing)}")
            return 1
        print(f"{adapter.provider}: adapter contract OK; live network check not run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
