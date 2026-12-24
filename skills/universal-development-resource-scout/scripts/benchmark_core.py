from __future__ import annotations

import argparse
import json
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from udrs.models import Resource
from udrs.ranking import RankingEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure CPU and peak memory for local ranking only")
    parser.add_argument("--resources", type=int, default=1000)
    args = parser.parse_args()
    if not 1 <= args.resources <= 10000:
        print("--resources must be between 1 and 10000", file=sys.stderr)
        return 2
    candidates = [Resource(
        id=f"npm:sample-{index}", name=f"sample image tool {index}", category="library",
        description="image processing utility", provider="npm", url=f"https://npmjs.com/package/sample-{index}",
        registry_url=f"https://npmjs.com/package/sample-{index}", registry_verified=True, version="1.0.0",
        license_id="MIT", license_status="provider_reported", commercial_use="allowed_with_obligations",
        dependency_count=index % 12,
        assessment={"source": {"official_project_status": "unknown"},
                    "compatibility": {"status": "likely_compatible"}},
    ) for index in range(args.resources)]
    tracemalloc.start()
    started = time.perf_counter()
    ranked = RankingEngine().rank(candidates, "image processing tool", {"commercial_usage": True})
    elapsed = time.perf_counter() - started
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    print(json.dumps({"operation": "local ranking only", "resources": args.resources,
                      "elapsed_seconds": round(elapsed, 6), "resources_per_second": round(args.resources / elapsed, 2),
                      "tracemalloc_peak_mib": round(peak / (1024 * 1024), 3),
                      "network_requests": 0, "result_count": len(ranked)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
