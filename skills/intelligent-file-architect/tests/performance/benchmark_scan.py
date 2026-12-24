"""Local, non-gating scanner benchmark. Creates only temporary empty files."""

from __future__ import annotations

import json
import os
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path

from ifa.scanner import scan_files


def main(file_count: int = 100_000) -> None:
    with tempfile.TemporaryDirectory(prefix="ifa-benchmark-") as temporary:
        root = Path(temporary)
        for index in range(file_count):
            fd = os.open(root / f"document-{index:06}.txt", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)

        tracemalloc.start()
        started = time.perf_counter()
        count = sum(1 for _ in scan_files(root))
        elapsed = time.perf_counter() - started
        _, peak_python_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        result = {
            "system": platform.platform(),
            "python": platform.python_version(),
            "files": file_count,
            "records_scanned": count,
            "scan_seconds": round(elapsed, 3),
            "python_traced_peak_bytes": peak_python_bytes,
            "rss_peak_bytes": None,
        }
        try:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            result["rss_peak_bytes"] = int(rss * (1024 if platform.system() == "Linux" else 1))
        except (ImportError, OSError):
            pass
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
