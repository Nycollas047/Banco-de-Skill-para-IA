#!/usr/bin/env python3
"""Print a machine-readable report of host facts EcoCode AI can detect."""

from __future__ import annotations

import json

from host_probe import detect_host


def main() -> int:
    print(json.dumps(detect_host(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
