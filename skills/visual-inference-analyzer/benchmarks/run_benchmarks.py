#!/usr/bin/env python3
"""Reproducible time, CPU and peak RSS per analyzer on a seeded synthetic frame (Linux/macOS).

Usage: python benchmarks/run_benchmarks.py [--skill-root PATH] [--repeats 3] [--json]
Pass --skill-root pointing at an older version to compare on the same input.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_CHILD = (
    "import resource,runpy,sys,io,contextlib\n"
    "cli=sys.argv[1]; sys.path.insert(0, cli.rsplit('/',1)[0]); sys.argv=sys.argv[1:]\n"
    "rc=0\n"
    "with contextlib.redirect_stdout(io.StringIO()):\n"
    "    try: runpy.run_path(cli, run_name='__main__')\n"
    "    except SystemExit as e: rc=e.code\n"
    "u=resource.getrusage(resource.RUSAGE_SELF)\n"
    "print(rc, u.ru_utime+u.ru_stime, u.ru_maxrss)\n"
)
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}
CASES = ("all", "sharpness", "photometric", "spatial", "color", "roi", "compare")


def _frame(path: Path, size: tuple[int, int]) -> None:
    rng = np.random.default_rng(20261224)
    small = Image.fromarray(rng.integers(0, 255, (size[1] // 4, size[0] // 4, 3), dtype=np.uint8))
    small.resize(size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.6)).save(path)


def _measure(cli: Path, args: list[str]) -> tuple[float, float, float]:
    import time

    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    start = time.perf_counter()
    out = subprocess.run([sys.executable, "-c", _CHILD, str(cli), *args], capture_output=True, text=True, env=env, check=True, cwd=cli.parent)
    wall = time.perf_counter() - start
    rc, cpu, rss = out.stdout.split()
    if rc not in ("0", "None"):
        raise RuntimeError(f"analyzer failed: {args}")
    scale = 1024 * 1024 if sys.platform == "darwin" else 1024
    return wall, float(cpu), float(rss) / scale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    cli = args.skill_root.resolve() / "scripts" / "analyze_visual_inference.py"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for label, size in SIZES.items():
            frame = Path(tmp) / f"{label}.png"
            _frame(frame, size)
            for case in CASES:
                cmd = [str(frame), "--json"]
                if case == "compare":
                    cmd = [str(frame), str(frame), "--json"]
                elif case != "all":
                    cmd += ["--analyzers", case]
                for width in ("1280", "0"):
                    runs = [_measure(cli, cmd + ["--analysis-width", width]) for _ in range(args.repeats)]
                    wall, cpu, rss = (statistics.median(r[i] for r in runs) for i in range(3))
                    rows.append({"size": label, "case": case, "analysis_width": width, "wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "peak_rss_mb": round(rss)})
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'size':6s} {'case':12s} {'width':5s} {'wall_s':>7s} {'cpu_s':>6s} {'rss_mb':>6s}")
        for r in rows:
            print(f"{r['size']:6s} {r['case']:12s} {r['analysis_width']:5s} {r['wall_s']:7.2f} {r['cpu_s']:6.2f} {r['peak_rss_mb']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
