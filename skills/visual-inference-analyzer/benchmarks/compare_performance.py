#!/usr/bin/env python3
"""Fail when this version is clearly slower or heavier than a reference version on the same machine.

Usage: python benchmarks/compare_performance.py --baseline PATH_TO_OLD_SKILL [--limit 1.25] [--repeats 3]

Both versions analyze the same seeded synthetic inputs, run in turns. A case fails when the fastest run (or the
median peak memory) is more than ``--limit`` times the reference AND above a small absolute floor, so tiny
differences do not count. A case the reference cannot run is reported as new and not judged.
Peak memory is that of the Python process only (ffmpeg runs as a child process).
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmarks as bench  # noqa: E402

FLOORS = {"wall_s": 0.10, "peak_rss_mb": 10.0}
IMAGE_CASES = {"720p": ("all", "ab_full", "verify"), "1080p": ("all",)}


def judge(old: dict | None, new: dict | None, limit: float) -> str:
    """'ok', 'worse', 'failed' (only the candidate cannot run it) or 'new' (the reference cannot)."""
    if old is None:
        return "new"
    if new is None:
        return "failed"
    for metric, floor in FLOORS.items():
        if new[metric] > old[metric] * limit and new[metric] - old[metric] > floor:
            return "worse"
    return "ok"


def cases(tmp: Path) -> list[tuple[str, list[str]]]:
    found = []
    for label, names in IMAGE_CASES.items():
        frame, other = tmp / f"{label}.png", tmp / f"{label}_b.png"
        bench._frame(frame, bench.SIZES[label])
        Image.open(frame).rotate(0.5, resample=Image.BICUBIC).save(other)
        for case in names:
            found.append((f"{case}@{label}", bench._image_args(case, frame, other) + ["--analysis-width", "1280"]))
    bench._sequence(tmp / "seq", bench.SIZES["720p"], 12)
    found.append(("frames_motion@720p", ["--frames", str(tmp / "seq"), "--motion"]))
    bench._wav(tmp / "a.wav", 60, 1)
    found.append(("audio@60s", ["--audio", str(tmp / "a.wav")]))
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        clip = tmp / "clip.mp4"
        made = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=1280x720:rate=30:duration=4",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
            capture_output=True,
        )
        if made.returncode == 0:
            found.append(("video@720p", ["--video", str(clip), "--video-max-frames", "30"]))
            found.append(("video_av_sync@720p", ["--video", str(clip), "--video-max-frames", "30", "--av-sync"]))
    return found


def _clean_copy(skill: Path, target: Path) -> Path:
    """Both versions start without compiled files, so neither gets a head start."""
    shutil.copytree(skill / "scripts", target / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    return target / "scripts" / "analyze_visual_inference.py"


def measure_pair(old_cli: Path, new_cli: Path, args: list[str], repeats: int) -> tuple[dict | None, dict | None]:
    runs: dict[Path, list] = {old_cli: [], new_cli: []}
    broken: set[Path] = set()
    for turn in range(repeats):
        for cli in (old_cli, new_cli) if turn % 2 == 0 else (new_cli, old_cli):
            if cli in broken:
                continue
            try:
                runs[cli].append(bench._measure(cli, args))
            except (RuntimeError, subprocess.CalledProcessError):
                broken.add(cli)

    def best(cli: Path) -> dict | None:
        if cli in broken:
            return None
        return {"wall_s": min(r[0] for r in runs[cli]), "peak_rss_mb": statistics.median(r[2] for r in runs[cli])}

    return best(old_cli), best(new_cli)


def table(rows: list[tuple[str, dict | None, dict | None, str]], limit: float) -> str:
    words = {"ok": "ok", "worse": "**PIOROU**", "failed": "**FALHOU**", "new": "novo (sem base)"}

    def cell(value: dict | None, key: str, form: str) -> str:
        return "—" if value is None else format(value[key], form)

    lines = [f"## Desempenho contra a versão base (limite {limit:.2f}x)", "",
             "| caso | tempo base (s) | tempo novo (s) | memória base (MB) | memória nova (MB) | resultado |",
             "|---|---|---|---|---|---|"]
    for name, old, new, status in rows:
        lines.append(
            f"| {name} | {cell(old, 'wall_s', '.2f')} | {cell(new, 'wall_s', '.2f')} | "
            f"{cell(old, 'peak_rss_mb', '.0f')} | {cell(new, 'peak_rss_mb', '.0f')} | {words[status]} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="Skill folder of the reference version.")
    parser.add_argument("--candidate", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--limit", type=float, default=1.25)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--only", default="", help="Comma-separated case names, such as all@720p.")
    args = parser.parse_args(argv)
    wanted = {name for name in args.only.split(",") if name}
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old_cli = _clean_copy(args.baseline.resolve(), root / "base")
        new_cli = _clean_copy(args.candidate.resolve(), root / "new")
        (root / "inputs").mkdir()
        for name, case_args in cases(root / "inputs"):
            if wanted and name not in wanted:
                continue
            old, new = measure_pair(old_cli, new_cli, case_args, args.repeats)
            rows.append((name, old, new, judge(old, new, args.limit)))
            print(f"{name}: {rows[-1][3]}", file=sys.stderr, flush=True)

    report = table(rows, args.limit)
    print(report)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(report)
    if not any(status in ("ok", "worse") for *_, status in rows):
        print("No case could be compared: check the reference folder.")
        return 1
    return 1 if any(status in ("worse", "failed") for *_, status in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
