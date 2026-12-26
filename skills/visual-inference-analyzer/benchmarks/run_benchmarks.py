#!/usr/bin/env python3
"""Reproducible time, CPU and peak RSS per analyzer on seeded synthetic inputs (Linux/macOS).

Usage: python benchmarks/run_benchmarks.py [--skill-root PATH] [--repeats 3] [--groups images,media] [--sizes 720p,4k] [--json]
Pass --skill-root pointing at an older version to compare on the same input; cases it lacks are skipped.

Peak RSS is that of the Python process only: ffmpeg and ffprobe run as child processes and are not counted.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import wave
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
SIZES = {"720p": (1280, 720), "1080p": (1920, 1080), "1440p": (2560, 1440), "4k": (3840, 2160)}
CASES = ("all", "sharpness", "photometric", "spatial", "color", "roi", "compare", "edge", "frequency", "ab_full", "verify")


def _frame(path: Path, size: tuple[int, int]) -> None:
    rng = np.random.default_rng(20261224)
    small = Image.fromarray(rng.integers(0, 255, (size[1] // 4, size[0] // 4, 3), dtype=np.uint8))
    small.resize(size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.6)).save(path)


def _image_args(case: str, frame: Path, other: Path) -> list[str]:
    if case == "all":
        return [str(frame), "--json"]
    if case == "compare":
        return [str(frame), str(frame), "--json"]
    if case == "ab_full":  # slightly rotated copy, registered and compared by every optional analyzer
        return [str(frame), str(other), "--analyzers", "all,edge,frequency", "--register", "similarity", "--json"]
    if case == "verify":
        return [str(frame), str(other), "--analyzers", "all,edge,frequency", "--verify", "detail_loss,blur"]
    return [str(frame), "--analyzers", case, "--json"]


def _wav(path: Path, seconds: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(2)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        for _ in range(seconds):
            handle.writeframes((rng.standard_normal((48000, 2)) * 3000).astype("<i2").tobytes())


def _sequence(folder: Path, size: tuple[int, int], count: int) -> None:
    folder.mkdir()
    rng = np.random.default_rng(20261224)
    wide = (size[0] + count * 4, size[1])
    small = Image.fromarray(rng.integers(0, 255, (wide[1] // 8, wide[0] // 8, 3), dtype=np.uint8))
    scene = small.resize(wide, Image.BICUBIC)
    for index in range(count):  # horizontal pan, 4 px per frame
        scene.crop((index * 4, 0, index * 4 + size[0], size[1])).save(folder / f"f{index:04d}.png", compress_level=1)


def _media_cases(tmp: Path) -> list[tuple[str, str, list[str]]]:
    """(input label, case, CLI arguments)."""
    cases = []
    for label in ("720p", "1080p"):
        _sequence(tmp / f"seq_{label}", SIZES[label], 60)
        cases.append((f"{label}x60", "frames_motion", ["--frames", str(tmp / f"seq_{label}"), "--motion"]))
    for seconds in (60, 600):
        _wav(tmp / f"a{seconds}.wav", seconds, 1)
        cases.append((f"{seconds}s", "audio", ["--audio", str(tmp / f"a{seconds}.wav")]))
    _wav(tmp / "b60.wav", 60, 2)
    cases.append(("60s", "audio_ab", ["--audio", str(tmp / "a60.wav"), "--audio", str(tmp / "b60.wav")]))
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        print("ffmpeg/ffprobe not found: video cases are not measured.", file=sys.stderr)
    else:
        for label in ("720p", "1080p", "4k"):
            clip = tmp / f"{label}.mp4"
            made = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=%dx%d:rate=30:duration=4" % SIZES[label],
                 "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=4",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(clip)],
                capture_output=True,
            )
            if made.returncode != 0:
                print(f"ffmpeg could not make the {label} clip (no libx264?): its video cases are not measured.", file=sys.stderr)
                continue
            cases.append((f"{label}x120", "video", ["--video", str(clip), "--video-max-frames", "120"]))
            cases.append((f"{label}x120", "video_av_sync", ["--video", str(clip), "--video-max-frames", "120", "--av-sync"]))
    return cases


def _median(cli: Path, cmd: list[str], repeats: int) -> dict:
    try:
        runs = [_measure(cli, cmd) for _ in range(repeats)]
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        # Expected when an older version lacks an option; anything else needs a look, so keep the reason.
        return {"wall_s": None, "cpu_s": None, "peak_rss_mb": None, "error": str(exc)[:200]}
    wall, cpu, rss = (statistics.median(r[i] for r in runs) for i in range(3))
    return {"wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "peak_rss_mb": round(rss)}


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
    parser.add_argument("--groups", default="images,media")
    parser.add_argument("--sizes", default=",".join(SIZES), help="Image sizes of the images group.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    cli = args.skill_root.resolve() / "scripts" / "analyze_visual_inference.py"
    groups = set(args.groups.split(","))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        if "images" in groups:
            for label in args.sizes.split(","):
                size = SIZES[label]
                frame, other = Path(tmp) / f"{label}.png", Path(tmp) / f"{label}_b.png"
                _frame(frame, size)
                Image.open(frame).rotate(0.5, resample=Image.BICUBIC).save(other)
                for case in CASES:
                    for width in ("1280", "0"):
                        cmd = _image_args(case, frame, other) + ["--analysis-width", width]
                        rows.append({"size": label, "case": case, "analysis_width": width, **_median(cli, cmd, args.repeats)})
        if "media" in groups:
            for label, case, cmd in _media_cases(Path(tmp)):
                rows.append({"size": label, "case": case, "analysis_width": "-", **_median(cli, cmd, args.repeats)})
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'size':9s} {'case':14s} {'width':5s} {'wall_s':>7s} {'cpu_s':>6s} {'rss_mb':>6s}")
        for r in rows:
            if r["wall_s"] is None:
                print(f"{r['size']:9s} {r['case']:14s} {r['analysis_width']:5s}  FAILED: {r.get('error')}")
                continue
            print(f"{r['size']:9s} {r['case']:14s} {r['analysis_width']:5s} {r['wall_s']:7.2f} {r['cpu_s']:6.2f} {r['peak_rss_mb']:6d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
