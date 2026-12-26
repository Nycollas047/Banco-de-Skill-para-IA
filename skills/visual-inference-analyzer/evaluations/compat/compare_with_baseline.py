#!/usr/bin/env python3
"""Differential check: run two copies of the skill on the same synthetic inputs and compare everything.

Usage (from the skill folder)::

    git archive main skills/visual-inference-analyzer | tar -x -C /tmp/base
    python evaluations/compat/compare_with_baseline.py --baseline /tmp/base/skills/visual-inference-analyzer

Compared per case: exit code, stdout, stderr and the bytes of every file written. It needs no committed
golden files, so it does not depend on the NumPy or Pillow build. It proves "same as the baseline",
not "correct".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CANDIDATE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CANDIDATE / "evaluations"))

from PIL import Image  # noqa: E402

from fixtures import synthetic_generators as gen  # noqa: E402

CASES: dict[str, list[str]] = {
    "single_json": ["a.png", "--json"],
    "single_text": ["a.png"],
    "single_text_en": ["a.png", "--lang", "en"],
    "single_summary": ["a.png", "--summary"],
    "single_query": ["a.png", "--query", "sharpness.*,color.*"],
    "single_report_jsonout": ["a.png", "--report", "out/report.json", "--json-out", "out/payload.json"],
    "single_native": ["a.png", "--analysis-width", "0", "--json"],
    "single_all_maps": ["a.png", "--out-dir", "out", "--maps", "all", "--json"],
    "single_default_maps": ["a.png", "--out-dir", "out", "--json"],
    "single_extra_maps": ["a.png", "--out-dir", "out", "--extra-maps", "--json"],
    "single_no_overlay": ["a.png", "--out-dir", "out", "--no-overlay", "--json"],
    "maps_without_outdir": ["a.png", "--maps", "all", "--json"],
    "only_spatial": ["a.png", "--analyzers", "spatial", "--json"],
    "only_photometric": ["a.png", "--analyzers", "photometric", "--json"],
    "only_sharpness": ["a.png", "--analyzers", "sharpness", "--json"],
    "only_color": ["a.png", "--analyzers", "color", "--json"],
    "only_roi": ["a.png", "--analyzers", "roi", "--json"],
    "only_fidelity_single": ["a.png", "--analyzers", "fidelity", "--json"],
    "only_hdr": ["a.png", "--analyzers", "hdr", "--json"],
    "all_plus_hdr_token": ["a.png", "--analyzers", "all,hdr", "--json"],
    "check_hdr": ["a.png", "--check-hdr", "--json"],
    "auto_hdr_16bit": ["deep.png", "--json"],
    "rgba": ["alpha.png", "--alpha-bg", "white", "--json"],
    "style_pixel": ["pixel.png", "--style", "pixel_art", "--out-dir", "out", "--maps", "all", "--json"],
    "exclude_neutral": ["a.png", "--exclude-rect", "0,0,20,20", "--neutral-sample", "50,50,10,10",
                        "--out-dir", "out", "--maps", "all", "--json"],
    "crop_trim": ["bars.png", "--auto-trim-bars", "--crop", "2,2,2,2", "--json"],
    "roi_off": ["a.png", "--roi", "off", "--json"],
    "roi_off_no_analyzer": ["a.png", "--roi", "off", "--analyzers", "color", "--json"],
    "roi_thirds": ["a.png", "--roi", "thirds", "--json"],
    "roi_box": ["a.png", "--roi", "25,25,50,50", "--out-dir", "out", "--maps", "roi", "--json"],
    "ab_json": ["a.png", "b.png", "--json"],
    "ab_text": ["a.png", "b.png"],
    "ab_all_maps": ["a.png", "b.png", "--out-dir", "out", "--maps", "all", "--json"],
    "ab_three": ["a.png", "b.png", "shift.png", "--out-dir", "out", "--maps", "diff,before_after", "--json"],
    "ab_auto_align": ["a.png", "shift.png", "--auto-align", "--report", "out/report.json", "--json"],
    "ab_aspect_error": ["a.png", "tall.png", "--out-dir", "out", "--maps", "all", "--json"],
    "ab_aspect_letterbox": ["a.png", "tall.png", "--align-mode", "letterbox", "--json"],
    "ab_aspect_stretch": ["a.png", "tall.png", "--align-mode", "stretch", "--json"],
    "ab_exclude": ["a.png", "b.png", "--exclude-rect", "0,0,30,30", "--json"],
    "ab_no_fidelity_before_after": ["a.png", "b.png", "--analyzers", "spatial", "--out-dir", "out",
                                    "--maps", "before_after", "--json"],
    "ab_capture_meta": ["a.png", "b.png", "--capture-meta", "meta1.json", "--capture-meta", "meta2.json", "--json"],
    "multiscene": ["a.png", "b.png", "--multiscene-targets", "targets.json", "--json"],
    "fps_only_json": ["--fps-csv", "fps.csv", "--json"],
    "fps_only_text": ["--fps-csv", "fps.csv"],
    "fps_only_summary": ["--fps-csv", "fps.csv", "--summary"],
    "fps_only_query": ["--fps-csv", "fps.csv", "--query", "fps.*"],
    "fps_with_image": ["a.png", "--fps-csv", "fps.csv", "--json"],
    "radiograph": ["--radiograph", "deep.png", "--json"],
    "radiograph_text": ["--radiograph", "deep.png"],
    "radiograph_and_fps": ["--radiograph", "deep.png", "--fps-csv", "fps.csv", "--json"],
    "frames": ["--frames", "frames", "--json-out", "out/temporal.json"],
    "frames_exclusive": ["a.png", "--frames", "frames"],
    "jpeg_maps": ["photo.jpg", "--out-dir", "out", "--maps", "all", "--json"],
    "jpeg_ab": ["a.png", "photo.jpg", "--summary"],
    "exif_rotated": ["rotated.jpg", "--json"],
    "ab_multiscene_baseline": ["a.png", "b.png", "--multiscene-baseline", "baseline.json", "--report", "out/r.json", "--json"],
    "ab_style_en_text": ["a.png", "b.png", "--style", "painterly", "--lang", "en"],
    "fps_source": ["--fps-csv", "fps.csv", "--fps-source", "video", "--json"],
    "frames_timestamps": ["--frames", "frames", "--timestamps", "times.csv"],
    "err_frames_missing": ["--frames", "nofolder"],
    "err_too_large": ["a.png", "--max-megapixels", "0.1", "--json"],
    "err_capture_meta_count": ["a.png", "b.png", "--capture-meta", "meta1.json", "--json"],
    "err_bad_crop": ["a.png", "--crop", "90,90,90,90", "--json"],
    "err_bad_roi": ["a.png", "--roi", "nope", "--json"],
    "err_second_image": ["a.png", "corrupt.png", "--json"],
    "err_no_input": ["--json"],
    "err_missing_file": ["nope.png", "--json"],
    "err_missing_file_text": ["nope.png"],
    "err_corrupt": ["corrupt.png", "--json"],
    "err_bad_analyzer": ["a.png", "--analyzers", "nope", "--json"],
    "err_bad_map": ["a.png", "--out-dir", "out", "--maps", "nope", "--json"],
    "err_outdir_is_file": ["a.png", "--out-dir", "a.png", "--json"],
}


def make_inputs(folder: Path) -> None:
    scene = gen.make_rich_scene(640, 360, seed=42)
    scene.save(folder / "a.png")
    gen.apply_unsharp_halo(scene, percent=150).save(folder / "b.png")
    gen.apply_camera_shift(scene, dx=6, dy=3).save(folder / "shift.png")
    scene.resize((480, 480)).save(folder / "tall.png")
    gen.add_letterbox_bars(scene).save(folder / "bars.png")
    gen.make_style_pixel_art().save(folder / "pixel.png")
    gen.save_16bit_gradient_png(folder / "deep.png")
    gen.save_rgba_hidden_rgb_png(folder / "alpha.png")
    gen.save_corrupt_png(folder / "corrupt.png")
    scene.save(folder / "photo.jpg", quality=60)
    exif = Image.Exif()
    exif[0x0112] = 6
    scene.save(folder / "rotated.jpg", quality=90, exif=exif)
    (folder / "baseline.json").write_text(
        json.dumps([{"name": "a.png", "interest_points": 99999, "tonal_and_light": {"crushed_blacks_pct": 0.0}}]),
        encoding="utf-8",
    )
    (folder / "times.csv").write_text("frame,time_ms\n" + "\n".join(f"{i},{i * 16.7}" for i in range(4)), encoding="utf-8")
    (folder / "frames").mkdir()
    for i in range(4):
        gen.apply_lighting_change(scene, gain=1.0 + 0.1 * (i % 2), bias=0.0).save(folder / "frames" / f"f{i}.png")
    rows = ["frametime_ms"] + [str(16.6 + (i % 7) * 0.3 + (40 if i % 97 == 0 else 0)) for i in range(600)]
    (folder / "fps.csv").write_text("\n".join(rows), encoding="utf-8")
    (folder / "targets.json").write_text(json.dumps({"defaults": {"crushed_blacks_pct": [0, 20]}}), encoding="utf-8")
    (folder / "meta1.json").write_text(json.dumps({"gpu": "x", "driver": "1"}), encoding="utf-8")
    (folder / "meta2.json").write_text(json.dumps({"gpu": "x", "driver": "2"}), encoding="utf-8")


def _strip_added(data: bytes, suffixes: tuple[str, ...]) -> bytes:
    """Remove every reference to maps that only the new version writes, keeping the rest comparable."""
    if not suffixes:
        return data

    def added(value: object) -> bool:
        if isinstance(value, str):
            return value.endswith(suffixes)
        return isinstance(value, dict) and isinstance(value.get("path"), str) and value["path"].endswith(suffixes)

    def clean(value: object) -> object:
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if not added(v)}
        if isinstance(value, list):
            return [clean(v) for v in value if not added(v)]
        return value

    try:
        return json.dumps(clean(json.loads(data))).encode()
    except ValueError:
        marks = [s.encode() for s in suffixes]
        return b"\n".join(line for line in data.split(b"\n") if not any(line.rstrip().endswith(m) for m in marks))


def run_case(
    skill: Path, inputs: Path, work: Path, args: list[str], suffixes: tuple[str, ...] = ()
) -> dict[str, object]:
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(inputs, work)
    proc = subprocess.run(
        [sys.executable, "-B", str(skill / "scripts" / "analyze_visual_inference.py"), *args],
        cwd=work, capture_output=True, timeout=300,
    )
    out = work / "out"
    files = {}
    if out.is_dir():
        files = {
            p.name: hashlib.sha256(
                _strip_added(p.read_bytes(), suffixes) if p.suffix == ".json" else p.read_bytes()
            ).hexdigest()
            for p in sorted(out.iterdir())
            if not p.name.endswith(suffixes or ("\0",))
        }
    stdout = _strip_added(proc.stdout, suffixes)
    return {"exit": proc.returncode, "stdout": stdout, "stderr": proc.stderr, "files": files}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", type=Path, required=True, help="Skill folder of the reference version.")
    parser.add_argument(
        "--added-maps", default="", help="Comma-separated maps the candidate adds on purpose; ignored in the comparison."
    )
    parser.add_argument(
        "--pin-version", action="store_true",
        help="Compare a copy of the candidate that reports the baseline's version number.",
    )
    args = parser.parse_args()
    suffixes = tuple(f"_{name}.png" for name in args.added_maps.split(",") if name)
    baseline = args.baseline.resolve()

    different: list[str] = []
    png_count = 0
    with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as copy:
        candidate = CANDIDATE
        if args.pin_version:
            candidate = Path(copy) / "skill"
            shutil.copytree(CANDIDATE / "scripts", candidate / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
            version = (baseline / "scripts" / "via" / "__init__.py").read_text(encoding="utf-8")
            (candidate / "scripts" / "via" / "__init__.py").write_text(version, encoding="utf-8")
        root = Path(tmp)
        inputs = root / "inputs"
        inputs.mkdir()
        make_inputs(inputs)
        for name, argv in CASES.items():
            # Same working directory name for both runs, so paths printed in outputs match.
            old = run_case(baseline, inputs, root / "work", argv, suffixes)
            new = run_case(candidate, inputs, root / "work", argv, suffixes)
            png_count += sum(1 for f in new["files"] if f.endswith(".png"))
            diff = [key for key in old if old[key] != new[key]]
            print(f"{'DIFF' if diff else 'same'}  {name}  exit={new['exit']}" + (f"  -> {', '.join(diff)}" if diff else ""))
            if diff:
                different.append(name)
    print(f"\n{len(CASES)} cases, {len(different)} different, {png_count} PNG files compared.")
    return 1 if different else 0


if __name__ == "__main__":
    raise SystemExit(main())
