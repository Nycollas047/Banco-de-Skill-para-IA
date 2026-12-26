"""Integrity and structure analyzers on synthetic images with a known answer."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from via.analyzers import integrity, structure  # noqa: E402

CLI = ROOT / "scripts" / "analyze_visual_inference.py"


def _textured(size: tuple[int, int] = (512, 384), seed: int = 5) -> Image.Image:
    """Smooth random texture with some fine detail, like a photograph."""
    rng = np.random.default_rng(seed)
    w, h = size
    coarse = Image.fromarray(rng.integers(0, 255, (h // 8, w // 8), dtype=np.uint8)).resize(size, Image.BICUBIC)
    fine = rng.normal(0, 6, (h, w))
    luma = np.clip(np.asarray(coarse, float) + fine, 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([luma] * 3, axis=2))


def _luma(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("L"), dtype=np.float32)


def test_fractional_upscale_is_found_and_original_is_not() -> None:
    image = _textured((600, 450))
    scaled = image.resize((400, 300), Image.BILINEAR).resize((600, 450), Image.BILINEAR)
    found = integrity.detect_resampling(_luma(scaled), codec_grid=False)
    assert found["detected"] and 1.5 in found["scale_candidates"]
    assert not integrity.detect_resampling(_luma(image), codec_grid=False)["detected"]


def test_nearest_neighbour_doubling_is_found() -> None:
    image = _textured().resize((256, 192), Image.BICUBIC).resize((512, 384), Image.NEAREST)
    found = integrity.detect_resampling(_luma(image), codec_grid=False)
    assert found["detected"] and found["method"] == "repeated_pixels" and found["period_px"] == 2.0


def test_posterized_image_uses_few_levels() -> None:
    image = np.asarray(_textured())
    assert not integrity.tonal_levels(image)["reduced"]
    assert integrity.tonal_levels(image // 32 * 32 + 16)["reduced"]


def test_anti_aliasing_changes_the_hard_step_share() -> None:
    def shapes(scale: int) -> np.ndarray:
        canvas = Image.new("L", (400 * scale, 400 * scale), 60)
        draw = ImageDraw.Draw(canvas)
        rng = np.random.default_rng(3)
        for index in range(20):
            points = [tuple(int(v) * scale for v in rng.integers(0, 400, 2)) for _ in range(3)]
            draw.polygon(points, fill=120 + (index * 37) % 135)
        return np.asarray(canvas.resize((400, 400), Image.BOX), dtype=np.float32)

    assert integrity.hard_edges(shapes(1))["hard_step_pct"] > 80
    assert integrity.hard_edges(shapes(4))["hard_step_pct"] < 30


def test_overlay_text_near_the_border_is_boxed() -> None:
    image = Image.new("RGB", (640, 360), (40, 70, 40))
    assert integrity.overlay_candidates(np.asarray(image)) == []
    draw = ImageDraw.Draw(image)
    for x in range(20, 220, 14):
        draw.rectangle((x, 16, x + 3, 30), fill=(255, 255, 255))
        draw.rectangle((x, 16, x + 9, 19), fill=(255, 255, 255))
    boxes = integrity.overlay_candidates(np.asarray(image))
    assert boxes and boxes[0]["rect_pct"][0] < 10 and boxes[0]["rect_pct"][1] < 15


def test_black_bars_are_reported() -> None:
    image = np.asarray(_textured()).copy()
    image[:40] = 0
    image[-40:] = 0
    assert integrity.black_bars(image) == {"top": 40, "bottom": 40, "left": 0, "right": 0}


def test_noise_and_complexity_tiles_follow_the_content() -> None:
    rng = np.random.default_rng(1)
    luma = np.full((128, 256), 0.5, dtype=np.float32)
    luma[:, 128:] += rng.normal(0, 0.03, (128, 128)).astype(np.float32)
    noise, complexity = structure.noise_tiles(luma), structure.complexity_tiles(luma)
    assert noise[:, :4].max() < 0.002 and abs(float(np.median(noise[:, 4:])) - 0.03) < 0.01
    assert complexity[:, :3].max() < complexity[:, 5:].min()


def test_edge_kinds_and_a_gap() -> None:
    edges = np.zeros((200, 300), dtype=bool)
    edges[50, 20:120] = True
    edges[50, 124:220] = True  # 4 px break in the same line
    edges[150:152, 250] = True  # a speck
    kinds, summary = structure.classify_edges(edges)
    assert kinds[50, 60] == structure.CONTOUR and kinds[150, 250] == structure.ISOLATED
    assert summary["gap_count"] == 1 and 119 <= summary["gaps"][0]["x"] <= 124


def test_cli_writes_measurements_and_maps(tmp_path: Path) -> None:
    source = tmp_path / "a.png"
    _textured((600, 450)).resize((400, 300), Image.BILINEAR).resize((600, 450), Image.BILINEAR).save(source)
    run = subprocess.run(
        [sys.executable, "-B", str(CLI), str(source), "--analyzers", "all,integrity,structure", "--maps",
         "noise_map,complexity_map,edge_types", "--out-dir", str(tmp_path / "out"), "--answer"],
        capture_output=True, text=True, timeout=120,
    )
    assert run.returncode == 0, run.stderr
    assert "resampled" in run.stdout
    written = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert written == ["01_a_complexity_map.png", "01_a_edge_types.png", "01_a_noise_map.png"]


def test_compression_grid_downgrades_the_halo_diagnosis(tmp_path: Path) -> None:
    image = Image.new("RGB", (640, 480), (110, 110, 110))
    draw, rng = ImageDraw.Draw(image), np.random.default_rng(2)
    for _ in range(60):
        x, y = int(rng.integers(0, 600)), int(rng.integers(0, 440))
        draw.ellipse((x, y, x + 50, y + 40), fill=tuple(int(v) for v in rng.integers(30, 220, 3)))
    image = image.filter(ImageFilter.GaussianBlur(0.6)).filter(ImageFilter.UnsharpMask(radius=2, percent=300, threshold=0))

    def halo(name: str, **save: int) -> tuple[bool, list[str]]:
        source, report = tmp_path / name, tmp_path / f"{name}.json"
        image.save(source, **save)
        run = subprocess.run(
            [sys.executable, "-B", str(CLI), str(source), "--report", str(report)],
            capture_output=True, text=True, timeout=120,
        )
        assert run.returncode == 0, run.stderr
        data = json.loads(report.read_text())
        severities = [d["severity"] for d in data["diagnostics"] if d["id"].endswith("SHP-HALO")]
        return data["input"][0]["suspected_prior_compression"], severities

    clean_grid, clean = halo("clean.png")
    packed_grid, packed = halo("packed.jpg", quality=30)
    assert not clean_grid and clean and clean[0] in ("P0", "P1")
    assert packed_grid and packed == ["P2"]
