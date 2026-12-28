"""Known-answer cases for the nine problems reported from the Carrinho vs IA tests, and for the perspective types."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fixtures.test_helpers import run_cli
from via import projection, render
from via.analyzers.color import analyze_color, staircase
from via.analyzers.comparability import assess_comparability
from via.analyzers.pixel_grid import analyze_pixel_grid
from via.input_quality import BLOCK_GRID_SUPPORT, block_grid

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _save(path: Path, array: np.ndarray) -> Path:
    Image.fromarray(np.clip(np.rint(array), 0, 255).astype(np.uint8)).save(path)
    return path


def _sky(dither: float) -> np.ndarray:
    ramp = np.linspace(40, 62, 400)[:, None, None] * np.array([0.6, 0.8, 1.0]) + np.random.default_rng(1).uniform(-dither, dither, (400, 640, 1))
    picture = np.clip(np.rint(ramp), 0, 255).astype(np.uint8)
    image = Image.fromarray(picture)
    pen = ImageDraw.Draw(image)
    for x in range(20, 620, 60):
        pen.polygon([(x, 390), (x + 20, 250), (x + 20, 390)], fill=(50, 110, 60))
        pen.polygon([(x + 20, 390), (x + 20, 250), (x + 40, 390)], fill=(40, 92, 50))
    return np.asarray(image)


def test_1_text_is_never_an_empty_box(monkeypatch):
    render.load_font.cache_clear()
    monkeypatch.setattr(render, "_font_file", lambda: None)
    font = render.load_font(20)
    assert bytes(font.getmask("é")) == bytes(font.getmask("e"))
    render.load_font.cache_clear()


def test_2_shapes_on_the_8_px_phase_are_not_compression():
    y, x = np.mgrid[0:512, 0:512]
    boxes = (200 + ((x // 32 + y // 32) % 2) * 6).astype(np.float32)
    ratio, support = block_grid(boxes)
    assert ratio > 1.07 and support < BLOCK_GRID_SUPPORT


def test_3_a_dominant_sky_is_named_and_can_be_left_out(tmp_path):
    a = np.zeros((360, 640, 3)); a[:240] = (90, 160, 235); a[240:] = (110, 170, 80)
    path = _save(tmp_path / "a.png", a)
    whole = run_cli([path, "--palette", "--json"]).payload
    assert any(f["id"] == "dominant" for f in whole["findings"]) and whole["smooth_top_pct"] > 60
    alone = run_cli([path, "--palette", "--ignore-sky", "--json"]).payload
    assert alone["sky_ignored"] and abs(alone["current"]["families"][0]["hue"] - whole["current"]["families"][0]["hue"]) > 60


def test_4_the_answer_says_what_it_cannot_see(tmp_path):
    run = run_cli([_save(tmp_path / "a.png", _sky(0.5)), "--answer"])
    assert any("Out of reach" in line for line in run.payload["answer_contract"]["must_mention"])


def test_5_dithered_low_poly_has_no_banding_and_the_plain_gradient_has():
    assert analyze_color(_sky(0.5))["banding_detected"] is False
    steep = 60 + np.arange(720)[:, None, None] / 6 + np.random.default_rng(6).uniform(-0.5, 0.5, (720, 640, 1))
    assert staircase(np.rint(steep).astype(np.uint8).repeat(3, axis=2))[0] < 1.0
    plain = analyze_color(_sky(0.0))
    assert plain["banding_detected"] and plain["banding_staircase_step"] == 1.0


def test_6_and_7_texture_alpha_and_outputs(tmp_path):
    rgb = np.random.default_rng(2).integers(80, 160, (128, 128, 3), np.uint8)
    for name, floor in (("opaque", 255), ("clear", 90)):
        alpha = np.full((128, 128), 255, np.uint8); alpha[:20] = floor
        Image.fromarray(np.dstack([rgb, alpha])).save(tmp_path / f"{name}.png")
    assert run_cli(["--texture", tmp_path / "opaque.png", "--json"]).payload["warnings"] == []
    assert "transparency" in run_cli(["--texture", tmp_path / "clear.png", "--json"]).payload["warnings"][0]
    run = run_cli(["--texture", tmp_path / "opaque.png", "--summary", "--json-out", tmp_path / "o.json"])
    assert run.returncode == 0 and json.loads((tmp_path / "o.json").read_text())["mode"]
    refused = run_cli(["--texture", tmp_path / "opaque.png", "--json-out", tmp_path / "opaque.png", "--overwrite"])
    assert refused.returncode != 0


def test_8_locked_rate_and_browser_zeros_are_explained(tmp_path):
    values = np.round(np.random.default_rng(3).normal(16.67, 0.05, 1200), 1); values[::20] = 0
    (tmp_path / "f.csv").write_text("frametime_ms\n" + "\n".join(f"{v:.1f}" for v in values))
    fps = run_cli(["--fps-csv", tmp_path / "f.csv", "--json"]).payload["fps"]
    assert fps["locked_to_refresh_hz"] == 60 and fps["zero_duration_rows"] == 60
    free = np.random.default_rng(3).normal(16.67, 2.0, 1200)
    (tmp_path / "g.csv").write_text("frametime_ms\n" + "\n".join(f"{v:.2f}" for v in free))
    assert run_cli(["--fps-csv", tmp_path / "g.csv", "--json"]).payload["fps"]["locked_to_refresh_hz"] is None


def test_9_still_areas_are_reported_when_most_content_changed():
    r = np.random.default_rng(4)
    a, b = r.random((360, 640)).astype(np.float32), r.random((360, 640)).astype(np.float32)
    b[:, :200] = a[:, :200]
    out = assess_comparability(a, b)
    assert out["verdict"] != "comparable" and not out["per_pixel_metrics_reliable"]
    if out["verdict"] == "not_pixel_comparable":
        assert out["still_geometry"] is True


@pytest.mark.parametrize("pitch,yaw,kind", [(35.264, 45, "isometric"), (30, 45, "dimetric"), (40, 25, "trimetric")])
def test_parallel_drawings_are_named_with_their_tilt(pitch, yaw, kind):
    p, y = math.radians(pitch), math.radians(yaw)
    axes = {"x": np.array([math.cos(y), -math.sin(p) * math.sin(y)]), "up": np.array([0.0, math.cos(p)]),
            "z": np.array([-math.sin(y), -math.sin(p) * math.cos(y)])}
    found = projection.classify(dict.fromkeys(axes, "parallel"), axes)
    assert found["type"] == kind and abs(found["looks_down_deg"] - pitch) < 0.2


def test_oblique_and_point_perspectives():
    axes = {"x": np.array([1.0, 0]), "z": np.array([1.0, -1.0]), "up": np.array([0, 1.0])}
    assert projection.classify(dict.fromkeys(axes, "parallel"), axes)["type"] == "oblique"
    assert projection.classify({"x": "parallel", "z": "finite", "up": "parallel"}, axes)["type"] == "one_point"
    assert projection.classify({"x": "finite", "z": "finite"}, axes)["type"] == "unknown"


def test_lines_are_found_and_numbers_work_as_marks(tmp_path):
    def at(x, y, z):
        return 320 + (x - z) * 52, 240 + (x + z) * 30 + y * 60
    image = Image.new("RGB", (640, 480), (120, 140, 110)); pen = ImageDraw.Draw(image)
    for x, z in ((-2, 0), (1, -2), (1, 1)):
        pen.polygon([at(x, -1, z), at(x + 2, -1, z), at(x + 2, -1, z + 2), at(x, -1, z + 2)], fill=(210, 190, 90))
        pen.polygon([at(x, -1, z + 2), at(x + 2, -1, z + 2), at(x + 2, 0, z + 2), at(x, 0, z + 2)], fill=(90, 80, 40))
        pen.polygon([at(x + 2, -1, z), at(x + 2, -1, z + 2), at(x + 2, 0, z + 2), at(x + 2, 0, z)], fill=(50, 45, 25))
    image.save(tmp_path / "a.png")

    def tool(*args):
        return json.loads(subprocess.run([sys.executable, str(SCRIPTS / "perspective.py"), *map(str, args)], capture_output=True, text=True).stdout)
    lines = tool(tmp_path / "a.png", "--find")["lines"]
    near = lambda angle: [f["number"] for f in lines if abs((f["slope_deg"] - angle + 90) % 180 - 90) < 2]
    marks = {"lines": {"x": near(-30), "z": near(30), "up": near(90)}}
    assert all(len(v) >= 3 for v in marks["lines"].values())
    (tmp_path / "m.json").write_text(json.dumps(marks))
    assert tool(tmp_path / "a.png", tmp_path / "m.json", "--png", tmp_path / "o.png")["projection"]["type"] in ("isometric", "dimetric")
    (tmp_path / "m.json").write_text('{"lines": {"x": [999]}}')
    assert tool(tmp_path / "a.png", tmp_path / "m.json")["error"]["code"] == "bad_marks"


def test_pixel_art_grid_mixels_and_fractional_scale():
    r = np.random.default_rng(0)
    palette = r.integers(0, 255, (12, 3), np.uint8)
    art = palette[r.integers(0, 12, (60, 80))]
    big = np.repeat(np.repeat(art, 4, 0), 4, 1)
    clean = analyze_pixel_grid(big)
    assert (clean["state"], clean["pixel_size"]) == ("one_grid", 4)
    mixed = big.copy(); mixed[60:108, 100:148] = np.repeat(np.repeat(palette[r.integers(0, 12, (16, 16))], 3, 0), 3, 1)
    assert analyze_pixel_grid(mixed)["state"] == "mixed_sizes"
    assert analyze_pixel_grid(np.asarray(Image.fromarray(art).resize((200, 150), 0)))["state"] == "no_whole_number_grid"


def test_a_step_every_two_pixels_is_not_compression_but_jpeg_over_it_is(tmp_path):
    from via.input_quality import assess_input
    from via.core import load_and_prepare_image

    r = np.random.default_rng(8)
    quads = np.repeat(np.repeat(np.cumsum(r.normal(0, 0.8, (180, 320)), axis=1) + 120, 2, 0), 2, 1)
    big = np.repeat(np.repeat(r.normal(0, 0.35, (45, 80)), 8, 0), 8, 1)  # a little more on the 8 px phase, as in the real captures
    path = _save(tmp_path / "a.png", np.repeat((quads + big)[..., None], 3, axis=2))

    def suspected(p):
        image, meta = load_and_prepare_image(p)
        return assess_input(p, meta, image, image.size)
    clean = suspected(path)
    assert clean["two_px_pattern"] > 1.15 and not clean["suspected_prior_compression"]
    Image.open(path).save(tmp_path / "a.jpg", quality=60)
    Image.open(tmp_path / "a.jpg").save(tmp_path / "resaved.png")
    assert suspected(tmp_path / "resaved.png")["suspected_prior_compression"]


def test_a_one_level_step_only_alerts_in_dark_areas(tmp_path):
    for name, start, wanted in (("dark", 20, True), ("bright", 170, False)):
        ramp = np.rint(np.linspace(start, start + 20, 400))[:, None, None].repeat(640, 1).repeat(3, 2)
        run = run_cli([_save(tmp_path / f"{name}.png", ramp), "--style", "low_poly", "--json"])
        ids = [d["id"] for d in run.payload["results"][0]["diagnostics"]["probable_diagnoses"]]
        assert ("COL-BANDING" in ids) is wanted
