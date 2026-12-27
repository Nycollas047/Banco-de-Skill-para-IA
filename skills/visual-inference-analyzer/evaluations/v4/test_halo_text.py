"""Halo alerts: letters on panels must not read as a severe defect, and a real halo must still do so."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fixtures.test_helpers import run_cli
from via.analyzers.fidelity import evaluate_oversharpening_warnings

_SHARPEN = ImageFilter.UnsharpMask(radius=2, percent=220, threshold=0)


def _panel(size=13, dark=True):
    """A screen of text and boxes, like a test-result infographic."""
    rng = np.random.default_rng(1)
    back, ink = ((18, 22, 30), (220, 225, 230)) if dark else ((240, 240, 236), (30, 30, 34))
    image = Image.new("RGB", (1280, 720), back)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=size)
    words = "frame time analysis shadow halo sharpness exposure RGB 1080p FPS detail map".split()
    for y in range(20, 700, size + 9):
        draw.text((24, y), " ".join(rng.choice(words, 18)), fill=ink, font=font)
    for x in (640, 960):
        draw.rectangle([x, 380, x + 280, 660], outline=ink, width=2)
    return image


def _buildings():
    """Wide dark shapes against a graded sky: a scene where sharpening halos are real."""
    rng = np.random.default_rng(3)
    ramp = np.linspace(0, 1, 720)[:, None] * np.ones((720, 1280))
    sky = np.dstack([150 + 60 * ramp, 180 + 40 * ramp, np.full((720, 1280), 230.0)])
    image = Image.fromarray(sky.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    for x in range(10, 1280, 70):
        draw.rectangle([x, 200 + int(rng.integers(0, 250)), x + 44, 720], fill=(30, 34, 40))
    return image.filter(ImageFilter.GaussianBlur(0.6))


def _run(tmp_path, *images):
    paths = []
    for index, image in enumerate(images):
        paths.append(tmp_path / f"{index}.png")
        image.save(paths[-1])
    run = run_cli([*paths, "--json"])
    assert run.returncode == 0, run.stdout
    return run.payload["results"]


def _severity(item, diag="SHP-HALO"):
    return {d["id"]: d["severity"] for d in item["diagnostics"]["probable_diagnoses"]}.get(diag)


@pytest.mark.parametrize("size,dark", [(11, True), (13, True), (13, False), (22, True), (32, True)])
@pytest.mark.parametrize("sharpen", [False, True])
def test_a_text_panel_never_passes_p2(tmp_path, size, dark, sharpen):
    image = _panel(size, dark)
    item = _run(tmp_path, image.filter(_SHARPEN) if sharpen else image)[0]
    assert _severity(item) in (None, "P2")


def test_a_lowered_alert_says_why(tmp_path):
    item = _run(tmp_path, _panel().filter(_SHARPEN))[0]
    diag = next(d for d in item["diagnostics"]["probable_diagnoses"] if d["id"] == "SHP-HALO")
    assert diag["verdict_status"] == "verification_required" and "two-tone" in diag["hypothesis"]
    assert "--exclude-rect" in diag["alternative_explanations"][0]


def test_a_real_halo_in_a_scene_stays_severe(tmp_path):
    item = _run(tmp_path, _buildings().filter(_SHARPEN))[0]
    assert item["oversharpening"]["overshoot_in_two_tone_areas_pct"] < 30
    assert _severity(item) == "P0"


def test_a_rise_against_a_reference_keeps_text_severe(tmp_path):
    """Same content, halo clearly higher than before: that is evidence, not the letters."""
    reference, sharpened = _run(tmp_path, _panel(), _panel().filter(_SHARPEN))
    assert sharpened["halo_rose_vs_reference"] is True
    assert _severity(sharpened) in ("P0", "P1")
    assert "halo_rose_vs_reference" not in reference


@pytest.mark.parametrize("after,warns", [(9.0, False), (9.8, False), (12.0, True)])
def test_upscaled_is_reported_only_when_the_halo_rose(after, warns):
    def metrics(width, height, overshoot):
        return {
            "native_resolution": {"width": width, "height": height},
            "oversharpening": {"overshoot_edge_pct": overshoot, "risk_level_en": "Moderate"},
        }

    _, upscaled = evaluate_oversharpening_warnings(metrics(1920, 1080, 9.0), metrics(3840, 2160, after), 1)
    assert upscaled is warns
