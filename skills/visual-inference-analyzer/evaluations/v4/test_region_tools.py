"""Region proposals, re-location of a region in a second image, and multi-scene history."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SKILL = Path(__file__).resolve().parents[2]
CLI = SKILL / "scripts" / "analyze_visual_inference.py"


def _cli(*args: str, ok: bool = True) -> dict:
    done = subprocess.run([sys.executable, "-B", str(CLI), *args], capture_output=True, text=True)
    assert (done.returncode == 0) is ok, done.stdout + done.stderr
    return json.loads(done.stdout or done.stderr)


def _scene(shift: int = 0) -> Image.Image:
    rng = np.random.default_rng(3)
    canvas = np.zeros((180, 320, 3), dtype=np.uint8)
    canvas[:] = (30, 40, 60)
    canvas[120:] = (40, 110, 50)
    patch = rng.integers(150, 255, (10, 14, 3), dtype=np.uint8).repeat(5, axis=0).repeat(5, axis=1)
    canvas[40:90, 100 + shift : 170 + shift] = patch
    return Image.fromarray(canvas)


def test_proposals_are_usable_as_regions_and_labelled_as_not_objects(tmp_path: Path) -> None:
    _scene().save(tmp_path / "a.png")
    out = _cli(str(tmp_path / "a.png"), "--propose-regions", str(tmp_path / "r"))
    assert len(out["proposals"]) >= 2 and "not recognised objects" in out["note"]
    measured = _cli(str(tmp_path / "a.png"), "--regions", out["regions_file"], "--json")
    items = measured["results"][0]["regions"]["items"]
    assert [i["name"] for i in items] == [p["name"] for p in out["proposals"]]


def test_a_moved_region_is_located_in_the_second_image(tmp_path: Path) -> None:
    _scene().save(tmp_path / "a.png")
    _scene(16).save(tmp_path / "b.png")
    (tmp_path / "r.json").write_text(
        json.dumps({"regions": [{"name": "crate", "rect": [31.25, 22.22, 21.875, 27.78]}]}), encoding="utf-8"
    )
    out = _cli(str(tmp_path / "a.png"), str(tmp_path / "b.png"), "--regions", str(tmp_path / "r.json"), "--json")
    located = out["results"][1]["regions"]["items"][0]["located_in_candidate"]
    assert located["found"] is True and abs(located["shift_pct"][0] - 5.0) <= 0.6 and abs(located["shift_pct"][1]) <= 0.6


def test_history_accumulates_reports_change_and_warns_about_styles(tmp_path: Path) -> None:
    _scene().save(tmp_path / "a.png")
    history = tmp_path / "history.json"
    first = _cli(str(tmp_path / "a.png"), "--multiscene-history", str(history), "--json")
    assert first["multiscene"]["history"] == {"entries": 1, "change_since_previous": {}}
    second = _cli(str(tmp_path / "a.png"), "--multiscene-history", str(history), "--style", "pixel_art", "--json")
    assert second["multiscene"]["history"]["entries"] == 2
    assert any("may not be compatible" in w for w in second["multiscene"]["warnings"])
    history.write_text("{}", encoding="utf-8")
    error = _cli(str(tmp_path / "a.png"), "--multiscene-history", str(history), "--json", ok=False)
    assert "invalid_history" in json.dumps(error) and history.read_text(encoding="utf-8") == "{}"


def test_region_metrics_can_be_targeted_and_hdr_state_is_reported(tmp_path: Path) -> None:
    _scene().save(tmp_path / "a.png")
    (tmp_path / "r.json").write_text(json.dumps({"regions": [{"name": "floor", "rect": [0, 70, 100, 30]}]}), encoding="utf-8")
    (tmp_path / "t.json").write_text(json.dumps({"defaults": {"regions.floor.luma_mean": [0.9, 1.0]}}), encoding="utf-8")
    out = _cli(str(tmp_path / "a.png"), "--regions", str(tmp_path / "r.json"),
               "--multiscene-targets", str(tmp_path / "t.json"), "--json")
    assert out["multiscene"]["scenes"][0]["failed_metrics"] == ["regions.floor.luma_mean"]
    _cli(str(tmp_path / "a.png"), "--check-hdr", "--report", str(tmp_path / "report.json"), "--json")
    measured = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))["measurements"]
    assert [m["value"] for m in measured if m["id"] == "img1:hdr.state"] == ["not_verifiable"]
