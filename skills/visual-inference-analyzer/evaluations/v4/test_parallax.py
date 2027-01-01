"""Parallax layers, a floor seen by a sliding camera, and cameras held at odd angles. Every picture is drawn here, so the answer is known."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from via import perspective, projection  # noqa: E402
from via.analyzers.registration import _sample  # noqa: E402
from via.core import to_luma  # noqa: E402

W, H = 640, 360
Y, X = np.mgrid[0:H, 0:W].astype(float)


def texture(width, height, seed):
    rng = np.random.default_rng(seed)
    a = sum(np.asarray(Image.fromarray(rng.random((height // k + 2, width // k + 2)).astype(np.float32)).resize((width, height), Image.BICUBIC)) * k**0.5 for k in (4, 9, 25))
    return ((a - a.min()) / np.ptp(a)).astype(np.float32)


def look(t, x, y):
    return _sample(t, x.astype(np.float32), y.astype(np.float32))[0]


def stacked(speeds, tops, camera=(0, 20, 44), dy=0.0, hud=False):
    sheets, out = [texture(1400, H + 120, i) * (0.5 + 0.1 * i) for i in range(len(speeds))], []
    for c in camera:
        picture = np.zeros((H, W))
        for t, v, top in zip(sheets, speeds, tops):
            picture = np.where(Y > top + 12 * np.sin(X / 40 + c * v / 40), look(t, X + 200 + v * c, Y + 60 + v * c * dy), picture)
        if hud:
            picture[10:60, 10:130] = texture(120, 50, 77)
        out.append(picture.astype(np.float32))
    return out


def floor(roll, pitch, focal=0.9, camera=(0, 0.35, 0.75)):
    t, f, a, b = texture(2400, 2400, 9), focal * W, math.radians(pitch), math.radians(roll)
    x0, y0 = X - W / 2, Y - H / 2
    x, y = math.cos(b) * x0 + math.sin(b) * y0, -math.sin(b) * x0 + math.cos(b) * y0
    down, far, out = math.cos(a) * y + math.sin(a) * f, -math.sin(a) * y + math.cos(a) * f, []
    for c in camera:
        z = 2.0 / np.maximum(down, 1e-6)
        out.append(np.where((down > 12) & (far * z * 90 < 2390), look(t, (x * z + c) * 90 + 1200, np.clip(far * z * 90, 0, 2390)), 0.5).astype(np.float32))
    return out, [((-math.tan(a) * f + math.sin(b) * side) / math.cos(b) + H / 2) / H * 100 for side in (-W / 2, W / 2)]


@pytest.mark.parametrize("speeds,tops,dy", [((0.25, 0.5, 1.0), (-99, 130, 240), 0.0), ((0.2, 0.6, 1.0), (-99, 120, 230), 0.3)])
def test_speed_of_each_flat_layer(speeds, tops, dy):
    r = projection.layers(stacked(speeds, tops, dy=dy))
    assert r["state"] == "flat_layers"
    assert [row["speed"] for row in r["layers"]] == pytest.approx(sorted(speeds, reverse=True), abs=0.02)
    assert [row["distance_vs_nearest"] for row in r["layers"]] == pytest.approx([1 / s for s in sorted(speeds, reverse=True)], rel=0.05)


def test_one_picture_with_a_menu_is_not_parallax():
    r = projection.layers(stacked((1.0,), (-99,), hud=True))
    assert r["state"] == "one_layer"
    assert "menu" in r["layers"][-1]["note"] and r["layers"][-1]["distance_vs_nearest"] is None


@pytest.mark.parametrize("roll,pitch", [(0, 15), (12, 20), (-15, 25)])
def test_a_floor_that_slides_gives_the_horizon_even_when_the_camera_is_rolled(roll, pitch):
    pictures, horizon = floor(roll, pitch)
    r = projection.layers(pictures)
    assert r["state"] == "floor_in_depth"
    assert r["floor"]["horizon_y_pct_left_right"] == pytest.approx(horizon, abs=8)
    assert r["floor"]["horizon_tilt_deg"] == pytest.approx(roll, abs=2)
    lens = 2 * math.degrees(math.atan(0.5 / 0.9))                                # 58 degrees: between the 45 and the 60 of the answer
    assert r["floor"]["looks_down_deg_by_field_of_view"]["45"] - 2 < pitch < r["floor"]["looks_down_deg_by_field_of_view"]["60"] + 2 and 45 < lens < 60


def test_zoom_turn_and_stillness_are_not_layers():
    t = texture(900, 600, 4)
    zoom = [look(t, (X - W / 2) * k + 450, (Y - H / 2) * k + 300).astype(np.float32) for k in (1, 0.97, 0.94)]
    assert projection.layers(zoom)["state"] == "zoom_or_forward"
    turn = [look(t, (X - W / 2) * math.cos(a) - (Y - H / 2) * math.sin(a) + 450, (X - W / 2) * math.sin(a) + (Y - H / 2) * math.cos(a) + 300).astype(np.float32) for a in (0, 0.02, 0.04)]
    assert projection.layers(turn)["state"] not in ("flat_layers", "floor_in_depth", "one_layer")
    assert projection.layers([zoom[0], zoom[0]])["state"] == "still"
    assert projection.layers([np.full((H, W), 0.5, np.float32)] * 2)["state"] == "unknown"


def test_something_that_walks_over_a_still_backdrop_is_not_parallax():
    back, walker, out = texture(W, H, 1), texture(90, 120, 2), []
    for x in (200, 212, 226):
        p = back.copy()
        p[150:270, x:x + 90] = walker
        out.append(p)
    assert projection.layers(out)["state"] == "mostly_still"


def boxes(pitch, roll, focal=1.1, width=960, height=720):
    im = Image.new("RGB", (width * 2, height * 2), (130, 140, 120))
    d, f, (a, b, t) = ImageDraw.Draw(im), focal * width, np.radians((pitch, roll, 35))
    turn = np.array([[np.cos(b), np.sin(b), 0], [-np.sin(b), np.cos(b), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) \
        @ np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])

    def at(v):
        q = turn @ np.array(v, float) + (0, 0, 12)
        return q[:2] / q[2] * f + (width / 2, height / 2)
    lines = {"x": [], "z": [], "up": []}
    for x, z in ((-4, 1), (1.5, 0.5), (-2, -3)):
        c = {(i, j, k): at((x + 2 * i, 1 - 2 * j, z + 2 * k)) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        for i, j, k in c:
            for name, other in (("x", (1, j, k)), ("up", (i, 1, k)), ("z", (i, j, 1))):
                if other != (i, j, k):
                    d.line([tuple(2 * c[i, j, k]), tuple(2 * c[other])], fill=(30, 30, 30), width=5)
                    lines[name].append([float(v) for v in (*(c[i, j, k] / (width / 100, height / 100)), *(c[other] / (width / 100, height / 100)))])
    return im.resize((width, height), Image.BOX), lines


@pytest.mark.parametrize("pitch,roll,name", [(30, 0, "high angle"), (30, 20, "Dutch"), (25, -35, "Dutch"), (-20, 15, "looking up"), (-30, 0, "looking up"), (84, 0, "straight down")])
def test_camera_at_an_odd_angle(pitch, roll, name):
    im, lines = boxes(pitch, roll)
    c = perspective.solve(to_luma(np.asarray(im)), {"lines": lines}, 6.0)["camera"]
    assert c["looks_down_deg"] == pytest.approx(pitch, abs=1) and name in c["shot"]
    assert c["roll_deg"] is None if pitch > 80 else c["roll_deg"] == pytest.approx(roll, abs=1)
    assert c["field_of_view_deg"] == pytest.approx(48.9, abs=2.5)


def test_circles_that_lean_alike_mean_a_rolled_camera():
    def row(lean):
        return {"state": "weak", "leans_deg": lean, "outline_seen": 1.0, "range_deg": [40.0, 43.0], "looks_down_here_deg": 42.0}
    for leans, rolled in (((-19.7, -14.1), True), ((-20.0,), False), ((-15.0, 15.0), False), ((-12.0, -40.0), False)):
        out = {"circles": [row(v) for v in leans]}
        perspective._rolled(out)
        assert ("camera_roll_from_circles" in out) == rolled
        assert all((c["state"] == "measured") == rolled for c in out["circles"])
        if rolled:
            assert out["camera_roll_from_circles"]["roll_deg"] == pytest.approx(16.9, abs=0.1)


def test_command_line(tmp_path):
    names = []
    for n, p in enumerate(stacked((0.25, 0.5, 1.0), (-99, 130, 240))):
        names.append(str(tmp_path / f"{n}.png"))
        Image.fromarray((p * 255).astype(np.uint8)).save(names[-1])
    run = lambda *a: subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "perspective.py"), *a], capture_output=True, text=True)
    r = run(names[0], "--layers", *names[1:], "--png", str(tmp_path / "map.png"))
    answer = json.loads(r.stdout)
    assert r.returncode == 0 and answer["kind"] == "backdrop_layers" and answer["state"] == "flat_layers" and (tmp_path / "map.png").is_file()
    assert not any(k.startswith("_") for k in answer)
    r = run(names[0], "--layers", names[1], "--scroll", names[2])
    assert r.returncode == 1 and json.loads(r.stdout)["error"]["code"] == "bad_value"
