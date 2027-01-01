"""Camera tilt without straight edges: discs drawn by a known camera, a walking figure and scrolling backdrops."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from via import perspective, projection  # noqa: E402

W, H = 640, 360


def disc(pitch, focal, drop=0.0, x=0.0, z=0.0, noise=0.02, seed=0):
    """A thick disc on a tiled floor. Returns luma, the rough mark (percent) and the true angle at the disc."""
    p = math.radians(pitch)
    ahead, up = np.array([0, -math.sin(p), math.cos(p)]), np.array([0, math.cos(p), math.sin(p)])
    eye = -ahead * 6.4 * focal

    def project(points):
        q = np.asarray(points, float) - eye
        depth = q @ ahead
        return np.stack([W / 2 + focal * W * q[..., 0] / depth, H / 2 + drop * H - focal * W * (q @ up) / depth], -1)

    image = Image.new("RGB", (2 * W, 2 * H), (96, 112, 80))
    pen = ImageDraw.Draw(image)
    for k in np.linspace(-6, 6, 25):
        for line in (((-6, 0, k), (6, 0, k)), ((k, 0, -6), (k, 0, 6))):
            pen.line([tuple(v) for v in project(line) * 2], fill=(112, 128, 92), width=3)
    turn = np.linspace(0, 2 * np.pi, 200)
    for height, colour in ((0.0, (50, 44, 40)), (0.12, (150, 140, 128))):
        rim = project(np.stack([x + np.cos(turn), 0 * turn + height, z + np.sin(turn)], -1))
        pen.polygon([tuple(v) for v in rim * 2], fill=colour)
    luma = np.asarray(image.resize((W, H), Image.BOX), float).mean(2) / 255 + np.random.default_rng(seed).normal(0, noise, (H, W))
    (x0, y0), (x1, y1) = rim.min(0), rim.max(0)
    sight = np.array([x, 0.12, z]) - eye
    return luma.clip(0, 1), [50 * (x0 + x1) / W + 0.4, 50 * (y0 + y1) / H - 0.4, 100 * (x1 - x0) / W + 0.4, 100 * (y1 - y0) / H - 0.4], math.degrees(
        math.asin(-sight[1] / np.linalg.norm(sight)))


@pytest.mark.parametrize("pitch", (20, 30, 40, 55, 70))
@pytest.mark.parametrize("focal,drop,x,z", ((1.0, 0, 0, 0), (2.5, 0.25, 0.8, -0.5), (6.0, -0.2, -0.8, 0.5)))
def test_disc_gives_the_angle_whatever_the_lens(pitch, focal, drop, x, z):
    luma, mark, truth = disc(pitch, focal, drop, x, z)
    row = projection.circles(luma, [{"ellipse": mark}], 6)[0][0]
    assert row["state"] in ("measured", "weak")
    assert abs(row["looks_down_here_deg"] - truth) < 4
    assert row["range_deg"][0] - 1 <= truth <= row["range_deg"][1] + 1


def test_nothing_round_is_unknown():
    flat = np.full((H, W), 0.5) + np.random.default_rng(0).normal(0, 0.01, (H, W))
    assert projection.circles(flat, [{"ellipse": [50, 50, 20, 15]}], 6)[0][0]["state"] == "unknown"


def test_a_turned_ellipse_is_not_called_measured():
    image = Image.new("L", (W, H), 90)
    ImageDraw.Draw(image).ellipse((220, 130, 420, 230), fill=190)
    luma = np.asarray(image.rotate(25, resample=Image.BICUBIC, fillcolor=90), float) / 255
    row = projection.circles(luma, [{"ellipse": [50, 50, 31.25, 27.8, -25]}], 6)[0][0]
    assert row["state"] == "weak" and "leans" in row["reads_as"]


def walk(above, noise, seed=0, steps=12, shift=True):
    rng = np.random.default_rng(seed)
    marks = []
    for k in range(steps):
        at = 250.0 - 12 * k                              # position on the map
        moved = 9.0 * k if shift else 0.0                # the backdrop came down meanwhile
        size = 24 * (at - (250 - above * H)) / (above * H)
        marks.append({"at": [50, (at + moved) / H * 100], "size": size + rng.normal(0, noise), "map_shift": [0, moved]})
    return marks


def test_walk_finds_the_horizon_on_a_sliding_map():
    out = projection.horizon_from_walk(walk(3.0, 0.15), (W, H))
    truth = 3.0 - 12 * 5.5 / H                           # from the middle of the walk, not from its first step
    assert out["state"] == "measured" and out["horizon_range"][0] <= truth <= out["horizon_range"][1]


def test_walk_survives_one_bad_reading_and_counts_it():
    marks = walk(3.0, 0.1)
    marks[-1]["size"] += 5
    out = projection.horizon_from_walk(marks, (W, H))
    assert out["steps_left_out"] == 1 and abs(out["horizon_above_picture_heights"] - 3) < 0.6


def test_same_size_everywhere_is_not_a_horizon():
    marks = walk(3000.0, 0.1)
    out = projection.horizon_from_walk(marks, (W, H))
    assert out["state"] in ("no_growth_seen", "weak")
    assert projection.horizon_from_walk(marks[:3], (W, H))["state"] == "unknown"


def texture(seed=2):
    rng = np.random.default_rng(seed)
    a = sum(np.asarray(Image.fromarray(rng.random((n, n)).astype(np.float32)).resize((1200, 1200), Image.BICUBIC)) / k for k, n in enumerate((20, 60, 200, 500), 1))
    return (a - a.min()) / np.ptp(a)


def test_scroll_tells_sliding_from_zooming():
    a = texture()
    slide = [a[200 + 9 * k:200 + 9 * k + H, 200 + 14 * k:200 + 14 * k + W] for k in range(4)]
    out = projection.scroll(slide)
    assert out["state"] == "slides_flat" and np.allclose(out["pairs"][0]["shift_px"], [-14, -9], atol=0.3)
    assert np.allclose(out["pairs"][-1]["map_shift"], [-42, -27], atol=0.6)
    big = Image.fromarray((a * 255).astype(np.uint8))
    zoom = [np.asarray(big.crop((200 + 10 * k, 200 + 6 * k, 200 + W - 10 * k, 200 + H - 6 * k)).resize((W, H), Image.BICUBIC), float) / 255 for k in range(4)]
    assert projection.scroll(zoom)["state"] == "camera_moves"
    assert projection.scroll([slide[0]] * 3)["state"] == "still"


def test_lens_from_tilt_and_horizon():
    focal, pitch = 2.5, 38.0
    above = focal * math.tan(math.radians(pitch)) * W / H          # spot on the optical axis
    out = projection.lens(pitch, above, H / W)
    assert abs(out["focal_in_picture_widths"] - focal) < 0.02 and out["range"][0] <= focal <= out["range"][1]


def test_command_takes_circles_without_lines(tmp_path, capsys):
    luma, mark, truth = disc(38, 2.5)
    picture, marks = tmp_path / "p.png", tmp_path / "m.json"
    Image.fromarray((luma * 255).astype(np.uint8)).convert("RGB").save(picture)
    marks.write_text(json.dumps({"circles": [{"name": "lid", "ellipse": mark}]}))
    assert perspective.main([str(picture), str(marks), "--png", str(tmp_path / "o.png"), "--svg", str(tmp_path / "o.svg")]) == 0
    out = json.loads(capsys.readouterr().out)
    assert abs(out["circles"][0]["looks_down_here_deg"] - truth) < 2 and (tmp_path / "o.png").is_file()
    assert perspective.main([str(picture), "--scroll", str(picture), str(picture)]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "still"
    marks.write_text("{}")
    assert perspective.main([str(picture), str(marks)]) == 1


@pytest.mark.parametrize("step", ({"at": [50, 10], "size": 0}, {"at": [50, 10], "size": -3}, {"at": [50, 10], "size": float("nan")}, {"at": [50], "size": 9},
                                  {"at": [50, 10], "size": 9, "map_shift": "x"}, {"at": [50, 10], "size": 9, "map_shift": [1]}, None, "x"))
def test_bad_steps_are_refused_with_a_message(step):
    with pytest.raises(projection.ValidationError):
        projection.horizon_from_walk([step] * 5, (W, H))


def test_half_an_outline_is_not_a_measurement():
    """A tall mark laid across a flat disc finds a piece of its rim: it gave 24 degrees for a disc seen at 38."""
    luma, mark, truth = disc(38, 2.5)
    tall = [mark[0], mark[1], mark[2] * 0.4, mark[3] * 1.6]
    row = projection.circles(luma, [{"ellipse": tall}], 7)[0][0]
    assert row["state"] != "measured" or abs(row["looks_down_here_deg"] - truth) < 4


def test_missing_picture_is_an_answer_not_a_crash(tmp_path, capsys):
    for args in (["/none.png", "--scroll", "/none2.png"], ["/none.png", "--find"]):
        assert perspective.main(args) == 1
        assert json.loads(capsys.readouterr().out)["error"]["message"]
