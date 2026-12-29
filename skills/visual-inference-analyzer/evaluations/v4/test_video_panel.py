"""``--video --panel``: side-by-side videos with fixed scales, a sheet of frames and per-frame numbers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import run_cli
from via.visualization.video_maps import PANEL_VIEWS, PanelCanvas, panel_view

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")


def _clip(folder: Path, levels: list[int], size: tuple[int, int] = (160, 96)) -> Path:
    """One flat grey per frame with a black square, so every number is known."""
    for index, level in enumerate(levels):
        frame = np.full((size[1], size[0], 3), level, dtype=np.uint8)
        frame[16:48, 16:48] = 0
        Image.fromarray(frame).save(folder / f"f{index:03d}.png")
    out = folder / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(folder / "f%03d.png"),
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(out)], check=True)
    return out


def _frames_of(video: Path, size: tuple[int, int]) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, size[1], size[0], 3)


@pytest.mark.parametrize("name", list(PANEL_VIEWS))
def test_every_view_has_the_size_of_the_frame_and_numbers(name):
    rgb = np.random.default_rng(1).integers(0, 256, (90, 120, 3), dtype=np.uint8)
    view, numbers = panel_view(name, rgb, cut=128, grid=(16, 9))
    assert view.shape == rgb.shape and view.dtype == np.uint8
    assert all(np.isfinite(v) for v in numbers) and len(numbers) == (2 if name == "clipping" else 1)
    canvas = PanelCanvas(name, (121, 91))
    assert canvas.size[0] % 2 == 0 and canvas.size[1] % 2 == 0


def test_the_scales_are_fixed_and_do_not_stretch_to_each_frame():
    dim, bright = (np.full((32, 32, 3), level, dtype=np.uint8) for level in (40, 90))
    first, one = panel_view("light_flow", dim, cut=0, grid=(4, 4))
    second, two = panel_view("light_flow", bright, cut=0, grid=(4, 4))
    assert one == [40.0] and two == [90.0] and not np.array_equal(first, second)
    assert panel_view("binary_entropy", dim, cut=60, grid=(4, 4))[1] == [0.0]
    assert panel_view("binary_entropy", bright, cut=60, grid=(4, 4))[1] == [100.0]


@needs_ffmpeg
def test_panel_writes_a_video_a_sheet_and_the_numbers_for_each_view(tmp_path):
    levels = [60, 60, 60, 200, 200, 200, 200, 200]
    done = run_cli(["--video", _clip(tmp_path, levels), "--panel", "light_flow,binary_entropy", "--out-dir", tmp_path / "out", "--json"])
    assert done.returncode == 0, done.stdout + done.stderr
    result = done.payload
    assert sorted(result["views"]) == ["binary_entropy", "light_flow"]
    bright = result["views"]["binary_entropy"]["values"]
    assert len(bright) == len(levels) and bright[0] == [0.0] and bright[-1][0] > 85.0  # one cut for the clip
    assert 60 <= result["black_white_cut"] < 200
    assert result["source"]["fps"] == pytest.approx(10.0, abs=0.1) and result["times_s"][3] == pytest.approx(0.3, abs=0.01)
    saved = json.loads((tmp_path / "out" / "clip_painel.json").read_text(encoding="utf-8"))
    assert saved["views"] == result["views"]
    canvas = PanelCanvas("light_flow", (160, 96))
    made = _frames_of(tmp_path / "out" / "clip_painel_light_flow.mp4", canvas.size)
    assert len(made) == len(levels)
    left, right = made[0][canvas.top + 70, 100], made[0][canvas.top + 70, 160 + canvas.gap + 100]
    assert np.abs(left.astype(int) - 60).max() <= 8  # original on the left
    assert right[2] > right[0] + 60  # dark grey is blue on the map
    with Image.open(tmp_path / "out" / "clip_painel_light_flow_quadros.png") as sheet:
        assert sheet.size == (canvas.size[0], canvas.size[1] * len(result["frames_in_sheet"]))
    assert not list((tmp_path / "out").glob(".*"))


@needs_ffmpeg
def test_panel_keeps_a_window_and_says_the_video_goes_on(tmp_path):
    clip = _clip(tmp_path, [20 * i for i in range(10)])
    done = run_cli(["--video", clip, "--panel", "edges", "--video-start", "0.2", "--video-max-frames", "4",
                    "--out-dir", tmp_path / "out", "--json"])
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.payload["source"]["frames"] == 4 and done.payload["times_s"][0] == pytest.approx(0.2, abs=0.01)
    assert any("goes on" in warning for warning in done.payload["warnings"])


@needs_ffmpeg  # without it the whole capability is refused first, as capability_unavailable
@pytest.mark.parametrize(
    "args, code",
    [
        (["--panel", "all"], "unsupported_option"),
        (["--video", "x.mp4", "--panel", "all"], "missing_out_dir"),
        (["--video", "x.mp4", "--panel", "nothing", "--out-dir", "OUT"], "bad_panel"),
        (["--video", "x.mp4", "--panel", "all", "--motion", "--out-dir", "OUT"], "unsupported_option"),
    ],
)
def test_wrong_panel_requests_are_refused(tmp_path, args, code):
    done = run_cli([*(tmp_path / "out" if a == "OUT" else a for a in args), "--json"])
    assert done.returncode == 1 and done.payload["error"]["code"] == code, done.stdout
    assert not (tmp_path / "out").exists()


@needs_ffmpeg
def test_the_panel_says_which_colour_matrix_it_used_and_used_it(tmp_path):
    """A map's colours are its values: a player must not have to guess how to read them."""
    colour = (200, 40, 90)
    for index in range(4):
        Image.fromarray(np.full((96, 160, 3), colour, dtype=np.uint8)).save(tmp_path / f"f{index:03d}.png")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(tmp_path / "f%03d.png"),
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(clip)], check=True)
    read = _frames_of(clip, (160, 96))[0].astype(int)
    out = tmp_path / "out"
    assert run_cli(["--video", str(clip), "--panel", "light_flow", "--out-dir", str(out)]).returncode == 0
    video = out / "clip_painel_light_flow.mp4"
    stream = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-of", "json", "-show_entries",
         "stream=width,height,color_space,color_primaries,color_transfer,color_range", str(video)],
        check=True, capture_output=True).stdout)["streams"][0]
    assert (stream["color_space"], stream["color_primaries"], stream["color_transfer"], stream["color_range"]) == (
        "bt709", "bt709", "bt709", "tv")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-frames:v", "1", "-vf", "scale=in_color_matrix=bt709:in_range=tv",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], check=True, capture_output=True).stdout
    shown = np.frombuffer(raw, dtype=np.uint8).reshape(stream["height"], stream["width"], 3).astype(int)
    # The centre of the left half, which holds the original picture below the 40-pixel header.
    assert np.abs(shown[40 + 48, 80] - read[48, 80]).max() <= 4


def _regions(folder: Path, *entries: dict) -> Path:
    path = folder / "regions.json"
    path.write_text(json.dumps({"regions": list(entries)}), encoding="utf-8")
    return path


@needs_ffmpeg
def test_each_region_is_measured_only_in_its_own_time(tmp_path):
    clip = _clip(tmp_path, [40, 60, 80, 100, 120])  # 10 fps: frames at 0.0 .. 0.4 s
    regions = _regions(
        tmp_path,
        {"name": "square", "rect": [15, 22, 10, 20]},
        {"name": "floor", "rect": [60, 60, 30, 30], "from_s": 0.1, "to_s": 0.3},
    )
    out = tmp_path / "out"
    done = run_cli(["--video", str(clip), "--panel", "light_flow", "--regions", str(regions), "--out-dir", str(out)])
    assert done.returncode == 0, done.stderr
    record = json.loads((out / "clip_painel.json").read_text(encoding="utf-8"))
    square, floor = record["regions"]
    assert square["values"] == [0.0] * 5 and square["letter"] == "A"
    assert floor["values"][0] is None and floor["values"][4] is None and floor["frames"] == 3
    assert floor["values"][1:4] == pytest.approx([60, 80, 100], abs=1.5)  # the clip is re-encoded once
    assert not any("corte" in w or "desloca" in w for w in record["warnings"])
    plain = tmp_path / "plain"
    assert run_cli(["--video", str(clip), "--panel", "light_flow", "--out-dir", str(plain)]).returncode == 0
    with_graph = Image.open(out / "clip_painel_light_flow_quadros.png").size
    without = Image.open(plain / "clip_painel_light_flow_quadros.png").size
    assert with_graph[0] == without[0] and with_graph[1] > without[1]


@needs_ffmpeg
def test_a_region_across_a_cut_or_a_moving_picture_is_warned_about(tmp_path):
    rng = np.random.default_rng(3)
    wide = np.repeat(np.repeat(rng.integers(0, 256, (24, 60), dtype=np.uint8), 8, axis=0), 8, axis=1)
    other = np.repeat(np.repeat(rng.integers(0, 256, (24, 40), dtype=np.uint8), 8, axis=0), 8, axis=1)
    frames = [wide[:192, x:x + 320] for x in (0, 6, 12)] + [other]
    for index, frame in enumerate(frames):
        Image.fromarray(np.repeat(frame[..., None], 3, axis=2)).save(tmp_path / f"f{index:03d}.png")
    clip = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(tmp_path / "f%03d.png"),
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(clip)], check=True)
    regions = _regions(tmp_path, {"name": "middle", "rect": [25, 25, 50, 50]})
    out = tmp_path / "out"
    assert run_cli(["--video", str(clip), "--panel", "edges", "--regions", str(regions), "--out-dir", str(out)]).returncode == 0
    warnings = " ".join(json.loads((out / "clip_painel.json").read_text(encoding="utf-8"))["warnings"])
    assert "corte provável" in warnings and "desloca em 2 de 4" in warnings


@needs_ffmpeg
@pytest.mark.parametrize("entry", [
    {"name": "a", "rect": [0, 0, 10, 10], "from_s": 2, "to_s": 1},
    {"name": "a", "rect": [0, 0, 10, 10], "role": "exclude"},
    {"name": "a", "rect": [0, 0, 10, 10], "from_s": "1"},
])
def test_a_region_the_panel_cannot_use_is_refused(tmp_path, entry):
    clip = _clip(tmp_path, [40, 60, 80])
    done = run_cli(["--video", str(clip), "--panel", "light_flow", "--regions", str(_regions(tmp_path, entry)),
                    "--out-dir", str(tmp_path / "out")])
    assert done.returncode != 0 and "invalid_regions" in done.stdout + done.stderr
    assert not list(tmp_path.glob("out/*.mp4"))


def _scene(seed: int, size: tuple[int, int] = (160, 96)) -> np.ndarray:
    """A layout of flat blocks: the same seed is the same place."""
    blocks = np.random.default_rng(seed).integers(40, 200, (12, 20, 1), dtype=np.uint8)
    return np.repeat(np.repeat(np.repeat(blocks, 8, axis=0), 8, axis=1), 3, axis=2)[: size[1], : size[0]]


def _encode(folder: Path, frames: list[np.ndarray]) -> Path:
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"f{index:03d}.png")
    out = folder / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-framerate", "10", "-i", str(folder / "f%03d.png"),
         "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", str(out)], check=True)
    return out


def _scan(video: Path, *extra: str) -> dict:
    done = run_cli(["--video", video, "--scan", "--json", *extra])
    assert done.returncode == 0, done.stdout + done.stderr
    return done.payload


@needs_ffmpeg
def test_the_scan_finds_the_defects_put_at_known_times(tmp_path):
    here, there = _scene(1), _scene(2)

    def alive(base: np.ndarray, i: int) -> np.ndarray:  # something small moves, so frames are not repeats
        frame = base.copy()
        frame[60:72, 10 + i % 40 * 3:22 + i % 40 * 3] = 255
        return frame

    frames = [alive(here, i) for i in range(40)]  # 0.0 to 3.9 s: still camera
    frames[20] = np.clip(frames[20].astype(int) + 60, 0, 255).astype(np.uint8)  # 2.0 s: one-frame flash
    wide = _scene(3, (400, 96))
    frames += [wide[:, i * 4:i * 4 + 160] for i in range(30)]  # 4.0 to 6.9 s: the camera pans
    frames += [np.zeros_like(here)] * 10  # 7.0 to 7.9 s: black
    frames += [alive(there, i) for i in range(10)] + [there] * 10 + [alive(there, i) for i in range(10)]  # 9.0 to 9.9: frozen
    for i in range(30):  # 11.0 to 13.9 s: the first place again, under a cooler and darker light
        frame = (alive(here, i) * np.array([0.6, 0.75, 1.0])).astype(np.uint8)
        frames.append(frame)
    out = _scan(_encode(tmp_path, frames), "--out-dir", str(tmp_path / "out"))

    still = [(s["start_s"], s["end_s"]) for s in out["still_stretches"]]
    assert still == [(0.0, 3.9), (8.0, 10.9), (11.0, 13.9)]  # the flash does not split the first one
    assert out["flashes_s"] == [2.0]
    assert out["dark_s"] == [[7.0, 7.9]]
    assert any(a <= 9.1 and b >= 9.8 for a, b in out["frozen_s"])
    assert {4.0, 8.0, 11.0} <= set(out["cuts_s"])
    first, frozen, revisit = out["still_stretches"]
    assert [m["id"] for m in first["same_framing_as"]] == [revisit["id"]] and not frozen["same_framing_as"]
    assert first["options"] == "--video-start 0.00 --video-max-frames 40"
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["clip_varredura.json", "clip_varredura.svg", "clip_varredura_trechos.png"]
    assert "<svg" in (tmp_path / "out" / "clip_varredura.svg").read_text(encoding="utf-8")


@needs_ffmpeg
def test_a_pulsing_picture_is_listed_and_a_slow_pan_is_not_called_still(tmp_path):
    here = _scene(4)
    pulse = [here if i % 2 else np.clip(here.astype(int) + 30, 0, 255).astype(np.uint8) for i in range(12)]
    wide = _scene(5, (240, 96))
    slow = [wide[:, i:i + 160] for i in range(60)]  # one pixel a frame
    out = _scan(_encode(tmp_path, pulse + slow))
    assert out["pulsing_s"] and out["pulsing_s"][0][0] <= 0.3 and out["pulsing_s"][0][1] >= 0.9
    assert not [s for s in out["still_stretches"] if s["end_s"] > 3.0]
    assert out["files"] == []


@needs_ffmpeg
def test_the_scan_refuses_options_it_would_ignore(tmp_path):
    video = _encode(tmp_path, [_scene(1)] * 5)
    for extra in (["--panel", "light_flow"], ["--video-max-frames", "10"], ["--check-hdr"]):
        done = run_cli(["--video", video, "--scan", "--out-dir", tmp_path / "out", *extra, "--json"])
        assert done.returncode == 1 and done.payload["error"]["code"] == "unsupported_option", done.stdout


def _flat(folder: Path, name: str, colours: list[tuple[int, int, int]], scale: int = 1, shift: int = 0, rows: int = 96) -> Path:
    """One place (blocks along the top) with one known colour below; ``shift`` moves the block grid: another place."""
    where = folder / name
    where.mkdir()
    frames = []
    for colour in colours:
        frame = np.roll(_scene(1), (shift, shift), axis=(0, 1))[:rows]
        frame[48:] = colour
        frames.append(np.repeat(np.repeat(frame, scale, axis=0), scale, axis=1))
    return _encode(where, frames)


def _compare(video: Path, out: Path, *extra: object):
    return run_cli(["--video", video, "--panel", "light_flow", "--out-dir", out, "--json", *extra])


@needs_ffmpeg
def test_a_comparison_measures_the_same_rectangle_on_both_windows(tmp_path):
    video = _flat(tmp_path, "v", [(200, 100, 50)] * 10 + [(50, 100, 200)] * 10)
    regions = tmp_path / "r.json"
    regions.write_text('{"regions": [{"name": "chao", "rect": [20, 60, 30, 30]}]}', encoding="utf-8")
    done = _compare(video, tmp_path / "out", "--compare-start", "1.0", "--video-max-frames", "10", "--regions", regions)
    assert done.returncode == 0, done.stdout + done.stderr
    result = done.payload
    (region,) = result["regions"]
    assert region["window_1"]["mean_rgb"] == pytest.approx([200, 100, 50], abs=2)
    assert region["window_2"]["mean_rgb"] == pytest.approx([50, 100, 200], abs=2)
    assert region["window_1"]["red_over_blue"] == pytest.approx(4.0, abs=0.15)
    assert region["window_2"]["red_over_blue"] == pytest.approx(0.25, abs=0.02)
    assert region["luma_change"] == pytest.approx(
        region["window_2"]["mean_luma_0_255"] - region["window_1"]["mean_luma_0_255"], abs=0.02)
    assert result["source"]["frames"] == 10
    view = result["views"]["light_flow"]
    assert len(view["values_window_1"]) == len(view["values_window_2"]) == 10
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert names == ["clip_comparacao.json", "clip_comparacao_light_flow.mp4", "clip_comparacao_light_flow_quadros.png"]


@needs_ffmpeg
def test_a_second_file_can_have_its_own_rectangle_and_another_place_is_warned_about(tmp_path):
    first = _flat(tmp_path, "a", [(90, 90, 90)] * 8)
    second = _flat(tmp_path, "b", [(90, 90, 90)] * 5, scale=2, shift=4)  # shorter, larger, another place
    regions = tmp_path / "r.json"
    regions.write_text('{"regions": [{"name": "alvo", "rect": [20, 60, 10, 10], "rect_2": [70, 70, 10, 10]}]}', encoding="utf-8")
    done = _compare(first, tmp_path / "out", "--compare-video", second, "--regions", regions)
    assert done.returncode == 0, done.stdout + done.stderr
    result = done.payload
    assert result["source"]["frames"] == 5 and result["source"]["width"] == 160
    said = " ".join(result["warnings"])
    assert "durações diferentes" in said and "não parecem o mesmo enquadramento" in said
    assert result["framing_edge_correlation"] < 0.55


@needs_ffmpeg
@pytest.mark.parametrize("extra, regions, code", [
    (["--compare-start", "0"], '{"regions": [{"name": "a", "rect": [1, 1, 9, 9], "to_s": 1}]}', "invalid_regions"),
    (["--compare-start", "0"], '{"regions": [{"name": "a", "rect": [1, 1, 9, 9], "rect_2": [95, 1, 9, 9]}]}', "invalid_regions"),
    ([], '{"regions": [{"name": "a", "rect": [1, 1, 9, 9], "rect_2": [1, 1, 9, 9]}]}', "invalid_regions"),
    (["--compare-start", "-1"], None, "bad_video_start"),
    (["--compare-video", "WIDE"], None, "compare_aspect_mismatch"),
])
def test_a_comparison_refuses_what_it_cannot_do(tmp_path, extra, regions, code):
    video = _flat(tmp_path, "v", [(90, 90, 90)] * 6)
    wide = _flat(tmp_path, "w", [(90, 90, 90)] * 6, rows=64)
    if regions:
        (tmp_path / "r.json").write_text(regions, encoding="utf-8")
        extra = [*extra, "--regions", tmp_path / "r.json"]
    done = _compare(video, tmp_path / "out", *(wide if a == "WIDE" else a for a in extra))
    assert done.returncode == 1 and done.payload["error"]["code"] == code, done.stdout
    assert not (tmp_path / "out").exists()


@needs_ffmpeg
def test_compare_options_need_the_panel(tmp_path):
    video = _flat(tmp_path, "v", [(90, 90, 90)] * 6)
    done = run_cli(["--video", video, "--compare-start", "0", "--json"])
    assert done.returncode == 1 and done.payload["error"]["code"] == "unsupported_option", done.stdout


@needs_ffmpeg
def test_rect_2_moves_the_rectangle_on_the_second_side_only(tmp_path):
    frame = np.zeros((96, 160, 3), dtype=np.uint8)
    frame[:, :80], frame[:, 80:] = (180, 90, 45), (30, 60, 120)
    where = tmp_path / "v"
    where.mkdir()
    video = _encode(where, [frame] * 6)
    regions = tmp_path / "r.json"
    regions.write_text('{"regions": [{"name": "alvo", "rect": [10, 40, 20, 20], "rect_2": [70, 40, 20, 20]}]}', encoding="utf-8")
    done = _compare(video, tmp_path / "out", "--compare-start", "0", "--regions", regions)
    assert done.returncode == 0, done.stdout + done.stderr
    (region,) = done.payload["regions"]
    assert region["window_1"]["mean_rgb"] == pytest.approx([180, 90, 45], abs=2)
    assert region["window_2"]["mean_rgb"] == pytest.approx([30, 60, 120], abs=2)
