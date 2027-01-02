"""Items of issue 9: warnings and tools for comparing game captures. Synthetic pictures with known answers."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from via.analyzers.local_change import local_changes, structure_changes  # noqa: E402
from via.input_quality import dominant_color_pct  # noqa: E402

CLI = [sys.executable, "-B", str(ROOT / "scripts" / "analyze_visual_inference.py")]


def run(*args: str, ok: bool = True) -> str:
    out = subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=300)
    assert (out.returncode == 0) is ok, out.stdout[-2000:] + out.stderr[-2000:]
    return out.stdout


def landscape(seed: int = 3) -> np.ndarray:
    """Sky gradient over textured ground."""
    r = np.random.default_rng(seed)
    a = np.zeros((360, 640, 3), dtype=np.float32)
    a[:160] = np.linspace(150, 205, 160)[:, None, None] * np.array([0.75, 0.9, 1.15])
    blocks = np.repeat(np.repeat(r.uniform(40, 150, (50, 160)), 4, axis=0), 4, axis=1)
    a[160:] = blocks[..., None] * np.array([0.8, 1.0, 0.6])
    return np.clip(a, 0, 255).astype(np.uint8)


def save(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
    return path


def alert_ids(path: Path, *extra: str) -> set[str]:
    return {d["id"].split(":")[-1] for d in json.loads(run(path, "--summary", *extra))["diagnostics"]}


# -- a capture that is one colour -------------------------------------------------------------------


def test_one_color_capture_is_flagged_and_a_scene_is_not(tmp_path):
    flat = np.full((360, 640, 3), (32, 24, 48), dtype=np.uint8)
    flat[330:340, 200:440] = (230, 230, 230)  # a loading bar
    assert dominant_color_pct(flat) > 90
    assert "IMG-FLAT" in alert_ids(save(tmp_path / "loading.png", flat))
    assert dominant_color_pct(landscape()) < 40
    assert "IMG-FLAT" not in alert_ids(save(tmp_path / "scene.png", landscape()))


@pytest.mark.parametrize("level", [0.04, 0.08, 0.15, 0.3])
def test_a_dark_scene_is_not_one_color(tmp_path, level):
    """A night or a cave fits in a few levels of 255 and still holds a scene."""
    assert "IMG-FLAT" not in alert_ids(save(tmp_path / "dark.png", dimmed(level)))


def test_flat_art_declared_as_ui_is_not_flagged(tmp_path):
    flat = np.full((360, 640, 3), (240, 240, 240), dtype=np.uint8)
    flat[40:80, 40:300] = (20, 90, 200)
    assert "IMG-FLAT" not in alert_ids(save(tmp_path / "ui.png", flat), "--style", "ui")


# -- scenery that disappeared ------------------------------------------------------------------------


def test_missing_scenery_is_located():
    before = landscape()
    after = before.copy()
    after[200:340, 320:600] = (150, 165, 180)  # a chunk replaced by fog
    found = structure_changes(before, after)
    assert [f["what"] for f in found] == ["sumiu"]
    x, y, w, h = found[0]["box_pct"]
    assert 45 <= x <= 55 and 50 <= y <= 60 and 35 <= w <= 45 and 30 <= h <= 45
    assert [f["what"] for f in structure_changes(after, before)] == ["apareceu"]


@pytest.mark.parametrize("change", [
    lambda a: a.copy(),
    lambda a: np.clip(a * 0.6, 0, 255).astype(np.uint8),  # darker shader, same scenery
    lambda a: np.clip(a * 1.25, 0, 255).astype(np.uint8),  # brighter
    lambda a: np.clip(a * np.array([1.15, 1.0, 0.8]), 0, 255).astype(np.uint8),  # warmer
    lambda a: np.clip(a + np.random.default_rng(1).normal(0, 4, a.shape), 0, 255).astype(np.uint8),  # grain
])
def test_a_shader_change_is_not_missing_scenery(change):
    before = landscape()
    assert structure_changes(before, change(before)) == []


def test_compare_dirs_says_where_detail_disappeared(tmp_path):
    before = landscape()
    after = before.copy()
    after[220:330, 340:560] = (150, 165, 180)
    save(tmp_path / "a" / "cave.png", before)
    save(tmp_path / "b" / "cave.png", after)
    text = run("--compare-dirs", tmp_path / "a", tmp_path / "b", "--same-camera", "--out-dir", tmp_path / "out")
    assert "o detalhe sumiu em" in text
    assert local_changes(before, after)["structure"][0]["what"] == "sumiu"


# -- sunset, banding map, chosen zoom -----------------------------------------------------------------


def test_sunset_as_cool_as_the_reference_is_not_flagged(tmp_path):
    dusk = np.zeros((360, 640, 3), dtype=np.uint8)
    dusk[:] = (110, 105, 125)
    dusk[180:] = landscape()[180:] // 2
    warmer, colder = dusk.copy(), np.clip(dusk * np.array([0.6, 0.8, 1.35]), 0, 255).astype(np.uint8)
    ref = save(tmp_path / "ref.png", dusk)
    assert "SCN-SUNSET-COOL" in alert_ids(ref, "--scene", "sunset")

    def flagged(candidate):
        found = json.loads(run(ref, candidate, "--scene", "sunset", "--summary"))["diagnostics"]
        return sorted(d["id"] for d in found if d["id"].endswith("SCN-SUNSET-COOL"))

    assert flagged(save(tmp_path / "same.png", warmer)) == ["img1:SCN-SUNSET-COOL"]  # only the reference
    assert flagged(save(tmp_path / "cold.png", colder)) == ["img1:SCN-SUNSET-COOL", "img2:SCN-SUNSET-COOL"]


def test_banding_map_paints_the_stair_steps(tmp_path):
    ramp = np.repeat(np.linspace(40, 90, 640) // 6 * 6, 1)
    image = np.tile(ramp[None, :, None], (360, 1, 3)).astype(np.uint8)
    run(save(tmp_path / "ramp.png", image), "--maps", "banding", "--out-dir", tmp_path / "out")
    painted = np.asarray(Image.open(tmp_path / "out" / "01_ramp_banding.png").convert("RGB"))
    magenta = (painted[..., 0] == 255) & (painted[..., 1] == 0) & (painted[..., 2] == 200)
    assert magenta.mean() > 0.3


def test_zoom_at_magnifies_the_chosen_places(tmp_path):
    image = landscape()
    image[20:30, 600:610] = (255, 0, 0)
    path = save(tmp_path / "s.png", image)
    run(path, "--zoom-at", "94.5,7", "--zoom-at", "10,90", "--out-dir", tmp_path / "out")
    sheet = np.asarray(Image.open(tmp_path / "out" / "01_s_zoom_check.png").convert("RGB"))
    assert sheet.shape[1] == 2 * 480 + 4
    red = (sheet[..., 0] == 255) & (sheet[..., 1] == 0) & (sheet[..., 2] == 0)
    assert red[:, :484].sum() >= 800 and red[:, 484:].sum() == 0


@pytest.mark.parametrize("argv", [["--zoom-at", "50,50"], ["--zoom-at", "150,5", "--out-dir", "o"], ["--zoom-at", "abc", "--out-dir", "o"]])
def test_bad_zoom_requests_are_errors(tmp_path, argv):
    run(save(tmp_path / "s.png", landscape()), *argv, ok=False)


# -- frame time between runs -------------------------------------------------------------------------


def log(path: Path, base_ms: float, spike_every: int = 0, seed: int = 0, frames: int = 1200) -> Path:
    r = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows, t = ["fps,frametime,elapsed"], 0.0
    for i in range(frames):
        ms = base_ms + r.uniform(-0.4, 0.4) + (45.0 if spike_every and i % spike_every == spike_every - 1 else 0.0)
        t += ms
        rows.append(f"{1000 / ms:.2f},{ms:.3f},{int(t * 1e6)}")
    path.write_text("\n".join(rows) + "\n")
    return path


def test_frametimes_of_repeated_runs(tmp_path):
    for i in range(3):
        log(tmp_path / "a" / f"run{i}.csv", 20.0 + i * 0.1, seed=i)
        log(tmp_path / "b" / f"run{i}.csv", 16.0 + i * 0.1, spike_every=300, seed=10 + i)
    (tmp_path / "a" / "run0_summary.csv").write_text("average,1%\n50,45\n")
    data = json.loads(run("--fps-compare", tmp_path / "a", tmp_path / "b", "--json"))
    assert data["runs_before"] == 3 and data["runs_after"] == 3
    median = data["metrics"]["median_frametime_ms"]
    assert -4.2 < median["delta"] < -3.8 and median["state"] == "outside_runs"
    assert data["metrics"]["frametime_p95_ms"]["after"] < data["metrics"]["frametime_p95_ms"]["before"]
    assert data["metrics"]["stutters_per_min"]["before"] == 0 < data["metrics"]["stutters_per_min"]["after"]


def test_two_runs_a_side_are_not_enough_to_call_a_difference(tmp_path):
    for i in range(3):
        log(tmp_path / "a" / f"run{i}.csv", 20.0 + i * 0.1, seed=i)
        log(tmp_path / "b" / f"run{i}.csv", 16.0 + i * 0.1, seed=10 + i)
    three = json.loads(run("--fps-compare", tmp_path / "a", tmp_path / "b", "--json"))["metrics"]["median_frametime_ms"]
    assert three["state"] == "outside_runs" and three["luck_pct"] == 10.0  # 2 of the 20 ways to split six runs
    assert "por sorte em 10%" in run("--fps-compare", tmp_path / "a", tmp_path / "b")
    (tmp_path / "b" / "run2.csv").unlink()
    two = json.loads(run("--fps-compare", tmp_path / "a", tmp_path / "b", "--json"))["metrics"]["median_frametime_ms"]
    assert two["state"] == "few_runs" and two["luck_pct"] is None
    text = run("--fps-compare", tmp_path / "a", tmp_path / "b")
    assert "faça 3 ou mais" in text and "fora da faixa" not in text


def test_frametimes_inside_the_variation_and_single_runs_are_said(tmp_path):
    for i, ms in enumerate((16.0, 16.5, 17.0)):
        log(tmp_path / "a" / f"run{i}.csv", ms, seed=i)
        log(tmp_path / "b" / f"run{i}.csv", ms + 0.2, seed=20 + i)
    text = run("--fps-compare", tmp_path / "a", tmp_path / "b")
    assert "dentro da variação entre execuções" in text
    single = run("--fps-compare", tmp_path / "a" / "run0.csv", tmp_path / "b" / "run0.csv")
    assert "uma execução só" in single


def test_frametimes_join_the_image_comparison(tmp_path):
    save(tmp_path / "v1" / "cave.png", landscape())
    save(tmp_path / "v2" / "cave.png", landscape())
    one = log(tmp_path / "one.csv", 20.0)
    declared = tmp_path / "two.json"
    declared.write_text(json.dumps({"median_frametime_ms": 14.0, "gpu_p50_ms": 9.5}))
    text = run("--compare-dirs", tmp_path / "v1", tmp_path / "v2", "--fps-compare", one, declared, "--out-dir", tmp_path / "out")
    assert "## cave.png" in text or "## cave" in text
    assert "## Desempenho (frame time)" in text and "declarados em JSON" in text


@pytest.mark.parametrize("extra", [["--maps", "heatmap"], ["--video", "x.mp4"], ["--plan"]])
def test_fps_compare_refuses_what_it_would_ignore(tmp_path, extra):
    one = log(tmp_path / "one.csv", 20.0)
    run("--fps-compare", one, one, *extra, ok=False)


def test_fps_compare_refuses_a_bad_log(tmp_path):
    (tmp_path / "bad.csv").write_text("a,b\n1,2\n")
    run("--fps-compare", tmp_path / "bad.csv", tmp_path / "bad.csv", ok=False)


# -- capture conditions and the top of the report ----------------------------------------------------


def test_capture_conditions_of_two_folders(tmp_path):
    save(tmp_path / "a" / "s.png", landscape())
    save(tmp_path / "b" / "s.png", landscape())
    for name, shader, weather in (("a", "none", "rain"), ("b", "mine", "clear")):
        (tmp_path / f"{name}.json").write_text(json.dumps({"game": "g", "shader": shader, "weather": weather, "time_of_day": "noon"}))
    base = ["--compare-dirs", tmp_path / "a", tmp_path / "b", "--capture-meta", tmp_path / "a.json"]
    text = run(*base, "--capture-meta", tmp_path / "b.json")
    assert "weather: rain → clear" in text and "Mais de uma coisa mudou" in text
    run(*base, ok=False)


def test_report_starts_with_a_summary(tmp_path):
    out = tmp_path / "r.json"
    run(save(tmp_path / "s.png", landscape()), "--report", out, "--no-overlay")
    report = json.loads(out.read_text())
    assert list(report)[:3] == ["schema_version", "analysis_id", "summary"]
    summary = report["summary"]
    assert summary["data_status"] == "ok" and summary["key_measurements"]["img1"]
    assert sum(summary["measurements_by_reliability"].values()) == len(report["measurements"])
    run("--from-report", out, "--verify", "detail_loss")


# -- video segments and thumbnails ----------------------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def clip(path: Path, frames: list[np.ndarray], fps: int = 10) -> Path:
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360", "-r", str(fps), "-i", "-",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-qp", "0", str(path)]
    subprocess.run(command, input=b"".join(f.tobytes() for f in frames), check=True, timeout=120)
    return path


def dimmed(factor: float) -> np.ndarray:
    return np.clip(landscape() * factor, 0, 255).astype(np.uint8)


@needs_ffmpeg
def test_segments_give_median_and_range_per_scene(tmp_path):
    before = clip(tmp_path / "before.mp4", [landscape()] * 20 + [dimmed(0.5)] * 20)
    after = clip(tmp_path / "after.mp4", [dimmed(0.15)] * 20 + [dimmed(0.5)] * 20)
    spec = tmp_path / "scenes.json"
    spec.write_text(json.dumps({"day": {"before": [0.2, 0.8, 1.4], "after": [0.2, 0.8, 1.4]},
                                "cave": {"before": [2.2, 2.8, 3.4], "after": [2.2, 2.8, 3.4]}}))
    text = run("--compare-segments", spec, "--video", before, "--compare-video", after, "--out-dir", tmp_path / "out")
    day, cave = text.split("## day")[1].split("## cave")
    crushed = [line for line in day.splitlines() if line.startswith("| Preto total")][0]
    assert "faixas separadas" in crushed
    assert "faixas separadas" not in cave
    data = json.loads((tmp_path / "out" / "segments.json").read_text())
    assert data["scenes"]["day"]["before"]["frames"] == 3 and (tmp_path / "out" / "segments_frames.png").exists()


@needs_ffmpeg
def test_thumbnails_of_the_whole_video(tmp_path):
    video = clip(tmp_path / "v.mp4", [landscape()] * 30 + [dimmed(0.4)] * 30)
    out = tmp_path / "out"
    run("--video", video, "--scan", "--thumbnails", "--out-dir", out)
    sheet = Image.open(out / "v_varredura_miniaturas.png")
    assert sheet.width > 4 * 100 and sheet.height > 6 * 50
    run("--video", video, "--thumbnails", "--out-dir", out, ok=False)


@needs_ffmpeg
@pytest.mark.parametrize("spec", ['{"a": {"before": [1]}}', "[]", '{"a": {"before": [99], "after": [0]}}'])
def test_bad_segment_files_are_errors(tmp_path, spec):
    video = clip(tmp_path / "v.mp4", [landscape()] * 10)
    (tmp_path / "s.json").write_text(spec)
    run("--compare-segments", tmp_path / "s.json", "--video", video, "--out-dir", tmp_path / "out", ok=False)


# -- the answer file and the budget block ----------------------------------------------------------------


def test_answer_out_saves_what_was_printed(tmp_path):
    path = save(tmp_path / "s.png", landscape())
    out = tmp_path / "new" / "answer.json"
    printed = run(path, "--answer-out", out, "--report", tmp_path / "r.json", "--no-overlay")
    assert json.loads(out.read_text())["answer_contract"] == json.loads(printed)["answer_contract"]
    again = tmp_path / "again.json"
    run("--from-report", tmp_path / "r.json", "--answer-out", again)
    assert "answer_contract" in json.loads(again.read_text())


def test_budget_puts_gain_beside_what_changed(tmp_path):
    for folder, picture in (("ref", landscape()), ("repeat", landscape()), ("new", dimmed(0.15))):
        save(tmp_path / folder / "cave.png", picture)
    one, two = log(tmp_path / "one.csv", 20.0), log(tmp_path / "two.csv", 15.0, seed=1)
    text = run("--compare-dirs", tmp_path / "ref", tmp_path / "new", "--noise-dir", tmp_path / "repeat", "--fps-compare", one, two)
    block = text.split("## Orçamento")[1].split("## cave")[0]
    assert "-5" in block and "uma execução só" in block and "Preto total" in block
    assert "## Orçamento" not in run("--compare-dirs", tmp_path / "ref", tmp_path / "new", "--fps-compare", one, two)


# -- the simulated cuts of issue 1 ------------------------------------------------------------------------


def _resample(a: np.ndarray, scale: float) -> np.ndarray:
    image = Image.fromarray(a)
    small = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.BOX)
    return np.asarray(small.resize(image.size, Image.Resampling.BILINEAR))


def _sharpened(a: np.ndarray) -> np.ndarray:
    from PIL import ImageFilter

    return np.asarray(Image.fromarray(a).filter(ImageFilter.UnsharpMask(radius=2, percent=200, threshold=0)))


def _median(a: np.ndarray) -> np.ndarray:
    from PIL import ImageFilter

    return np.asarray(Image.fromarray(a).filter(ImageFilter.MedianFilter(5)))


CUTS = {
    "res77": lambda a: _resample(a, 0.77),
    "res50": lambda a: _resample(a, 0.5),
    "res50_sharpen": lambda a: _sharpened(_resample(a, 0.5)),
    "noise": lambda a: np.clip(a + np.random.default_rng(5).normal(0, 12, a.shape), 0, 255).astype(np.uint8),
    "denoise": _median,
    "brighter": lambda a: np.clip(a * 1.1, 0, 255).astype(np.uint8),
    "bits5": lambda a: (a // 8 * 8).astype(np.uint8),
    "area_blur": lambda a: np.where((np.arange(640)[None, :, None] >= 320), _resample(a, 0.25), a).astype(np.uint8),
    "lifted_shadows": lambda a: np.clip(40 + a * (215 / 255), 0, 255).astype(np.uint8),
}
# What each cut must move: (measurement, direction). Measured against the untouched picture.
EXPECTED = {
    "res77": [("sharpness.blur_score", "up")],
    "res50": [("sharpness.blur_score", "up"), ("fidelity.psnr_db", "down")],
    "res50_sharpen": [("fidelity.psnr_db", "down")],
    "noise": [("fidelity.psnr_db", "down")],
    "denoise": [("fidelity.psnr_db", "down")],
    "brighter": [("tone.median_delta", "up")],
    "bits5": [("fidelity.psnr_db", "down")],
    "area_blur": [("fidelity.psnr_db", "down")],
    "lifted_shadows": [("tone.median_delta", "up")],
}


def scene_with_detail() -> np.ndarray:
    r = np.random.default_rng(9)
    a = landscape().astype(np.int16)
    a[160:] += r.integers(-18, 18, (200, 640, 1))
    return np.clip(a, 0, 255).astype(np.uint8)


def measure(tmp_path: Path, name: str, candidate: np.ndarray) -> tuple[dict, str, set[str]]:
    a = save(tmp_path / "ref.png", scene_with_detail())
    b = save(tmp_path / f"{name}.png", candidate)
    report = tmp_path / f"{name}.json"
    run(a, b, "--analyzers", "all,tone,chroma", "--report", report, "--no-overlay")
    data = json.loads(report.read_text())
    values = {}
    for m in data["measurements"]:
        owner, _, key = m["id"].partition(":")
        if isinstance(m["value"], (int, float)):
            values[(owner, key)] = m["value"]
    alerts = {d["id"] for d in data["diagnostics"] if d["id"].startswith(("img2:", "FID"))}
    return values, data["comparisons"][0]["comparability"]["verdict"], alerts


@pytest.mark.parametrize("name", CUTS)
def test_each_simulated_cut_is_noticed(tmp_path, name):
    values, verdict, _ = measure(tmp_path, name, CUTS[name](scene_with_detail()))
    assert verdict in ("comparable", "not_pixel_comparable"), verdict
    for key, direction in EXPECTED[name]:
        if key == "fidelity.psnr_db":
            found = [v for (_, k), v in values.items() if k == key]
            assert found and found[0] < 40, (key, found)
        elif key == "tone.median_delta":
            found = [v for (_, k), v in values.items() if k == key]
            assert found and found[0] > 0, (key, found)
        else:
            assert values[("img2", key)] > values[("img1", key)], (key, values[("img1", key)], values[("img2", key)])


def test_identical_control_raises_nothing_about_the_pair(tmp_path):
    values, verdict, alerts = measure(tmp_path, "same", scene_with_detail())
    assert verdict == "comparable"
    assert not [a for a in alerts if a.startswith("FID")]
    assert all(v == 0 for (_, k), v in values.items() if k == "tone.median_delta")
