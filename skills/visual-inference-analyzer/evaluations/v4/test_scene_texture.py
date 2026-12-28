"""Phase 5.5: SceneLang scenes checked against the generated picture, and repeatable textures."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from fixtures.test_helpers import run_cli

pytest.importorskip("yaml")

needs_scipy = pytest.mark.skipif(importlib.util.find_spec("scipy") is None, reason="scipy not installed")
SKILL = Path(__file__).resolve().parents[2]
VENDOR = SKILL / "scripts" / "vendor"

SCENE = """
scene: "Cristal na caverna"
version: 1
canvas: {shape: rect, ratio: "16:9"}
style: "pintura digital"
intent: {focal: crystal}
entities:
  - {id: rock, kind: terrain, label: "a rocha", desc: "rocha escura", plane: background, box: [0.0, 0.0, 1.0, 1.0]}
  - {id: hero, kind: character, label: "a heroína", desc: "heroína de capa", plane: midground, box: [0.55, 0.3, 0.2, 0.6]}
  - {id: crystal, kind: prop, label: "o cristal", desc: "cristal turquesa", plane: foreground, box: [0.15, 0.3, 0.2, 0.3], brightness: max, saturation: max}
asserts:
  - left_of(crystal, hero)
"""
BOXES = {"rock": [0, 0, 1, 1], "hero": [0.55, 0.3, 0.2, 0.6], "crystal": [0.15, 0.3, 0.2, 0.3]}
W, H = 640, 360


def _picture(path, crystal=(40, 250, 230), hero=(90, 70, 60), boxes=BOXES):
    image = Image.new("RGB", (W, H), (35, 38, 50))
    draw = ImageDraw.Draw(image)
    for name, color in (("hero", hero), ("crystal", crystal)):
        x, y, w, h = boxes[name]
        draw.rectangle([x * W, y * H, (x + w) * W - 1, (y + h) * H - 1], fill=color)
    image.save(path)
    return path


@pytest.fixture
def scene(tmp_path):
    path = tmp_path / "cena.yaml"
    path.write_text(SCENE, encoding="utf-8")
    return path


def _boxes(tmp_path, boxes, name="caixas.json"):
    path = tmp_path / name
    path.write_text(json.dumps(boxes), encoding="utf-8")
    return path


def _json(*args):
    result = run_cli([*[str(a) for a in args], "--json"])
    return result.returncode, json.loads(result.stdout)


def _status(payload):
    return {c["check"]: c["status"] for c in payload["checks"]}


def test_the_copy_of_scenelang_is_exactly_the_recorded_one():
    record = json.loads((VENDOR / "VENDORED.json").read_text(encoding="utf-8"))
    present = {p.relative_to(VENDOR).as_posix() for p in (VENDOR / "scenelang").rglob("*.py")}
    assert present == set(record["files"])
    for name, digest in record["files"].items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == digest, f"{name} was edited by hand"
    assert "MIT" in (VENDOR / "SCENELANG_LICENSE").read_text(encoding="utf-8")


def test_the_package_stays_within_the_limits_of_claude_ai():
    import runpy

    files = runpy.run_path(str(SKILL / "tools" / "package_skill.py"))["packaged_files"]()
    assert len(files) <= 200, f"{len(files)} files; a saved skill holds at most 200"
    assert not [p.name for p in files if p.suffix in (".zip", ".skill")], "a saved skill cannot hold an archive"
    assert SKILL / "scripts" / "via" / "cli.py" in files
    front = (SKILL / "SKILL.md").read_text(encoding="utf-8").split("---")[1]
    assert len(" ".join(front.split("description: >-")[1].split())) <= 1024


def test_a_scene_alone_gives_the_prompt_the_guide_and_the_box_request(scene, tmp_path):
    out = tmp_path / "plano"
    code, payload = _json("--scenelang", scene, "--out-dir", out)
    assert code == 0 and payload["mode"] == "scene_plan"
    assert "cristal turquesa" in payload["prompt"] and all(c["ok"] for c in payload["layout_checks"])
    # guia.png needs an SVG converter; without one the run says so instead
    guide = [] if any("guia.png não foi desenhado" in w for w in payload["warnings"]) else ["guia.png"]
    for name in ("prompt.txt", *guide, "pedido_caixas.txt", "cena_plano.json"):
        assert (out / name).is_file(), name


@needs_scipy
def test_a_picture_that_follows_the_scene_passes(scene, tmp_path):
    picture = _picture(tmp_path / "boa.png")
    code, payload = _json("--scenelang", scene, picture, "--boxes", _boxes(tmp_path, BOXES))
    assert code == 0
    status = _status(payload)
    assert status["brightness_max(crystal)"] == status["saturation_max(crystal)"] == "measured_pass"
    assert status["left_of(crystal, hero)"] == "measured_pass"
    assert not payload["corrections"]


@needs_scipy
def test_failures_become_corrections_and_the_next_round_says_what_changed(scene, tmp_path):
    boxes = _boxes(tmp_path, BOXES)
    weak = _picture(tmp_path / "fraca.png", crystal=(60, 80, 90), hero=(255, 230, 40))
    out = tmp_path / "r1"
    code, first = _json("--scenelang", scene, weak, "--boxes", boxes, "--out-dir", out)
    assert code == 0
    assert _status(first)["brightness_max(crystal)"] == "measured_fail"
    assert "mais brilhante" in first["next_prompt"] and (out / "fraca_marcacao.png").is_file()
    assert (out / "cena.next.yaml").is_file()

    good = _picture(tmp_path / "boa.png")
    code, second = _json("--scenelang", scene, good, "--boxes", boxes, "--previous-round", out / "cena_relatorio.json")
    assert "brightness_max(crystal)" in second["since_previous_round"]["fixed"]
    assert not second["since_previous_round"]["broke"]


@needs_scipy
def test_measures_come_from_where_the_element_was_found(scene, tmp_path):
    moved = dict(BOXES, crystal=[0.75, 0.05, 0.2, 0.3])
    picture = _picture(tmp_path / "trocada.png", boxes=moved)
    code, payload = _json("--scenelang", scene, picture, "--boxes", _boxes(tmp_path, moved))
    element = next(e for e in payload["elements"] if e["id"] == "crystal")
    assert element["found_box"] == moved["crystal"] and element["asked_box"] == BOXES["crystal"]
    assert element["measures"]["mean_rgb"][1] > 200, "measured the requested place instead of the found one"
    assert _status(payload)["left_of(crystal, hero)"] == "measured_fail"


@needs_scipy
def test_an_element_reported_absent_fails_and_is_asked_for(scene, tmp_path):
    absent = _boxes(tmp_path, dict(BOXES, crystal=None), "sem.json")
    out = tmp_path / "r1"
    code, first = _json("--scenelang", scene, _picture(tmp_path / "boa.png"), "--boxes", absent, "--out-dir", out)
    assert code == 0 and _status(first)["presente(crystal)"] == "measured_fail"
    assert first["corrections"][0].startswith("Inclua o cristal")
    assert "Inclua o cristal" in first["next_prompt"]

    code, second = _json("--scenelang", scene, _picture(tmp_path / "boa2.png"), "--boxes", _boxes(tmp_path, BOXES),
                         "--previous-round", out / "cena_relatorio.json")
    assert "presente(crystal)" in second["since_previous_round"]["fixed"]
    assert "presente(hero)" not in _status(second), "presence is only listed when it was ever missing"


@needs_scipy
def test_without_boxes_nothing_is_declared_met(scene, tmp_path):
    code, payload = _json("--scenelang", scene, _picture(tmp_path / "boa.png"))
    assert code == 0
    assert set(_status(payload).values()) == {"not_verifiable"}


@needs_scipy
@pytest.mark.parametrize("boxes, code_name", [
    ({"dragon": [0, 0, 1, 1]}, "bad_boxes"),
    ({"crystal": [0.9, 0.3, 0.5, 0.2]}, "bad_boxes"),
    ([1, 2], "bad_boxes"),
])
def test_wrong_boxes_are_refused(scene, tmp_path, boxes, code_name):
    code, payload = _json("--scenelang", scene, _picture(tmp_path / "boa.png"), "--boxes", _boxes(tmp_path, boxes))
    assert code == 1 and payload["error"]["code"] == code_name


def test_without_an_svg_converter_the_guide_is_skipped_with_a_warning(scene, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from via.bridge import loader, scene as bridge

    monkeypatch.setattr(loader.scenelang("render"), "svg_to_png", lambda *_: False)
    result = bridge.run(SimpleNamespace(images=[], boxes=None, previous_round=None, scenelang=scene,
                                        out_dir=tmp_path / "out", overwrite=False))
    assert (tmp_path / "out" / "prompt.txt").is_file() and not (tmp_path / "out" / "guia.png").exists()
    assert any("guia.png não foi desenhado" in w for w in result["warnings"])


def test_an_invalid_scene_reports_every_error(tmp_path):
    path = tmp_path / "ruim.yaml"
    path.write_text("scene: x\nversion: 1\nentities: []\n", encoding="utf-8")
    code, payload = _json("--scenelang", path)
    assert code == 1 and payload["error"]["code"] == "invalid_scene" and len(payload["error"]["details"]["errors"]) >= 2


@pytest.mark.parametrize("extra", [["--texture"], ["--boxes", "x.json", "--summary"], ["--analyzers", "tone"]])
def test_options_that_would_be_ignored_are_refused(scene, extra):
    code, payload = _json("--scenelang", scene, *extra)
    assert code == 1 and payload["error"]["code"] == "unsupported_option"


def test_outputs_never_replace_an_input(scene, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    inside = out / "prompt.txt"
    inside.write_text(SCENE, encoding="utf-8")
    code, payload = _json("--scenelang", inside, "--out-dir", out, "--overwrite")
    assert code == 1 and inside.read_text(encoding="utf-8") == SCENE


def test_scene_draft_reads_colors_and_keeps_only_shared_mood_words(tmp_path):
    picture = _picture(tmp_path / "ref.png")
    code, shared = _json("--scene-draft", picture, "--mood", "melancolico")
    assert code == 0 and "mood: {name: melancholic" in shared["draft_yaml"] and "#232632" in shared["draft_yaml"]
    code, other = _json("--scene-draft", picture, "--mood", "sombrio")
    assert "atmosphere" not in other["draft_yaml"] and any("não existe" in line for line in other["summary_pt"])


# ---- textures -------------------------------------------------------------------------------------------------
SIZE = 256


def _noise(height, width, sigma, seed):
    """Filtered noise that wraps around by construction (it is periodic)."""
    rng = np.random.default_rng(seed)
    fy, fx = np.fft.fftfreq(height)[:, None], np.fft.fftfreq(width)[None, :]
    spectrum = np.fft.fft2(rng.standard_normal((height, width))) * np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    out = np.real(np.fft.ifft2(spectrum))
    return (out - out.mean()) / out.std()


def _surface(values):
    return np.clip(np.stack([110 + 25 * values, 100 + 25 * values, 80 + 25 * values], axis=-1), 0, 255).astype(np.uint8)


def _measure(rgb):
    from via.analyzers.texture import measure_texture

    return measure_texture(rgb)


@pytest.mark.parametrize("sigma", [1.0, 3.0, 8.0])
@pytest.mark.parametrize("seed", [1, 2])
def test_a_periodic_surface_has_no_seam_and_a_cut_out_one_does(sigma, seed):
    good = _measure(_surface(_noise(SIZE, SIZE, sigma, seed)))
    bad = _measure(_surface(_noise(900, 900, sigma, seed)[100 : 100 + SIZE, 300 : 300 + SIZE]))
    for side in ("seam_left_right", "seam_top_bottom"):
        assert good[side]["status"] == "no_sign", good[side]
        assert bad[side]["status"] == "visible", bad[side]


def test_a_mortar_line_on_the_border_is_not_a_seam():
    y, x = np.mgrid[0:512, 0:512]
    offset = ((y // 64) % 2) * 64
    wall = np.where(((x + offset) % 128 < 6) | (y % 64 < 6), 180, 110) + _noise(512, 512, 1, 3) * 6
    report = _measure(np.clip(np.stack([wall] * 3, axis=-1), 0, 255).astype(np.uint8))
    assert report["seam_left_right"]["status"] == report["seam_top_bottom"]["status"] == "no_sign"


def test_a_seam_on_part_of_one_edge_is_still_found():
    values = _noise(SIZE, SIZE, 4, 5)
    values[SIZE // 2 :, :8] += 2.5
    assert _measure(_surface(values))["seam_left_right"]["status"] == "visible"


def test_painted_shadow_frame_and_landmark_are_reported_each_on_its_own():
    base = _noise(SIZE, SIZE, 2, 7) * 0.5
    flat = _measure(_surface(base))
    assert (flat["brightness"]["status"], flat["frame"]["status"], flat["spots"]["status"]) == ("even", "no_sign", "no_sign")

    shaded = _measure(_surface(base + np.linspace(-1.6, 1.6, SIZE)[None, :]))
    assert shaded["brightness"]["status"] == "uneven" and shaded["brightness"]["left_to_right"] > 40

    framed = _surface(base)
    framed[:6], framed[-6:], framed[:, :6], framed[:, -6:] = 20, 20, 20, 20
    assert _measure(framed)["frame"]["status"] == "frame"

    spotted = _surface(base)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    spotted[(yy - 130) ** 2 + (xx - 100) ** 2 < 15**2] = (230, 120, 40)
    report = _measure(spotted)["spots"]
    assert report["status"] == "landmark"
    x, y, w, h = report["boxes"][0]
    assert abs((x + w / 2) * SIZE - 100) < 12 and abs((y + h / 2) * SIZE - 130) < 12


@pytest.mark.parametrize("radius", [14, 22, 30])
@pytest.mark.parametrize("centre", [(256, 256), (200, 260), (97, 401), (10, 500)])
def test_a_spot_is_found_wherever_it_falls_on_the_grid(radius, centre):
    spotted = _surface(_noise(512, 512, 4, 11) * 0.5)
    yy, xx = np.mgrid[0:512, 0:512]
    cx, cy = centre
    # distances wrap, as the surface does: a spot on the border is still one spot
    spotted[((yy - cy + 256) % 512 - 256) ** 2 + ((xx - cx + 256) % 512 - 256) ** 2 < radius**2] = (200, 120, 40)
    report = _measure(spotted)["spots"]
    assert report["status"] == "landmark", report
    assert any(x <= cx / 512 <= x + w and y <= cy / 512 <= y + h for x, y, w, h in report["boxes"]), report["boxes"]
    assert report["odd_areas"] == 1 and all(w < 0.2 and h < 0.2 for _, _, w, h in report["boxes"]), report["boxes"]


@pytest.mark.parametrize("sigma, seed", [(1, 1), (2, 2), (4, 3), (6, 4)])
def test_an_even_surface_has_no_landmark(sigma, seed):
    assert _measure(_surface(_noise(512, 512, sigma, seed)))["spots"]["status"] == "no_sign"


def test_texture_flow_request_check_and_next_prompt(tmp_path):
    request = tmp_path / "pedido.yaml"
    request.write_text(
        'desc: parede de pedra antiga\nmaterial: {base: stone, finish: rough}\ncolors: ["#6b6b60"]\nsize: 256x256\n', encoding="utf-8"
    )
    code, asked = _json("--texture-request", request)
    assert code == 0 and "pedra áspera" in asked["prompt"] and "256x256" in asked["prompt"]

    picture = tmp_path / "gerada.png"
    Image.fromarray(_surface(_noise(SIZE, SIZE, 3, 1) * 0.5 + np.linspace(-1.6, 1.6, SIZE)[None, :])).save(picture)
    out = tmp_path / "out"
    code, payload = _json("--texture", picture, "--texture-request", request, "--out-dir", out)
    assert code == 0
    entry = payload["textures"][0]
    assert entry["seam_left_right"]["status"] == "visible" and entry["brightness"]["status"] == "uneven"
    assert "borda direita continua" in payload["next_prompt"] and "near_requested_colors_pct" in entry
    with Image.open(out / "gerada_mosaico.png") as mosaic:
        assert mosaic.size == (3 * SIZE, 3 * SIZE)
    assert (out / "gerada_mosaico_marcado.png").is_file() and (out / "textura_relatorio.json").is_file()


@pytest.mark.parametrize("text", [
    "material: {base: stone}\n",
    "desc: x\ncolour: red\n",
    "desc: x\nmaterial: {base: cheese}\n",
    "desc: x\ncolors: [banana]\n",
    "desc: x\nsize: big\n",
    "desc: x\nrepeat: diagonal\n",
])
def test_wrong_texture_requests_are_refused(tmp_path, text):
    request = tmp_path / "pedido.yaml"
    request.write_text(text, encoding="utf-8")
    code, payload = _json("--texture-request", request)
    assert code == 1 and payload["error"]["code"] == "bad_texture_request", payload


def test_texture_needs_something_to_look_at():
    code, payload = _json("--texture")
    assert code == 1 and payload["error"]["code"] == "missing_input"


@needs_scipy
def test_transparency_reaches_the_pixel_verifiers_and_large_pictures_are_measured_on_a_copy(scene, tmp_path):
    pixel = SCENE.replace('ratio: "16:9"}', 'ratio: "16:9", pixel_grid: 64}')
    scene.write_text(pixel + "verify:\n  - margin(1)\n", encoding="utf-8")
    sprite = Image.new("RGBA", (64, 36), (0, 0, 0, 0))
    ImageDraw.Draw(sprite).rectangle([20, 10, 40, 30], fill=(40, 250, 230, 255))
    sprite.save(tmp_path / "sprite.png")
    code, payload = _json("--scenelang", scene, tmp_path / "sprite.png")
    assert code == 0 and _status(payload)["margin(1)"] == "measured_pass"

    large = _picture(tmp_path / "boa.png")
    Image.open(large).resize((3200, 1800)).save(tmp_path / "grande.png")
    scene.write_text(SCENE, encoding="utf-8")
    code, payload = _json("--scenelang", scene, tmp_path / "grande.png", "--boxes", _boxes(tmp_path, BOXES))
    assert code == 0 and any("1600x900" in w for w in payload["warnings"])
    assert _status(payload)["brightness_max(crystal)"] == "measured_pass"
