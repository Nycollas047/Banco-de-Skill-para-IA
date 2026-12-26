"""Regressions for repository issue 1: readings that led to wrong answers (synthetic material only)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli

ANALYZERS = "all,edge,frequency,tone"


def _scene() -> Image.Image:
    return make_rich_scene(480, 270, 3).convert("RGB")


@pytest.fixture(scope="module")
def files(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("issue1")
    scene = _scene()
    dimmed = ImageEnhance.Brightness(scene).enhance(0.8)  # leaves headroom for a gain without clipping
    images = {
        "ref": dimmed,
        "same": dimmed,
        "brighter": ImageEnhance.Brightness(dimmed).enhance(1.1),
        "soft": dimmed.filter(ImageFilter.GaussianBlur(1.2)),
        "noise": Image.fromarray(np.random.default_rng(5).integers(0, 255, (270, 480, 3), np.uint8)),
    }
    for name, image in images.items():
        image.save(root / f"{name}.png")
    ramp = np.tile(np.repeat(np.arange(40, 200, 8), 24)[:480], (270, 1)).astype(np.uint8)
    Image.fromarray(np.dstack([ramp] * 3)).save(root / "steps.png")
    return {name: root / f"{name}.png" for name in [*images, "steps"]}


def _claims(files, candidate: str, claims: str) -> tuple[dict, list]:
    run = run_cli([files["ref"], files[candidate], "--analyzers", ANALYZERS, "--verify", claims])
    assert run.returncode == 0, run.stdout
    return {c["claim"]: c for c in run.payload["claims"]}, run.payload["diagnostics_audit"]


def test_brightness_gain_is_not_reported_as_a_change_of_detail(files):
    claim = _claims(files, "brighter", "detail_loss")[0]["detail_loss"]
    assert claim["direction"] == {"img2": "none"}
    assert "no measured change" in claim["allowed_conclusion"]
    assert not any(e["id"].endswith("high_power_ratio") for e in claim["evidence"])


def test_detail_loss_states_direction_cites_added_edges_and_both_causes(files):
    claim = _claims(files, "soft", "detail_loss")[0]["detail_loss"]
    assert claim["direction"] == {"img2": "less"}
    assert "less fine detail" in claim["allowed_conclusion"]
    assert "img2:edge.added_pct" in {e["id"] for e in claim["evidence"]}
    assert any("noise reduction" in c for c in claim["caveats"])


def test_identical_images_are_not_described_as_changed(files):
    claim = _claims(files, "same", "lighting_change")[0]["lighting_change"]
    assert "No change" in claim["allowed_conclusion"] and "do not describe one" in claim["allowed_conclusion"]
    changed = _claims(files, "brighter", "lighting_change")[0]["lighting_change"]
    assert "moved" in changed["allowed_conclusion"]


def test_alerts_of_the_reference_are_marked_in_the_candidate(files):
    run = run_cli([files["ref"], files["same"], "--analyzers", ANALYZERS, "--answer"])
    assert run.returncode == 0, run.stdout
    lines = run.payload["answer_contract"]["unconfirmed"]
    second = [line for line in lines if line.startswith("img2:")]
    assert second and all("reference raises the same alert" in line for line in second)
    assert not any("reference raises" in line for line in lines if line.startswith("img1:"))


@pytest.mark.parametrize("flag", ["--fps-csv", "--video", "--regions"])
def test_repeating_a_one_file_option_is_an_error(tmp_path, flag):
    run = run_cli([flag, tmp_path / "a", flag, tmp_path / "b", "--json"])
    assert run.returncode != 0
    assert "more than once" in run.stdout


def test_before_after_omits_figures_of_pairs_that_do_not_match(tmp_path, files):
    out = tmp_path / "out"
    run = run_cli([files["ref"], files["noise"], "--out-dir", out, "--maps", "before_after", "--json"])
    assert run.returncode == 0, run.stdout
    assert run.payload["results"][1]["pixel_diff_vs_ref"]["comparability"]["verdict"] == "not_matched"
    # The footer is pixels: compare it with the footer of a matching pair, which carries the figures.
    good = tmp_path / "good"
    assert run_cli([files["ref"], files["same"], "--out-dir", good, "--maps", "before_after", "--json"]).returncode == 0
    refused, shown = (np.asarray(Image.open(next(d.glob("*before_after*"))).convert("L"))[-30:] for d in (out, good))
    assert refused.shape == shown.shape and not np.array_equal(refused, shown)


def test_answer_reports_crushed_blacks_and_the_cropped_scope(tmp_path):
    dark = (np.asarray(_scene()).astype(int) - 90).clip(0, 255).astype(np.uint8)
    Image.fromarray(dark).save(tmp_path / "dark.png")
    run = run_cli([tmp_path / "dark.png", "--crop", "10,0,20,0", "--answer"])
    assert run.returncode == 0, run.stdout
    facts = {f["id"]: f for f in run.payload["facts"]}
    assert "img1:photometric.crushed_blacks_pct" in facts
    region = facts["img1:photometric.crushed_blacks_pct"]["scope"]["region"]
    assert "top 10" in region and "bottom 20" in region and region != "full frame"


def test_banding_area_is_in_the_report_even_without_an_alert(tmp_path, files):
    report = tmp_path / "r.json"
    assert run_cli([files["ref"], "--analyzers", "color", "--report", report, "--json"]).returncode == 0
    assert "img1:color.banding_region_pct" in report.read_text(encoding="utf-8")


def test_declared_lossy_source_lowers_banding_and_marks_the_input(files):
    args = [files["steps"], "--analyzers", "color", "--style", "photo", "--json"]
    lossless = run_cli(args).payload["results"][0]
    declared = run_cli([*args, "--source-lossy"]).payload["results"][0]
    severity = lambda result: next(
        d["severity"] for d in result["diagnostics"]["probable_diagnoses"] if d["id"] == "COL-BANDING"
    )
    assert (severity(lossless), severity(declared)) == ("P1", "P2")
    assert declared["input_quality"]["lossy_compression"] is True
    assert lossless["input_quality"]["lossy_compression"] is False
    assert any("--source-lossy" in text for text in declared["input_quality"]["limitations"])


def test_jpeg_input_gets_the_same_lowered_banding(tmp_path, files):
    buffer = io.BytesIO()
    Image.open(files["steps"]).save(buffer, "JPEG", quality=95)
    (tmp_path / "steps.jpg").write_bytes(buffer.getvalue())
    result = run_cli([tmp_path / "steps.jpg", "--analyzers", "color", "--style", "photo", "--json"]).payload["results"][0]
    found = [d for d in result["diagnostics"]["probable_diagnoses"] if d["id"] == "COL-BANDING"]
    assert found and all(d["severity"] == "P2" for d in found)


def test_source_lossy_is_refused_where_it_would_be_ignored(tmp_path):
    for args in (["--frames", tmp_path], ["--video", tmp_path / "v.mp4"], ["--from-report", tmp_path / "r.json", "--answer"]):
        run = run_cli([*args, "--source-lossy", "--json"])
        assert run.returncode != 0, args
