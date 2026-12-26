"""Stage 6: claim verification and evidence reports for sequences and audio (synthetic material only)."""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.evidence_verifier import CLAIMS, audit_diagnostics, verify

STATUSES = {"evidence_available", "blocked", "insufficient_evidence", "not_verifiable"}


def _claims(run) -> dict[str, dict]:
    assert run.returncode == 0, run.stdout
    return {c["claim"]: c for c in run.payload["claims"]}


@pytest.fixture(scope="module")
def pair(tmp_path_factory) -> tuple[Path, Path]:
    root = tmp_path_factory.mktemp("pair")
    scene = make_rich_scene(480, 270, 3).convert("RGB")
    scene.save(root / "a.png")
    scene.filter(ImageFilter.GaussianBlur(1.2)).save(root / "b.png")
    return root / "a.png", root / "b.png"


def _wav(path: Path, samples: np.ndarray, rate: int = 48000) -> Path:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _frames(root: Path, offsets: list[int], flash_every: int = 0) -> Path:
    scene = np.asarray(make_rich_scene(480, 312, 3).convert("RGB"))
    root.mkdir()
    for index, dx in enumerate(offsets):
        frame = scene[60:252, 40 + dx : 360 + dx].copy()
        if flash_every and index % flash_every == 0:
            frame[40:80, 40:80] = 255
        Image.fromarray(frame).save(root / f"f{index:03d}.png")
    return root


# -- honesty cases ----------------------------------------------------------------------------------


def test_every_claim_without_any_input_is_refused():
    result = verify(None, list(CLAIMS))
    assert result["available_evidence"] == []
    for claim in result["claims"]:
        assert claim["status"] in {"insufficient_evidence", "not_verifiable"}, claim["claim"]
        assert claim["evidence"] == []


def test_ghosting_on_a_single_image_needs_a_sequence(pair):
    claim = _claims(run_cli([pair[0], "--verify", "ghosting"]))["ghosting"]
    assert claim["status"] == "insufficient_evidence"
    assert claim["missing_evidence"] == ["frame_sequence"]
    assert claim["allowed_conclusion"] == "Ghosting cannot be verified."


def test_ghosting_is_never_confirmed_even_with_a_sequence(tmp_path):
    folder = _frames(tmp_path / "seq", [0, 4, 8, 12, 16])
    claim = _claims(run_cli(["--frames", folder, "--motion", "--verify", "ghosting"]))["ghosting"]
    # A plain pan uncovers no background behind a moving object, so the trail test cannot run.
    assert claim["status"] == "blocked" and claim["verdict_allowed"] is False
    assert claim["allowed_conclusion"] == "Ghosting cannot be verified from this window."


@pytest.mark.parametrize("name", ["physical_temperature", "shader_cost", "upscaler", "medical_diagnosis", "quality_better"])
def test_claims_without_an_instrument_are_not_verifiable(pair, name):
    claim = _claims(run_cli([*pair, "--verify", name]))[name]
    assert claim["status"] == "not_verifiable"
    assert claim["evidence"] == []


def test_frame_rate_needs_a_frametime_log_not_a_video(tmp_path):
    folder = _frames(tmp_path / "seq", [0, 4, 8, 12])
    stamps = tmp_path / "t.csv"
    stamps.write_text("timestamp_ms\n0\n16.7\n33.4\n50.1\n", encoding="utf-8")
    claim = _claims(run_cli(["--frames", folder, "--motion", "--timestamps", stamps, "--verify", "frame_rate"]))["frame_rate"]
    assert claim["status"] == "insufficient_evidence"
    assert claim["missing_evidence"] == ["frametime_log"]


def test_hdr_brightness_is_blocked_on_an_sdr_image(pair):
    claim = _claims(run_cli([pair[0], "--check-hdr", "--verify", "hdr_brightness"]))["hdr_brightness"]
    assert claim["status"] == "blocked"


def test_different_scenes_block_detail_loss(tmp_path, pair):
    other = tmp_path / "other.png"
    Image.fromarray(np.random.default_rng(5).integers(0, 255, (270, 480, 3), np.uint8)).save(other)
    claims = _claims(run_cli([pair[0], other, "--analyzers", "all,edge,frequency", "--verify", "detail_loss,pixel_difference"]))
    assert {c["status"] for c in claims.values()} == {"blocked"}


# -- evidence that is allowed -----------------------------------------------------------------------


def test_blurred_copy_yields_bounded_evidence_with_ids(pair):
    run = run_cli([*pair, "--analyzers", "all,edge,frequency", "--verify", "detail_loss"])
    claim = _claims(run)["detail_loss"]
    assert claim["status"] == "evidence_available"
    ids = {e["id"] for e in claim["evidence"]}
    assert {"img2:edge.retained_pct", "img1:frequency.high_share_pct", "img2:frequency.high_share_pct"} <= ids
    assert "check the maps" in claim["allowed_conclusion"]


def test_disagreeing_signals_are_reported():
    def metric(identifier, value):
        return {"id": identifier, "value": value, "reliability": {"level": "normal", "reasons": []}}

    report = {
        "input": [{"id": "img1"}, {"id": "img2"}],
        "comparisons": [{"candidate": "img2", "comparability": {"verdict": "comparable"}}],
        "measurements": [
            metric("img1:frequency.high_share_pct", 10.0), metric("img2:frequency.high_share_pct", 14.0),
            metric("img2:edge.retained_pct", 60.0),
        ],
        "diagnostics": [],
    }
    claim = verify(report, ["detail_loss"])["claims"][0]
    assert "disagree" in claim["allowed_conclusion"]
    assert any(c.startswith("Signals disagree") for c in claim["caveats"])


def test_diagnosis_without_usable_evidence_is_not_left_standing():
    report = {
        "input": [{"id": "img1"}],
        "comparisons": [],
        "measurements": [{"id": "img1:x", "value": 1, "reliability": {"level": "insufficient", "reasons": []}}],
        "diagnostics": [{"id": "img1:A", "evidence": []}, {"id": "img1:B", "evidence": ["img1:x"]}],
    }
    assert [a["status"] for a in audit_diagnostics(report)] == ["unsupported", "blocked"]


def test_sequence_report_and_flicker_while_still(tmp_path):
    folder = _frames(tmp_path / "seq", [0] * 8, flash_every=2)
    report_path = tmp_path / "r.json"
    run = run_cli(["--frames", folder, "--motion", "--report", report_path, "--verify", "flicker,shimmering"])
    assert _claims(run)["flicker"]["status"] == "evidence_available"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    ids = {m["id"] for m in report["measurements"]}
    assert {"seq:frame_count", "seq:instability.static_flicker_mean_pct"} <= ids
    assert report["diagnostics"] == [] and report["recommendations"] == []
    assert all(set(i["evidence"]) <= ids for i in report["interpretations"])


def test_flicker_is_blocked_when_the_camera_never_stops(tmp_path):
    folder = _frames(tmp_path / "seq", [0, 6, 12, 18, 24, 30])
    claim = _claims(run_cli(["--frames", folder, "--motion", "--verify", "flicker"]))["flicker"]
    assert claim["status"] == "blocked"


def test_audio_report_summary_query_and_claims(tmp_path):
    tone = _wav(tmp_path / "loud.wav", 1.6 * np.sin(2 * np.pi * 440 * np.arange(48000 * 2) / 48000))
    claims = _claims(run_cli(["--audio", tone, "--verify", "audio_clipping,loudness,sound_source"]))
    assert claims["audio_clipping"]["status"] == "evidence_available"
    assert claims["audio_clipping"]["evidence"][0]["value"] > 0
    assert claims["sound_source"]["status"] == "not_verifiable"
    summary = run_cli(["--audio", tone, "--summary"])
    assert summary.payload["measurement_count"] > 5
    query = run_cli(["--audio", tone, "--query", "loudness.*"])
    assert [m["id"] for m in query.payload["measurements"]] == ["audio:loudness.integrated_lkfs"]


# -- saved reports and arguments --------------------------------------------------------------------


def test_saved_report_gives_the_same_answer_without_reanalysis(tmp_path, pair):
    report_path = tmp_path / "r.json"
    live = run_cli([*pair, "--analyzers", "all,edge", "--report", report_path, "--verify", "detail_loss,blur"])
    saved = run_cli(["--from-report", report_path, "--verify", "detail_loss,blur"])
    assert _claims(saved) == _claims(live)
    assert {c["status"] for c in _claims(saved).values()} <= STATUSES


@pytest.mark.parametrize(
    "content",
    ["not json", "[]", "{}", '{"input":[],"measurements":[{"id":"x"}],"comparisons":[],"diagnostics":[]}', "[" * 100000],
)
def test_malformed_reports_are_refused(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content, encoding="utf-8")
    run = run_cli(["--from-report", path, "--verify", "blur"])
    assert run.returncode != 0
    assert run.payload["error"]["code"] == "bad_report"


def test_report_with_wrong_value_types_is_refused(tmp_path):
    path = tmp_path / "odd.json"
    entry = {"id": "img1:sharpness.blur_score", "value": "sharp", "reliability": {"level": "normal", "reasons": []}}
    path.write_text(
        json.dumps({"input": [{"id": "img1"}], "measurements": [entry], "comparisons": [], "diagnostics": []}),
        encoding="utf-8",
    )
    run = run_cli(["--from-report", path, "--verify", "blur"])
    assert run.payload["error"]["code"] == "bad_report", run.stdout


@pytest.mark.parametrize(
    "argv, code",
    [
        (["--verify", "nope"], "unknown_claim"),
        (["--verify", ""], "unknown_claim"),
        (["--from-report", "r.json"], "verify_required"),
        (["--from-report", "r.json", "--verify", "blur", "x.png"], "from_report_exclusive"),
        (["--frames", "d", "--verify", "flicker"], "unsupported_option"),
        (["--video", "x.mp4", "--probe-only", "--verify", "blur"], "video_exclusive"),
    ],
)
def test_bad_argument_mixes(argv, code):
    run = run_cli(argv)
    assert run.returncode != 0
    assert run.payload["error"]["code"] == code, run.stdout


def test_claim_list_matches_the_catalogue():
    run = run_cli(["--list-claims"])
    assert [c["claim"] for c in run.payload["claims"]] == list(CLAIMS)
