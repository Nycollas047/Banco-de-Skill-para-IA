"""The answer view: the warning that defuses each trap question must be there, before any number.

These tests show that the text is present. They cannot show that a reader heeds it.
"""

from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import run_cli
from via.reading import NEVER_SAY, READING
from via.evidence_verifier import CLAIMS

TRAPS = json.loads((Path(__file__).parent / "reading_traps.json").read_text(encoding="utf-8"))


def _answer(*argv) -> dict:
    run = run_cli([*argv, "--answer"])
    assert run.returncode == 0, run.stdout
    return run.payload


@pytest.fixture(scope="module")
def answers(tmp_path_factory) -> dict[str, dict]:
    root = tmp_path_factory.mktemp("answer")
    make_rich_scene(640, 360, 3).convert("RGB").save(root / "a.png")
    make_rich_scene(640, 360, 3).convert("RGB").transpose(Image.Transpose.ROTATE_180).save(root / "b.png")
    (root / "bad.csv").write_text("foo\n1\n")
    (root / "video.csv").write_text("FrameTime\n" + "33.333\n" * 120)
    scene = np.asarray(make_rich_scene(480, 312, 3).convert("RGB"))
    (root / "frames").mkdir()
    for index in range(6):
        Image.fromarray(scene[0:270, index * 6 : index * 6 + 320]).save(root / "frames" / f"f{index:02d}.png")
    with wave.open(str(root / "s.wav"), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(48000)
        handle.writeframes((8000 * np.sin(np.arange(96000) / 7.0)).astype("<i2").tobytes())
    return {
        "captures": _answer(root / "a.png", root / "b.png", "--analyzers", "all,edge,frequency"),
        "bad_log": _answer("--fps-csv", root / "bad.csv"),
        "video_log": _answer("--fps-csv", root / "video.csv"),
        "moving": _answer("--frames", root / "frames", "--motion"),
        "audio": _answer("--audio", root / "s.wav"),
    }


@pytest.mark.parametrize("trap", TRAPS, ids=[t["id"] for t in TRAPS])
def test_the_warning_for_each_trap_question_is_present(answers, trap):
    texts = answers[trap["scenario"]]["answer_contract"][trap["part"]]
    assert any(trap["contains"] in text for text in texts), texts


def test_the_contract_comes_before_any_number(answers):
    for name, payload in answers.items():
        assert list(payload)[:2] == ["analysis_id", "answer_contract"], name
        assert all(c["verdict_allowed"] is False for c in payload["claims"])


def test_every_fact_says_what_it_is_and_is_not(answers):
    facts = [f for payload in answers.values() for f in payload["facts"]]
    assert facts
    for fact in facts:
        assert fact["value"] is not None and fact["reads_as"] and fact["do_not_read_as"] and fact["scope"]["input"]


def test_absence_is_stated_with_a_reason_and_never_as_zero(answers):
    absent = answers["captures"]["not_measured"]
    assert absent and all(a["value"] is None and a["not_measured_because"] for a in absent)


def test_a_diagnosis_reaches_the_contract_only_as_unconfirmed(answers, tmp_path):
    text = make_rich_scene(640, 360, 3).convert("RGB").filter(ImageFilter.UnsharpMask(radius=2, percent=300))
    text.save(tmp_path / "sharp.png")
    payload = _answer(tmp_path / "sharp.png")
    assert all("hypothesis" in line and "not a finding" in line for line in payload["answer_contract"]["unconfirmed"])


def test_saved_report_gives_the_same_answer(tmp_path, answers):
    make_rich_scene(640, 360, 3).convert("RGB").save(tmp_path / "a.png")
    first = _answer(tmp_path / "a.png", "--report", tmp_path / "r.json")
    again = _answer("--from-report", tmp_path / "r.json")
    assert first == again


def test_every_claim_has_its_never_say_sentence():
    assert set(NEVER_SAY) == set(CLAIMS)
    assert all(len(pair) == 2 and all(pair) for pair in READING.values())
