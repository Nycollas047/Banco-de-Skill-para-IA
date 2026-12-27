"""No output option may replace a file the run reads, or a file that is not an earlier JSON result."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import assert_no_traceback, run_cli


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture()
def shot(tmp_path):
    path = tmp_path / "shot.png"
    pixels = np.random.default_rng(1).integers(0, 255, (72, 128, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return path


@pytest.fixture()
def log(tmp_path):
    path = tmp_path / "run.csv"
    path.write_text("FrameTime\n" + "16.6\n17.1\n" * 40)
    return path


def _refused(run, code, path, before):
    assert_no_traceback(run)
    assert run.returncode != 0, run.stdout
    assert code in run.stdout + run.stderr
    assert _digest(path) == before


@pytest.mark.parametrize("option", ["--report", "--json-out"])
def test_an_output_cannot_be_the_analyzed_image(shot, option):
    before = _digest(shot)
    _refused(run_cli([shot, option, shot, "--json"]), "output_is_input", shot, before)


def test_overwrite_does_not_unlock_an_input(shot):
    before = _digest(shot)
    _refused(run_cli([shot, "--report", shot, "--overwrite", "--json"]), "output_is_input", shot, before)


def test_the_same_file_by_another_name_is_still_the_input(shot, tmp_path):
    link = tmp_path / "other.json"
    link.symlink_to(shot)
    before = _digest(shot)
    _refused(run_cli([shot, "--json-out", link, "--json"]), "output_is_input", shot, before)


def test_the_frametime_log_is_protected(log):
    before = _digest(log)
    _refused(run_cli(["--fps-csv", log, "--report", log, "--json"]), "output_is_input", log, before)


def test_a_typo_cannot_replace_a_capture(shot, tmp_path):
    """--report before.png after.png: the first capture is not an input, and must survive."""
    other = tmp_path / "after.png"
    other.write_bytes(shot.read_bytes())
    before = _digest(shot)
    _refused(run_cli(["--report", shot, other, "--json"]), "output_exists", shot, before)


def test_an_earlier_report_is_replaced_without_asking(shot, tmp_path):
    out = tmp_path / "report.json"
    for _ in range(2):
        run = run_cli([shot, "--report", out, "--json-out", tmp_path / "full.json", "--json"])
        assert run.returncode == 0, run.stdout


def test_overwrite_replaces_a_file_that_is_not_an_input(shot, tmp_path):
    notes = tmp_path / "notes.txt"
    notes.write_text("keep me\n")
    before = _digest(notes)
    _refused(run_cli([shot, "--json-out", notes, "--json"]), "output_exists", notes, before)
    assert run_cli([shot, "--json-out", notes, "--overwrite", "--json"]).returncode == 0
    assert _digest(notes) != before


def test_out_dir_with_overwrite_cannot_replace_a_saved_report_it_reads(shot, tmp_path):
    out = tmp_path / "cmp"
    out.mkdir()
    old, new = out / "compare.json", tmp_path / "new.json"
    for path in (old, new):
        assert run_cli([shot, "--report", path, "--json"]).returncode == 0
    before = _digest(old)
    _refused(run_cli(["--diff-reports", old, new, "--out-dir", out, "--json"]), "output_is_input", old, before)


def test_capture_folders_are_protected(shot, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        (folder / "s.png").write_bytes(shot.read_bytes())
    before = _digest(a / "s.png")
    run = run_cli(["--compare-dirs", a, b, "--json-out", a / "s.png", "--json"])
    assert run.returncode != 0 and _digest(a / "s.png") == before
