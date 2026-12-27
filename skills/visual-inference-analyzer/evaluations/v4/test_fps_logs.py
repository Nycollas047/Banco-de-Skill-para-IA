"""Frametime logs that used to give a wrong FPS with status ok: two programs, other units."""

from __future__ import annotations

import pytest

from fixtures.test_helpers import run_cli
from via.analyzers.fps import analyze_fps_csv


def _write(tmp_path, header, rows, name="log.csv"):
    path = tmp_path / name
    path.write_text(header + "\n" + "".join(f"{row}\n" for row in rows), encoding="utf-8")
    return path


_PM = "Application,ProcessID,SwapChainAddress,MsBetweenPresents"
_GAME, _DESKTOP = "game.exe,100,0xA,10.1", "dwm.exe,4,0xB,16.6"


def _two_programs(tmp_path):
    return _write(tmp_path, _PM, [_GAME, _DESKTOP] * 200)


def test_two_programs_are_not_averaged_together(tmp_path):
    result = analyze_fps_csv(_two_programs(tmp_path))
    assert result["status"] == "unmeasurable" and result["avg_fps"] is None
    assert "game.exe" in result["error"] and "dwm.exe" in result["error"] and "--fps-process" in result["error"]


@pytest.mark.parametrize("wanted", ["game.exe", "GAME.EXE", "100", "0xA"])
def test_one_program_can_be_chosen(tmp_path, wanted):
    result = analyze_fps_csv(_two_programs(tmp_path), process=wanted)
    assert result["status"] == "ok" and result["sample_count"] == 200
    assert result["avg_fps"] == pytest.approx(99.0, abs=0.1)
    assert any("200 of 400" in w for w in result["warnings"])


def test_an_unknown_program_lists_what_the_log_has(tmp_path):
    result = analyze_fps_csv(_two_programs(tmp_path), process="other.exe")
    assert result["status"] == "unmeasurable" and "game.exe" in result["error"]


def test_the_command_line_takes_the_choice(tmp_path):
    run = run_cli(["--fps-csv", _two_programs(tmp_path), "--fps-process", "dwm.exe", "--json"])
    assert run.returncode == 0 and run.payload["fps"]["avg_fps"] == pytest.approx(60.24, abs=0.1)
    assert run_cli(["--fps-process", "dwm.exe", "--json"]).returncode != 0


def test_two_swapchains_at_once_are_refused(tmp_path):
    log = _write(tmp_path, _PM, ["game.exe,100,0xA,10.0", "game.exe,100,0xC,33.0"] * 100)
    assert analyze_fps_csv(log)["status"] == "unmeasurable"
    assert analyze_fps_csv(log, process="0xA")["avg_fps"] == 100.0


def test_a_recreated_swapchain_is_one_run_of_the_game(tmp_path):
    log = _write(tmp_path, _PM, ["game.exe,100,0xA,10.0"] * 100 + ["game.exe,100,0xC,10.0"] * 100)
    result = analyze_fps_csv(log)
    assert result["status"] == "ok" and result["sample_count"] == 200 and result["avg_fps"] == 100.0
    assert any("one after another" in w for w in result["warnings"])


@pytest.mark.parametrize(
    "header,value",
    [
        ("Frametime (s)", 0.016667), ("frametime_s", 0.016667), ("frametime_sec", 0.016667),
        ("frametime_us", 16667), ("Frametime [µs]", 16667), ("FrameTime(ms)", 16.667),
        ("frametime_ns", 16667000),
    ],
)
def test_the_unit_written_in_the_header_is_used(tmp_path, header, value):
    result = analyze_fps_csv(_write(tmp_path, header, [value] * 60))
    assert result["status"] == "ok" and result["avg_fps"] == pytest.approx(60.0, abs=0.01)


@pytest.mark.parametrize("value", [16667, 0.016667])
def test_an_unlabelled_unit_that_makes_no_sense_is_refused(tmp_path, value):
    result = analyze_fps_csv(_write(tmp_path, "FrameTime", [value] * 60))
    assert result["status"] == "unmeasurable" and result["avg_fps"] is None and "unit" in result["error"]


@pytest.mark.parametrize("value", [16667, 0.016667, 16667000])
def test_an_fps_column_settles_the_unit(tmp_path, value):
    result = analyze_fps_csv(_write(tmp_path, "fps,frametime", [f"60.0,{value}"] * 60))
    assert result["status"] == "ok" and result["avg_fps"] == pytest.approx(60.0, abs=0.01)
    assert any("fps column" in w for w in result["warnings"])


def test_a_header_unit_that_disagrees_with_the_fps_column_is_refused(tmp_path):
    result = analyze_fps_csv(_write(tmp_path, "fps,frametime_ms", ["60.0,16667"] * 60))
    assert result["status"] == "unmeasurable"


def test_a_normal_log_gains_no_warning(tmp_path):
    result = analyze_fps_csv(_write(tmp_path, "fps,frametime", ["60.0,16.6"] * 1200))
    assert result["status"] == "ok"
    assert not any("unit" in w or "program" in w for w in result["warnings"])
