"""Audit D3: frames that a frame generation technology created are never counted as frames the program rendered.

The logs copy the column names PresentMon writes (PresentMon/CsvOutput.cpp): a generated row has 0 in the
application interval and names its technology in FrameType. They are synthetic, not captures.
"""

from __future__ import annotations

import pytest

from fixtures.test_helpers import run_cli

HEAD = ("Application,ProcessID,SwapChainAddress,FrameType,TimeInSeconds,MsBetweenPresents,"
        "MsBetweenDisplayChange,MsBetweenAppStart")


def _log(tmp_path, rows, head=HEAD, name="fg.csv"):
    path = tmp_path / name
    path.write_text(head + "\n" + "\n".join(rows) + "\n")
    return path


def _doubled(tmp_path, *, separate_presents=False, technology="AMD FSR-FG", frames=200):
    """50 application frames per second, one generated frame each: 100 displayed."""
    rows = []
    for i in range(frames):
        t = f"{10 + i * 0.02:.4f}"
        app = 19.5 if i % 2 else 20.5  # a perfectly constant log would look like a recording
        presents = app / 2 if separate_presents else app
        rows.append(f"game.exe,7,0x1,{technology},{t},{presents},10,0")
        rows.append(f"game.exe,7,0x1,Application,{t},{presents},10,{app}")
    return _log(tmp_path, rows)


def _fps(path, *extra):
    run = run_cli(["--fps-csv", path, "--json", *extra])
    assert run.returncode == 0, run.stdout
    return run.payload["fps"]


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("technology", ["AMD FSR-FG", "AMD AFMF", "Intel XeSS-FG"])
def test_application_and_displayed_rates_are_reported_apart(tmp_path, technology, separate):
    fps = _fps(_doubled(tmp_path, technology=technology, separate_presents=separate))
    assert fps["avg_fps"] == pytest.approx(50.0, abs=0.01)
    assert fps["sample_count"] == 200
    assert fps["displayed_fps"] == pytest.approx(100.0, abs=0.01)
    assert fps["generated_frame_count"] == 200
    assert fps["frame_generation"]["technologies"] == [technology]
    assert any("application frames only" in w for w in fps["warnings"])


def test_the_version_2_metric_names_work_too(tmp_path):
    head = "Application,ProcessID,SwapChainAddress,FrameType,CPUStartTime,FrameTime,DisplayedTime"
    rows = []
    for i in range(100):
        rows += [f"game.exe,7,0x1,Intel XeSS-FG,{i * 0.02:.4f},NA,10",
                 f"game.exe,7,0x1,Application,{i * 0.02:.4f},20,10"]
    fps = _fps(_log(tmp_path, rows, head))
    assert (fps["avg_fps"], fps["displayed_fps"], fps["sample_count"]) == (50.0, 100.0, 100)


def test_without_an_application_interval_the_log_is_refused(tmp_path):
    rows = ["game.exe,7,0x1,AMD AFMF,10", "game.exe,7,0x1,Application,10"] * 100
    path = _log(tmp_path, rows, "Application,ProcessID,SwapChainAddress,FrameType,MsBetweenPresents")
    fps = _fps(path)
    assert fps["status"] == "unmeasurable" and fps["avg_fps"] is None
    assert "MsBetweenAppStart" in fps["error"]


def test_only_application_frames_keeps_the_figures_and_says_what_the_column_cannot_show(tmp_path):
    rows = [f"game.exe,7,0x1,Application,{i * 0.02:.4f},20,20,20" for i in range(200)]
    fps = _fps(_log(tmp_path, rows))
    assert fps["avg_fps"] == 50.0 and "frame_generation" not in fps
    assert any("DLSS" in w for w in fps["warnings"])


def test_the_report_and_the_claim_carry_both_rates(tmp_path):
    path = _doubled(tmp_path)
    out = run_cli(["--fps-csv", path, "--verify", "frame_rate"])
    claim = out.payload["claims"][0]
    assert any("application" in c and "displayed" in c for c in claim["caveats"]), claim
    assert "fps:displayed_fps" in [entry["id"] for entry in claim["evidence"]]
    text = run_cli(["--fps-csv", path], expect_json=False).stdout
    assert "Displayed" in text and "100.0" in text


def test_a_log_without_the_column_warns_in_the_claim_only(tmp_path):
    path = _log(tmp_path, ["16.2", "17.0"] * 100, "FrameTime")
    assert not any("generation" in w for w in _fps(path)["warnings"])
    claim = run_cli(["--fps-csv", path, "--verify", "frame_rate"]).payload["claims"][0]
    assert any("frame generation" in c for c in claim["caveats"])
