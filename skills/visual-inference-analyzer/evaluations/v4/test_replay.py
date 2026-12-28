"""Phase 5.4: the replay studio chooses moments, waits for approval, renders, and can account for everything."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from fixtures.test_helpers import run_cli

needs_ffmpeg = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg/ffprobe not installed"
)
FPS, W, H = 60, 640, 360


def _moment(source, at, size=0.0, to=None):
    return {"source": source, "kind": source, "from_s": at, "to_s": at if to is None else to, "size": size,
            "evidence": []}


def test_the_persons_marks_come_first_then_the_log_then_the_picture():
    from via.ves import events

    found = [_moment("image", 50.0), _moment("log", 30.0, 90.0), _moment("log", 40.0, 200.0), _moment("mark", 10.0)]
    chosen, left_out = events.select(found, duration_s=60, before_s=2, after_s=2, limit=2)
    assert [s["events"][0]["from_s"] for s in chosen] == [10.0, 40.0]
    assert left_out == 2


def test_close_events_are_one_moment_and_touching_windows_never_repeat_footage():
    from via.ves import events

    found = [_moment("log", 10.0, 90.0), _moment("log", 10.5, 80.0), _moment("log", 13.0, 70.0)]
    chosen, left_out = events.select(found, duration_s=14.0, before_s=2, after_s=2, limit=6)
    assert [len(s["events"]) for s in chosen] == [2, 1] and left_out == 0
    assert chosen[0]["start_s"] == 8.0 and chosen[1]["end_s"] == 14.0
    assert chosen[0]["end_s"] == chosen[1]["start_s"] == pytest.approx(11.75)


def _report(verdict="supports"):
    values = {
        "fps:median_frametime_ms": 22.4, "fps:avg_fps": 43.13, "fps:fps_1_pct_low": 37.21, "fps:stutter_count": 2,
        "fps:stutter_threshold_ms": 43.7, "fps:max_frametime_ms": 180.0, "fps:generated_frame_count": 12,
    }
    event = {"id": "corr:hitch1", "verdict": verdict, "frametime_ms": 140.0, "margin_ms": 39.3,
             "longest_repeat_run": 7, "video_from_s": 4.85, "video_to_s": 4.99}
    return {
        "measurements": [{"id": key, "value": value} for key, value in values.items()],
        "correlations": {"events": [event]},
        "log_sync": {"status": "synchronized", "uncertainty_ms": 39.3},
    }


def _screen_text(block):
    rows = [block.get("title"), block.get("when"), block.get("footer"), *block["lines"]]
    return [row for row in rows if row]


@pytest.mark.parametrize("verdict", ["supports", "contradicts", "missing"])
def test_every_number_on_screen_says_which_evidence_it_came_from(verdict):
    from via.ves import script

    report = _report(verdict)
    log_event = {"source": "log", "kind": verdict, "evidence": ["corr:hitch1"]}
    blocks = [script.segment_text(report, [log_event], 4.26, 6.69), script.summary_text(report, {})]
    for row in (row for block in blocks for row in _screen_text(block)):
        text = row["text"].replace("1% low", "")  # the name of the metric
        for number in row["numbers"]:
            assert number["shown"] in text
            text = text.replace(number["shown"], "", 1)
        assert not re.search(r"\d", text), row["text"]


def test_a_hitch_the_recording_contradicts_is_said_as_such_and_never_as_a_cause():
    from via.ves import script

    text = script.segment_text(
        _report("contradicts"), [{"source": "log", "kind": "contradicts", "evidence": ["corr:hitch1"]}], 1, 5
    )
    assert text["title"]["text"] == "Engasgo só no log"
    assert "não mostra a imagem parada" in text["lines"][1]["text"]
    assert text["footer"]["text"] == script.CAUSE_NOTE


@pytest.mark.parametrize(
    "args,code",
    [
        (["--approve"], "unsupported_option"),
        (["--replay-mark", "3"], "unsupported_option"),
        (["--replay-dir", "out"], "unsupported_option"),
        (["--replay-render", "plano.json", "--video", "a.mp4"], "unsupported_option"),
        (["--video", "a.mp4", "--replay-dir", "out", "--replay-max", "50"], "bad_replay_option"),
    ],
)
def test_wrong_replay_options_are_refused_before_any_file_is_read(args, code):
    result = run_cli(args)
    assert result.returncode != 0 and result.payload["error"]["code"] == code, result.stdout


def _plan(**segment):
    base = {"id": "trecho1", "start_s": 0.0, "end_s": 2.0, "events": [{"source": "mark"}]}
    return {
        "plan_version": "1.0", "segments": [{**base, **segment}], "summary_card": {"include": False},
        "sources": {"video": {"path": "a.mp4"}, "report": {"path": "r.json"}},
    }


@pytest.mark.parametrize(
    "plan",
    [
        _plan(speed=3.0), _plan(end_s=0.0), _plan(zoom_pct=[0, 0, 200, 50]), _plan(zoom_pct="x"),
        _plan(start_s="1"), _plan(comment="x" * 81), _plan(include=False), {"plan_version": "9"},
    ],
)
def test_an_edited_plan_with_impossible_values_is_refused(tmp_path, plan):
    from via.core import ValidationError
    from via.ves.render import load_plan

    path = tmp_path / "plano.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    with pytest.raises(ValidationError) as error:
        load_plan(path)
    assert error.value.code == "bad_replay_plan"


# --- end to end -------------------------------------------------------------------------------------------


def _record(path, shown, size=(W, H), extra=()):
    """One video frame per entry of ``shown``; the number is burned in as twelve black or white blocks."""
    width, height = size
    command = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", str(FPS), "-i", "pipe:0", "-f", "lavfi", "-i", f"sine=frequency=440:duration={len(shown) / FPS}",
        "-shortest", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", "-pix_fmt", "yuv420p", "-c:a", "aac",
        *extra, str(path),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    ramp = (np.arange(width) * 100 // width).astype(np.uint8)
    for k in shown:
        frame = np.full((height, width, 3), 90, np.uint8)
        frame[..., 0] += ramp
        frame[50:120, (k * 7) % (width - 60) :][:, :60] = (240, 200, 60)
        for bit in range(12):
            frame[height - 60 : height - 20, 20 + bit * 45 : 55 + bit * 45] = 255 if (k >> bit) & 1 else 0
        process.stdin.write(frame.tobytes())
    process.stdin.close()
    assert process.wait() == 0


def _index_of(video, pts):
    """Which frame of the source, counting from 0, carries this time stamp."""
    from via.analyzers.media_probe import packet_stamps

    return [row[1] for row in packet_stamps(video)[1]].index(pts)


def _number_in(video, frame_index, size=(W, H)):
    """Read the burned number back from a frame of the replay."""
    data = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=eq(n\\,{frame_index})", "-frames:v", "1",
         "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True,
    ).stdout
    picture = np.frombuffer(data, np.uint8).reshape(1080, 1920)
    width, height = size
    scale = min(1536 / width, 864 / height)
    left, top = 192 + (1536 - width * scale) / 2, (864 - height * scale) / 2
    bits = [picture[int(top + (height - 40) * scale), int(left + (37 + b * 45) * scale)] > 128 for b in range(12)]
    return sum(1 << b for b, on in enumerate(bits) if on)


@pytest.fixture(scope="module")
def session(tmp_path_factory):
    """A 9 s recording with a 200 ms hitch in the game and in the picture, its log, and the plan."""
    if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        pytest.skip("ffmpeg/ffprobe not installed")
    folder = tmp_path_factory.mktemp("replay")
    frametimes = np.random.default_rng(5).uniform(18, 27, 330)
    frametimes[180] = 200.0
    ends = np.cumsum(frametimes) / 1000.0
    rows = [f"{1000 / f:.2f},{f:.3f},{int(e * 1e9)}" for f, e in zip(frametimes, ends)]
    (folder / "jogo.csv").write_text("fps,frametime,elapsed\n" + "\n".join(rows) + "\n", encoding="utf-8")
    shown = np.searchsorted(ends - ends[0], np.arange(9 * FPS) / FPS - 1.0, side="right")
    _record(folder / "jogo.mp4", shown)
    (folder / "info.json").write_text('{"placa": "RX 6600", "preset": "Alto"}', encoding="utf-8")
    result = run_cli(
        ["--video", folder / "jogo.mp4", "--fps-csv", folder / "jogo.csv", "--sync-mark", "1:0",
         "--replay-dir", folder / "out", "--replay-info", folder / "info.json", "--replay-mark", "8:olha aqui"],
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return {"folder": folder, "out": folder / "out", "shown": shown, "replay": result.payload["replay"]}


@needs_ffmpeg
def test_the_plan_stops_at_previews_and_renders_nothing(session):
    out = session["out"]
    assert not list(out.glob("*.mp4")) and not list(out.glob("manifesto*"))
    assert all(Path(p).is_file() for p in session["replay"]["previews"])
    titles = [s["shows"][0] for s in session["replay"]["segments"]]
    assert "Engasgo no log e na imagem" in titles and "Momento destacado" in titles


@needs_ffmpeg
def test_nothing_is_rendered_without_approval(session):
    result = run_cli(["--replay-render", session["out"] / "plano.json"])
    assert result.payload["error"]["code"] == "replay_not_approved"
    assert not list(session["out"].glob("*.mp4"))


@pytest.fixture(scope="module")
def rendered(session):
    result = run_cli(["--replay-render", session["out"] / "plano.json", "--approve"], timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads(Path(result.payload["replay"]["manifest"]).read_text(encoding="utf-8"))
    return {"video": Path(result.payload["replay"]["replay"]), "manifest": manifest, **session}


@needs_ffmpeg
def test_each_moment_goes_back_to_its_source_frames_through_the_manifest(rendered):
    from via.analyzers.media_probe import frame_timestamps_ms

    manifest, shown = rendered["manifest"], rendered["shown"]
    assert len(frame_timestamps_ms(rendered["video"])) == manifest["output"]["frames"]
    moments = [s for s in manifest["segments"] if s["kind"] == "source"]
    for moment in moments:
        first, last = moment["output_frames"]
        source_first = _index_of(rendered["folder"] / "jogo.mp4", moment["source_pts"][0])
        for step in (0, (last - first) // 2, last - first):
            assert _number_in(rendered["video"], first + step) == shown[source_first + step], (moment["id"], step)
        assert moment["source_frames"] == last - first + 1
        assert len(moment["source_pts"]) == 2
    assert manifest["segments"][-1]["id"] == "resumo"
    ends = [s["output_ms"] for s in manifest["segments"]]
    assert all(a[1] == b[0] for a, b in zip(ends, ends[1:]))


@needs_ffmpeg
def test_each_figure_of_the_video_is_the_value_of_the_evidence_it_cites(rendered):
    report = json.loads((rendered["out"] / "relatorio.json").read_text(encoding="utf-8"))
    values = {row["id"]: row["value"] for row in report["measurements"]}
    hitches = {event["id"]: event for event in report["correlations"]["events"]}
    checked = 0
    for segment in rendered["manifest"]["segments"]:
        for row in segment["on_screen"]:
            for number in row["numbers"]:
                name, field = number["evidence"], number["field"]
                if name in values:
                    assert number["value"] == values[name], row["text"]
                elif name in hitches:
                    assert number["value"] == hitches[name][field], row["text"]
                elif name == "log_sync":
                    assert number["value"] == report["log_sync"][field]
                else:
                    assert name == "video:pts", name
                checked += 1
    assert checked > 10
    assert rendered["manifest"]["declared_by_person"] == {"placa": "RX 6600", "preset": "Alto"}
    assert rendered["manifest"]["approved_by_user"] is True
    assert {a["id"] for a in rendered["manifest"]["assets"]} == {"video", "report", "log"}


@needs_ffmpeg
def test_a_second_render_never_replaces_the_first(rendered):
    before = rendered["video"].read_bytes()
    result = run_cli(["--replay-render", rendered["out"] / "plano.json", "--approve"], timeout=300)
    assert Path(result.payload["replay"]["replay"]).name == "replay_1.mp4"
    assert rendered["video"].read_bytes() == before


@needs_ffmpeg
def test_slow_motion_zoom_and_silence_are_written_down(rendered, tmp_path):
    plan = json.loads((rendered["out"] / "plano.json").read_text(encoding="utf-8"))
    plan["segments"] = plan["segments"][:1]
    plan["segments"][0].update(start_s=1.0, end_s=2.0, speed=0.5, zoom_pct=[0, 0, 100, 100], comment="devagar")
    plan["summary_card"]["include"] = False
    edited = tmp_path / "plano.json"
    edited.write_text(json.dumps(plan), encoding="utf-8")
    result = run_cli(["--replay-render", edited, "--approve"], timeout=300)
    assert result.returncode == 0, result.stdout
    manifest = json.loads((tmp_path / "manifesto.json").read_text(encoding="utf-8"))
    moment = manifest["segments"][0]
    assert moment["output_frames"] == [0, 119] and moment["audio"] == "silence"
    assert {t["kind"] for t in moment["transforms"]} == {"fit", "retime", "speed", "crop"}
    assert "câmera lenta 0,50×" in [row["text"] for row in moment["on_screen"]]
    assert moment["author_comment"] == "devagar"
    assert _number_in(tmp_path / "replay.mp4", 119) == rendered["shown"][119]


@needs_ffmpeg
def test_a_recording_changed_after_the_plan_is_refused(rendered, tmp_path):
    plan = json.loads((rendered["out"] / "plano.json").read_text(encoding="utf-8"))
    plan["sources"]["video"]["sha256"] = "0" * 64
    edited = tmp_path / "plano.json"
    edited.write_text(json.dumps(plan), encoding="utf-8")
    result = run_cli(["--replay-render", edited, "--approve"])
    assert result.payload["error"]["code"] == "replay_source_changed"
    assert not (tmp_path / "replay.mp4").exists()


@needs_ffmpeg
@pytest.mark.parametrize(
    "name,size,extra",
    [("vertical.mp4", (600, 800), ()), ("placa.ts", (W, H), ("-output_ts_offset", "100", "-g", "120"))],
)
def test_vertical_video_and_transport_streams_keep_the_frame_exact(tmp_path, name, size, extra):
    _record(tmp_path / name, np.arange(360), size, extra)
    result = run_cli(["--video", tmp_path / name, "--replay-dir", tmp_path / "out", "--replay-mark", "3.5"], timeout=300)
    assert result.returncode == 0, result.stdout
    result = run_cli(["--replay-render", tmp_path / "out" / "plano.json", "--approve"], timeout=300)
    assert result.returncode == 0, result.stdout
    manifest = json.loads((tmp_path / "out" / "manifesto.json").read_text(encoding="utf-8"))
    moment = manifest["segments"][0]
    first = _index_of(tmp_path / name, moment["source_pts"][0])
    assert _index_of(tmp_path / name, moment["source_pts"][1]) == first + moment["output_frames"][1]
    for step in (0, moment["output_frames"][1]):
        assert _number_in(tmp_path / "out" / "replay.mp4", step, size) == first + step


@needs_ffmpeg
def test_without_sync_the_log_is_not_placed_on_the_recording(session, tmp_path):
    folder = session["folder"]
    result = run_cli(
        ["--video", folder / "jogo.mp4", "--fps-csv", folder / "jogo.csv", "--replay-dir", tmp_path,
         "--replay-mark", "4"], timeout=300,
    )
    assert result.returncode == 0, result.stdout
    plan = json.loads((tmp_path / "plano.json").read_text(encoding="utf-8"))
    assert all(e["source"] != "log" for s in plan["segments"] for e in s["events"])
    assert any("not aligned" in w for w in plan["warnings"])
    assert plan["summary_card"]["include"]


@needs_ffmpeg
def test_hdr_is_refused_instead_of_shown_with_wrong_colors(tmp_path):
    _record(tmp_path / "hdr.mp4", np.arange(120), extra=("-vf", "setparams=color_trc=smpte2084"))  # FFmpeg 9 ignores -color_trc here
    result = run_cli(["--video", tmp_path / "hdr.mp4", "--replay-dir", tmp_path / "out", "--replay-mark", "1"])
    assert result.payload["error"]["code"] == "replay_hdr"


def _bright_and_loud(video):
    """Second of the first bright frame and of the first loud sample."""
    picture = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v", "-vf", "scale=32:18", "-f", "rawvideo",
         "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True,
    ).stdout
    levels = np.frombuffer(picture, np.uint8).reshape(-1, 18, 32)[:, 6:10, 10:20].mean(axis=(1, 2))
    sound = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:a", "-ac", "1", "-ar", "48000", "-f", "s16le", "pipe:1"],
        capture_output=True, check=True,
    ).stdout
    samples = np.abs(np.frombuffer(sound, np.int16).astype(np.int32))
    return levels, samples


@needs_ffmpeg
def test_sound_stays_with_the_picture_after_several_moments_are_joined(tmp_path):
    """A white flash with a beep every 4 s: in the last moment of the replay they must still be together."""
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=black:s=640x360:r=60:d=22,drawbox=c=white:t=fill:enable='lt(mod(t,4),0.1)'", "-f", "lavfi", "-i",
         "aevalsrc='if(lt(mod(t,4),0.1),0.8*sin(2*PI*1000*t),0)':s=48000:d=22", "-c:v", "libx264", "-crf", "18",
         "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(tmp_path / "flash.mp4")], check=True,
    )
    marks = [part for at in (4, 8, 12, 16, 20) for part in ("--replay-mark", str(at))]
    result = run_cli(
        ["--video", tmp_path / "flash.mp4", "--replay-dir", tmp_path / "out", "--replay-before", "1",
         "--replay-after", "1", *marks], timeout=300,
    )
    assert result.returncode == 0, result.stdout
    plan = tmp_path / "out" / "plano.json"
    data = json.loads(plan.read_text(encoding="utf-8"))
    data["segments"] = [s for s in data["segments"] if s["events"][0]["source"] == "mark"]
    plan.write_text(json.dumps(data), encoding="utf-8")
    result = run_cli(["--replay-render", plan, "--approve"], timeout=300)
    assert result.returncode == 0, result.stdout
    levels, samples = _bright_and_loud(tmp_path / "out" / "replay.mp4")
    flashes = [i / FPS for i in range(1, len(levels)) if levels[i] > 128 >= levels[i - 1]]
    assert len(flashes) == 5
    for flash in flashes:
        near = samples[int((flash - 0.2) * 48000) : int((flash + 0.2) * 48000)]
        beep = flash - 0.2 + int(np.argmax(near > 8000)) / 48000
        assert abs(beep - flash) < 0.035, (flash, beep)
