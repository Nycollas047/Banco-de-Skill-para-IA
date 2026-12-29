"""The organised folder: files decide what is done, notes are asked for, and nothing is overwritten."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from via.analyzers.local_change import local_changes

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "workspace.py"
LONG = "texto de verdade sobre o que foi visto"


def ws(*args, ok=True):
    run = subprocess.run([sys.executable, str(SCRIPT), *map(str, args)], capture_output=True, text=True)
    out = json.loads(run.stdout)
    assert (run.returncode == 0) is ok, out
    return out if ok else out["error"]["code"]


def picture(path: Path, dark=False, size=(320, 180)):
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(1).integers(100, 160, (size[1], size[0], 3), np.uint8)
    if dark:
        a[100:170, 200:300] = a[100:170, 200:300] // 2
    Image.fromarray(a).save(path)
    return path


@pytest.fixture()
def job(tmp_path):
    root = tmp_path / "minha análise"  # spaces and accents, as people name folders
    ws("start", root, "--name", "Jogo", "--goal", "melhorar a luz da noite", "--style", "low_poly")
    for scene in ("sol", "noite"):
        picture(tmp_path / "a" / f"{scene}.png")
        picture(tmp_path / "b" / f"{scene}.png", dark=scene == "sol")
    ws("add", root, tmp_path / "a")
    return root


def _finish_first(job):
    for scene in ("sol", "noite"):
        ws("see", job, scene, "--note", LONG)
    ws("done", job, "achados", "--note", LONG)
    return ws("skip", job, "itens", "--note", "olhamos as cenas e não há problema a registrar")


def test_the_next_command_can_be_run_as_printed(job):
    command = ws("next", job)["next"]["command"]
    assert shlex.split(command)[2:4] == ["see", str(job)]
    run = subprocess.run(shlex.split(command.replace("scripts/workspace.py", shlex.quote(str(SCRIPT))) if str(SCRIPT) not in command else command), capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


def test_a_stage_goes_through_every_gate(job, tmp_path):
    assert ws("stage", job, "luz", ok=False) == "stage_open"
    assert _finish_first(job)["next"]["finished"]
    ws("stage", job, "luz")
    assert ws("next", job)["next"]["step"] == "plano"
    assert ws("done", job, "aprovacao", "--note", LONG, ok=False) == "too_early"
    ws("plan", job, "--problema", LONG, "--mudanca", LONG, "--risco", LONG, "--verificacao", LONG)
    assert ws("skip", job, "aprovacao", "--note", LONG, ok=False) == "cannot_skip"
    ws("done", job, "aprovacao", "--note", "Nyck: pode fazer, mas só na noite")
    ws("add", job, tmp_path / "b" / "sol.png")
    step = ws("next", job)["next"]
    assert step["step"] == "cenas" and "noite" in step["missing"]
    assert ws("done", job, "cenas", "--note", LONG, ok=False) == "not_by_hand"
    ws("add", job, tmp_path / "b" / "noite.png")
    assert ws("next", job)["next"]["step"] == "comparar"
    ws("compare", job)
    ws("see", job, "noite", "--note", LONG)
    step = ws("next", job)["next"]
    assert step["step"] == "olhar" and "escureceu" in step["missing"]
    assert ws("done", job, "piorou", "--note", LONG, ok=False) == "too_early"
    ws("see", job, "sol", "--note", LONG)
    ws("done", job, "piorou", "--note", LONG)
    assert ws("done", job, "resumo", "--note", LONG)["next"]["finished"]
    assert "Etapa completa" in (job / "LEIA-PRIMEIRO.md").read_text(encoding="utf-8")


def test_changing_the_plan_cancels_the_approval(job):
    _finish_first(job); ws("stage", job, "luz")
    ws("plan", job, "--problema", LONG, "--mudanca", LONG, "--risco", LONG, "--verificacao", LONG)
    ws("done", job, "aprovacao", "--note", LONG)
    out = ws("plan", job, "--mudanca", LONG + " e outra coisa")
    assert "aprovação" in out["warning"] and out["next"]["step"] == "aprovacao"


def test_nothing_is_overwritten_and_short_answers_are_refused(job, tmp_path):
    before = (job / "00-antes" / "capturas" / "sol.png").read_bytes()
    assert ws("add", job, tmp_path / "b", ok=False) == "already_there"
    assert (job / "00-antes" / "capturas" / "sol.png").read_bytes() == before
    assert ws("see", job, "sol", "--note", "ok", ok=False) == "note_needed"
    assert ws("start", job, "--name", "x", "--goal", LONG, "--style", "low_poly", ok=False) == "already_exists"


def test_a_repeated_capture_is_named_and_a_new_one_reopens_the_look(job, tmp_path):
    _finish_first(job); ws("stage", job, "luz")
    assert "noite" in ws("add", job, tmp_path / "a")["warning"]


def test_import_copies_and_shows_missing_scenes(tmp_path):
    for scene in ("sol", "neve"):
        picture(tmp_path / "v0" / "captures_clean" / f"{scene}.png")
    picture(tmp_path / "v1" / "captures_clean" / "sol.png", dark=True)
    root = tmp_path / "org"
    ws("start", root, "--name", "Antigo", "--goal", "organizar o que já existe", "--style", "low_poly")
    out = ws("import", root, f"antes={tmp_path / 'v0'}", f"depois={tmp_path / 'v1'}")
    assert out["next"]["step"] == "cenas" and "neve" in out["next"]["missing"]
    assert (tmp_path / "v0" / "captures_clean" / "neve.png").is_file()
    assert "**falta**" in (root / "LEIA-PRIMEIRO.md").read_text(encoding="utf-8")


def test_a_damaged_state_is_reported_not_replaced(job):
    (job / "estado.json").write_text("{", encoding="utf-8")
    assert ws("next", job, ok=False) == "bad_state"
    assert (job / "estado.json").read_text(encoding="utf-8") == "{"


def test_equal_averages_do_not_hide_a_local_loss():
    a = np.full((360, 640, 3), 120, np.uint8)
    b = a.copy(); b[200:300, 100:200] = 80; b[200:300, 400:500] = 160
    assert abs(int(a.mean()) - int(b.mean())) <= 1
    areas = local_changes(a, b)["areas"]
    assert {v["what"] for v in areas} == {"escureceu", "clareou"}
    assert local_changes(a, a)["areas"] == []
