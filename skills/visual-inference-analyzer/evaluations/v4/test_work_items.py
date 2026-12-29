"""One item per problem: fixing one of five must not pass for the whole job."""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import pytest

from test_workspace import LONG, job, picture, ws  # noqa: F401  (job is a fixture)

FIVE = [
    "P1: o HUD cobre o texto da missão",
    "P0: o chão some perto da água",
    "P2: a sombra do poste está cortada",
    "P1: a cor do céu muda ao girar a câmera",
    "P1: o contorno do personagem pisca",
]


@pytest.fixture()
def code_job(tmp_path: Path) -> Path:
    root = tmp_path / "só código"
    ws("start", root, "--name", "Ferramenta", "--goal", "corrigir os problemas do relato", "--only-items")
    ws("item", root, "add", *FIVE)
    return root


def _fix(root: Path, ident: str) -> None:
    ws("item", root, "fixed", ident, "--note", "troquei a conta que estava errada")


def _proof(tmp_path: Path, name: str, later: float = 0.0) -> Path:
    path = tmp_path / name
    path.write_text(f"5 passed: {name}", encoding="utf-8")
    os.utime(path, (time.time() + later, time.time() + later))
    return path


def test_fixing_one_of_five_does_not_finish(code_job: Path, tmp_path: Path) -> None:
    _fix(code_job, "i02")
    out = ws("item", code_job, "verify", "i02", "--proof", _proof(tmp_path, "agua.txt"), "--note", LONG)
    assert out["next"]["finished"] is False
    assert out["next"]["items"] == "1 de 5 fechados"
    assert "NÃO terminou" in out["next"]["rule"]
    assert ws("finish", code_job, ok=False) == "items_open"
    listed = ws("items", code_job)
    assert listed["may_say_finished"] is False and len(listed["items"]) == 5


def test_the_most_serious_item_comes_first_and_a_fixed_one_asks_for_proof(code_job: Path) -> None:
    assert ws("next", code_job)["next"]["step"] == "i02"
    _fix(code_job, "i05")
    step = ws("next", code_job)["next"]
    assert step["step"] == "i05" and "prova" in step["missing"]
    assert ws("finish", code_job, ok=False) == "items_open"


def test_an_item_closes_only_with_a_proof_made_after_the_fix(code_job: Path, tmp_path: Path) -> None:
    old = _proof(tmp_path, "antes.txt", later=-60)
    assert ws("item", code_job, "verify", "i01", "--proof", old, "--note", LONG, ok=False) == "wrong_status"
    _fix(code_job, "i01")
    assert ws("item", code_job, "verify", "i01", "--note", LONG, ok=False) == "proof_needed"
    assert ws("item", code_job, "verify", "i01", "--proof", tmp_path / "none.txt", "--note", LONG, ok=False) == "proof_needed"
    assert ws("item", code_job, "verify", "i01", "--proof", old, "--note", LONG, ok=False) == "old_proof"
    ws("item", code_job, "verify", "i01", "--proof", _proof(tmp_path, "depois.txt"), "--note", LONG)
    assert (code_job / "provas" / "i01-depois.txt").read_text(encoding="utf-8").startswith("5 passed")


def test_setting_aside_needs_the_person_and_stays_in_the_report(code_job: Path, tmp_path: Path) -> None:
    assert ws("item", code_job, "defer", "i01", "--reason", LONG, ok=False) == "note_needed"
    ws("item", code_job, "defer", "i01", "--reason", LONG, "--person", "Nyck: deixa para a próxima versão")
    ws("item", code_job, "dismiss", "i03", "--reason", LONG, "--person", "Nyck: isso é assim de propósito")
    proof = _proof(tmp_path, "resto.txt")
    for ident in ("i02", "i04", "i05"):
        _fix(code_job, ident)
        os.utime(proof)
        out = ws("item", code_job, "verify", ident, "--proof", proof, "--note", LONG)
    assert "Mesma prova" in out["warning"] and out["next"]["finished"]
    report = ws("finish", code_job)["report"]
    assert "adiado" in report and "descartado" in report and "deixa para a próxima versão" in report
    ws("item", code_job, "reopen", "i05", "--note", "voltou a piscar no teste da noite")
    assert ws("finish", code_job, ok=False) == "items_open"


def test_items_are_added_together_or_not_at_all(code_job: Path) -> None:
    assert ws("item", code_job, "add", "um problema novo de verdade", "curto", ok=False) == "note_needed"
    assert ws("item", code_job, "add", FIVE[0], ok=False) == "already_there"
    assert len(ws("items", code_job)["items"]) == 5
    assert ws("stage", code_job, "outra", ok=False) == "only_items"


def test_a_game_workspace_asks_for_items_and_for_approval_before_a_fix(job: Path, tmp_path: Path) -> None:  # noqa: F811
    for scene in ("sol", "noite"):
        ws("see", job, scene, "--note", LONG)
    out = ws("done", job, "achados", "--note", LONG)
    assert out["next"]["step"] == "itens"
    assert ws("stage", job, "luz", ok=False) == "stage_open"
    ws("item", job, "add", "P1: a noite está clara demais no chão")
    assert ws("item", job, "fixed", "i01", "--note", LONG, ok=False) == "too_early"
    step = ws("next", job)["next"]
    assert step["finished"] is False and step["step"] == "i01" and " stage " in step["command"]
    ws("stage", job, "luz")
    ws("plan", job, "--problema", LONG, "--mudanca", LONG, "--risco", LONG, "--verificacao", LONG)
    assert ws("item", job, "fixed", "i01", "--note", LONG, ok=False) == "too_early"
    ws("done", job, "aprovacao", "--note", "Nyck: pode fazer a mudança")
    _fix(job, "i01")
    # the picture of before is not a proof, even as a fresh copy
    copy = tmp_path / "copia.png"
    shutil.copyfile(job / "00-antes" / "capturas" / "sol.png", copy)
    assert ws("item", job, "verify", "i01", "--proof", copy, "--note", LONG, ok=False) == "old_proof"
    ws("item", job, "verify", "i01", "--proof", picture(tmp_path / "novo" / "sol.png", dark=True), "--note", LONG)
    assert ws("finish", job, ok=False) == "stage_open"
    assert "## Itens (1 de 1 fechados)" in (job / "LEIA-PRIMEIRO.md").read_text(encoding="utf-8")


def test_a_workspace_from_before_items_keeps_its_steps(job: Path) -> None:  # noqa: F811
    state = json.loads((job / "estado.json").read_text(encoding="utf-8"))
    state["format"] = 1
    del state["items"]
    (job / "estado.json").write_text(json.dumps(state), encoding="utf-8")
    for scene in ("sol", "noite"):
        ws("see", job, scene, "--note", LONG)
    assert ws("done", job, "achados", "--note", LONG)["next"]["finished"]


@pytest.mark.parametrize("change", [{"id": "../../fora"}, {"status": "pronto"}, {"priority": "P9"}])
def test_a_tampered_item_is_refused(code_job: Path, change: dict) -> None:
    state = json.loads((code_job / "estado.json").read_text(encoding="utf-8"))
    state["items"][0].update(change)
    (code_job / "estado.json").write_text(json.dumps(state), encoding="utf-8")
    assert ws("next", code_job, ok=False) == "bad_state"
