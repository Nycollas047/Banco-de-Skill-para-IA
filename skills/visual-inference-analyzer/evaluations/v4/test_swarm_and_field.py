"""5.13.0: the workspace under several agents, and what another assistant's test run reported on 5.12.0."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "evaluations" / "fixtures"))

from test_helpers import run_cli  # noqa: E402

from via.cli import _build_parser  # noqa: E402

WORKSPACE = ROOT / "scripts" / "workspace.py"
GOAL = ["--goal", "corrigir os problemas do jogo"]


def _ws(*args) -> tuple[int, dict]:
    done = subprocess.run([sys.executable, str(WORKSPACE), *map(str, args)], capture_output=True, text=True, timeout=120)
    return done.returncode, json.loads(done.stdout)


def _code(*args) -> str:
    code, payload = _ws(*args)
    return payload["error"]["code"] if code else "ok"


def _picture(path: Path, value: int | tuple = (40, 90, 120), size=(320, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, value).save(path)
    return path


def test_agents_writing_at_once_lose_nothing(tmp_path: Path) -> None:
    root = tmp_path / "work"
    assert _code("start", root, "--name", "Jogo", *GOAL, "--only-items") == "ok"
    running = [subprocess.Popen([sys.executable, str(WORKSPACE), "item", str(root), "add", f"problema numero {n} do jogo"],
                                stdout=subprocess.DEVNULL) for n in range(12)]
    assert [p.wait(timeout=120) for p in running] == [0] * 12
    items = json.loads((root / "estado.json").read_text(encoding="utf-8"))["items"]
    assert sorted(i["id"] for i in items) == [f"i{n:02d}" for n in range(1, 13)]


def test_a_skipped_plan_cannot_be_approved(tmp_path: Path) -> None:
    root = tmp_path / "work"
    _ws("start", root, "--name", "Jogo", "--style", "painterly", *GOAL)
    _ws("stage", root, "sombra", "--unfinished", "so testando o portao de aprovacao")
    assert _code("skip", root, "plano", "--note", "nao quero escrever plano agora") == "cannot_skip"
    assert _code("done", root, "aprovacao", "--note", "a pessoa aprovou seguir com a mudanca") == "too_early"
    state = json.loads((root / "estado.json").read_text(encoding="utf-8"))
    state["stages"][-1]["skipped"]["plano"] = "written by an older version"
    (root / "estado.json").write_text(json.dumps(state), encoding="utf-8")
    assert _code("done", root, "aprovacao", "--note", "a pessoa aprovou seguir com a mudanca") == "too_early"


def _closed_item(root: Path, proof: Path) -> str:
    _ws("start", root, "--name", "Jogo", *GOAL, "--only-items")
    _ws("item", root, "add", "sombra do personagem flutuando")
    _ws("item", root, "fixed", "i01", "--note", "ajustei a sombra de contato")
    os.utime(proof)
    return _code("item", root, "verify", "i01", "--proof", proof, "--note", "a prova mostra a sombra certa")


@pytest.mark.parametrize("name, content", [("prova.txt", b"x"), ("prova.png", b"not a picture at all, just text")])
def test_an_empty_or_broken_proof_is_refused(tmp_path: Path, name: str, content: bytes) -> None:
    proof = tmp_path / name
    proof.write_bytes(content)
    assert _closed_item(tmp_path / "work", proof) == "proof_needed"


def test_finish_refuses_when_the_proof_is_gone(tmp_path: Path) -> None:
    proof = tmp_path / "prova.txt"
    proof.write_text("12 testes passaram, nenhum falhou")
    root = tmp_path / "work"
    assert _closed_item(root, proof) == "ok"
    assert _code("finish", root) == "ok"
    next((root / "provas").iterdir()).unlink()
    assert _code("finish", root) == "proof_missing"


def test_a_state_without_a_record_asks_again_instead_of_crashing(tmp_path: Path) -> None:
    root = tmp_path / "work"
    _ws("start", root, "--name", "Jogo", "--style", "painterly", *GOAL)
    state = json.loads((root / "estado.json").read_text(encoding="utf-8"))
    del state["stages"][0]["seen"]
    (root / "estado.json").write_text(json.dumps(state), encoding="utf-8")
    assert _code("next", root) == "ok"
    state["stages"][0]["notes"] = "broken"
    (root / "estado.json").write_text(json.dumps(state), encoding="utf-8")
    assert _code("next", root) == "bad_state"


def test_a_protected_feature_has_to_be_looked_at_again(tmp_path: Path) -> None:
    root, shots = tmp_path / "work", tmp_path / "shots"
    _picture(shots / "lago.png")
    _ws("start", root, "--name", "Jogo", "--style", "painterly", *GOAL)
    _ws("add", root, shots)
    assert _code("protect", root, "reflexo na agua", "--scene", "rio") == "unknown_scene"
    assert _code("protect", root, "reflexo na agua", "--scene", "lago") == "ok"
    _ws("stage", root, "otimizar", "--unfinished", "so testando o recurso protegido")
    _ws("add", root, shots)

    def step() -> str:
        return next(s for s in _ws("status", root)[1]["steps"] if s["key"] == "protegidos")["status"]

    assert step() == "falta"
    assert _code("skip", root, "protegidos", "--note", "nao quero olhar o reflexo agora") == "cannot_skip"
    assert _code("kept", root, "reflexo na agua", "--removed", "--note", "desligado no preset baixo") == "note_needed"
    assert _code("kept", root, "reflexo na agua", "--note", "continua igual ao de antes") == "ok"
    assert step() == "feito"
    _picture(root / "01-otimizar" / "capturas" / "lago.png", (10, 10, 10))  # a new capture asks for a new look
    assert step() == "falta"


def _pair(tmp_path: Path) -> tuple[Path, Path]:
    base = np.random.default_rng(1).integers(40, 160, (180, 320, 3)).astype(np.uint8)
    for name, value in (("before", 0), ("after", 255)):
        picture = base.copy()
        picture[:30, 100:220] = value
        (tmp_path / name).mkdir()
        Image.fromarray(picture).save(tmp_path / name / "s.png")
    return tmp_path / "before", tmp_path / "after"


def test_comparing_folders_twice_keeps_the_first_and_honours_ignored_areas(tmp_path: Path) -> None:
    before, after = _pair(tmp_path)
    out = tmp_path / "out"
    run_cli(["--compare-dirs", before, after, "--out-dir", out], expect_json=False)
    first = (out / "compare.md").read_text(encoding="utf-8")
    assert "quase preto" in first and "100000%" not in first
    run_cli(["--compare-dirs", before, after, "--out-dir", out, "--exclude-rect", "0,0,100,20"], expect_json=False)
    assert (out / "compare.md").read_text(encoding="utf-8") == first
    assert "Nenhuma área mudou" in (out / "compare_1.md").read_text(encoding="utf-8")
    if os.name == "posix":
        assert (out / "compare.json").stat().st_mode & 0o777 == (out / "compare.md").stat().st_mode & 0o777


def test_alerts_of_two_different_shots_are_not_called_resolved() -> None:
    from via.batch import markdown

    row = {"scene": "s", "comparability": "not_matched", "deltas_shown": True, "metrics": {}, "camera_vouched": True,
           "new_alerts": {}, "resolved_alerts": {"SHP-HALO": "P1"}, "changed_alerts": {}, "pair_notes": {}, "alerts_comparable": False}
    text = markdown({"same_camera_declared": True, "scenes": [row], "errors": {}, "only_before": [], "only_after": []})
    assert "não quer dizer que foi corrigido" in text and "Alertas que sumiram" not in text
    assert "compara a estrutura" in text


def test_plan_does_not_run_the_comparison(tmp_path: Path) -> None:
    before, after = _pair(tmp_path)
    out = tmp_path / "out"
    done = run_cli(["--compare-dirs", before, after, "--plan", "--out-dir", out])
    assert done.payload["error"]["code"] == "unsupported_option" and not out.exists()


def test_noise_on_a_small_picture_is_never_high_confidence(tmp_path: Path) -> None:
    path = tmp_path / "noise.png"
    Image.fromarray(np.random.default_rng(3).integers(60, 200, (200, 200, 3)).astype(np.uint8)).save(path)
    result = run_cli([path, "--style", "photorealistic", "--json"]).payload["results"][0]
    noise = next(d for d in result["diagnostics"]["probable_diagnoses"] if d["id"] == "SHP-NOISE")
    assert noise["confidence"]["level"] == "Low"
    said = run_cli([path, "--style", "photorealistic", "--answer"]).payload["answer_contract"]["unconfirmed"]
    assert any("SHP-NOISE" in line and "too small" in line for line in said)


def test_frames_without_motion_refuse_what_they_would_ignore(tmp_path: Path) -> None:
    frames = tmp_path / "frames"
    for n in range(4):
        _picture(frames / f"f{n}.png", (n * 40, 90, 90), (64, 64))
    for flags in (["--crop", "10,0,0,0"], ["--exclude-rect", "0,0,10,10"], ["--report", tmp_path / "r.json"]):
        assert run_cli(["--frames", frames, *flags]).payload["error"]["code"] == "unsupported_option", flags
    stamps = tmp_path / "t.csv"
    stamps.write_text("timestamp_ms\n0\n16.6\nnan\n50\n")
    assert run_cli(["--frames", frames, "--motion", "--timestamps", stamps]).payload["error"]["code"] == "bad_timestamps"


def test_the_full_manual_names_every_option() -> None:
    manual = (ROOT / "references" / "full_manual.md").read_text(encoding="utf-8")
    flags = [f for action in _build_parser()._actions for f in action.option_strings[:1] if f.startswith("--") and f != "--help"]
    assert [f for f in flags if not re.search(re.escape(f) + r"(?![a-z0-9-])", manual)] == []


def test_a_removed_feature_is_looked_at_again_on_a_new_capture(tmp_path: Path) -> None:
    root, shots = tmp_path / "work", tmp_path / "shots"
    _picture(shots / "lago.png")
    _ws("start", root, "--name", "Jogo", "--style", "painterly", *GOAL)
    _ws("add", root, shots)
    _ws("protect", root, "reflexo na agua", "--scene", "lago")
    _ws("stage", root, "otimizar", "--unfinished", "so testando o recurso retirado")
    removed = ["kept", root, "reflexo na agua", "--removed", "--person", "pode desligar o reflexo sim", "--note", "desligado no preset baixo"]
    assert _code(*removed) == "no_captures"
    _ws("add", root, shots)
    assert _code(*removed) == "ok"

    def step() -> str:
        return next(s for s in _ws("status", root)[1]["steps"] if s["key"] == "protegidos")["status"]

    assert step() == "feito"
    _picture(root / "01-otimizar" / "capturas" / "lago.png", (10, 10, 10))
    assert step() == "falta"


def test_reports_that_cannot_prove_the_shot_say_so() -> None:
    from via.batch import markdown

    row = {"scene": "s", "comparability": None, "deltas_shown": True, "metrics": {}, "camera_vouched": False,
           "new_alerts": {}, "resolved_alerts": {"SHP-HALO": "P1"}, "changed_alerts": {}, "pair_notes": {}, "alerts_comparable": True}
    result = {"same_camera_declared": False, "scenes": [row], "errors": {}, "only_before": [], "only_after": []}
    assert "sem conferir se é a mesma cena" in markdown(result)
    row["camera_vouched"] = True
    assert "sem conferir se é a mesma cena" not in markdown({**result, "same_camera_declared": True})


def test_two_runs_at_once_never_share_a_name(tmp_path: Path) -> None:
    from via.batch import run_suffix

    assert [run_suffix(tmp_path / "out", ["s"], False) for _ in range(3)] == ["", "_1", "_2"]
    before, after = _pair(tmp_path)
    out = tmp_path / "shared"
    command = [sys.executable, str(ROOT / "scripts" / "analyze_visual_inference.py"), "--compare-dirs", str(before), str(after), "--out-dir", str(out)]
    running = [subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for _ in range(3)]
    assert [p.wait(timeout=300) for p in running] == [0] * 3
    tables = sorted(out.glob("compare*.md"))
    assert [t.name for t in tables] == ["compare.md", "compare_1.md", "compare_2.md"] and all(t.stat().st_size for t in tables)


def test_a_failed_comparison_leaves_no_empty_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from via import batch

    def stop(task):
        raise KeyboardInterrupt

    monkeypatch.setattr(batch, "_compare_pair", stop)
    before, after = _pair(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        batch.compare_dirs(before, after, passthrough=[], same_camera=False, scene=None, out_dir=tmp_path / "out", auto_regions=False)
    assert list((tmp_path / "out").glob("compare*")) == []
