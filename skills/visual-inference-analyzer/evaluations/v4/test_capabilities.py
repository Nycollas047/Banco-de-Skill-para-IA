"""VIA 4 foundation: the registry describes the tools and really decides which ones run and load."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from fixtures.synthetic_generators import make_rich_scene
from fixtures.test_helpers import PROJECT_ROOT, SCRIPTS_DIR, run_cli
from via.capabilities import registry
from via.core import ValidationError

SCHEMA = json.loads((PROJECT_ROOT / "references" / "capability-registry-schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scenes(tmp_path_factory) -> list[Path]:
    folder = tmp_path_factory.mktemp("cap")
    paths = []
    for name, seed in (("a.png", 42), ("b.png", 43)):
        make_rich_scene(320, 180, seed=seed).save(folder / name)
        paths.append(folder / name)
    return paths


def _check(value, rule: dict, where: str) -> None:
    """The small subset of JSON Schema used by the capability schema (no extra dependency)."""
    if "type" in rule:
        expected = {"object": dict, "array": list, "string": str, "boolean": bool}[rule["type"]]
        assert isinstance(value, expected), where
    if "enum" in rule:
        assert value in rule["enum"], f"{where}: {value!r}"
    if "pattern" in rule:
        assert re.search(rule["pattern"], value), f"{where}: {value!r}"
    assert len(value) >= rule.get("minLength", 0) if isinstance(value, str) else True, where
    if isinstance(value, list):
        assert len(value) >= rule.get("minItems", 0), where
        for index, item in enumerate(value):
            _check(item, rule.get("items", {}), f"{where}[{index}]")


def test_every_capability_matches_the_schema() -> None:
    rows = registry.describe()
    assert len({row["name"] for row in rows}) == len(rows)
    for row in rows:
        assert set(SCHEMA["required"]) <= set(row), row["name"]
        assert set(row) <= set(SCHEMA["properties"]), row["name"]
        for key, value in row.items():
            _check(value, SCHEMA["properties"][key], f"{row['name']}.{key}")
    json.dumps(rows, allow_nan=False)


def test_every_runner_can_be_loaded() -> None:
    for cap in registry.CAPABILITIES:
        if registry.missing_requirements(cap):
            # FFmpeg is optional: without it the capability must refuse, not break.
            with pytest.raises(ValidationError) as error:
                registry.load(cap.name)
            assert error.value.code == "capability_unavailable", cap.name
        else:
            assert callable(registry.load(cap.name)), cap.name


def test_analyzer_names_come_from_the_registry() -> None:
    assert registry.selectable_names() == (
        "spatial", "photometric", "sharpness", "fidelity", "roi", "color", "hdr", "edge", "frequency", "tone", "chroma", "ssim",
        "integrity", "structure", "vignette", "look"
    )
    assert set(registry.default_names()) == set(registry.selectable_names()) - {"hdr", "edge", "frequency", "tone", "chroma", "ssim", "integrity", "structure", "vignette", "look"}


def test_spatial_runs_before_photometric() -> None:
    names = [cap.name for cap in registry.CAPABILITIES]
    assert names.index("spatial") < names.index("photometric")


def test_plan_explains_each_capability_once() -> None:
    plan = registry.plan(requested=set(registry.default_names()), all_requested=True, image_count=1)
    groups = [set(plan.selected), set(plan.conditional), set(plan.skipped)]
    assert sum(map(len, groups)) == len(registry.CAPABILITIES)
    assert set().union(*groups) == {cap.name for cap in registry.CAPABILITIES}
    assert "spatial" in plan.selected and "input_quality" in plan.selected
    assert "hdr" in plan.conditional
    assert "two or more images" in plan.skipped["fidelity"]
    assert "--fps-csv" in plan.skipped["fps"]


def test_plan_follows_inputs_and_options() -> None:
    plan = registry.plan(requested={"color"}, all_requested=False, image_count=2, has_fps_csv=True, roi_off=True)
    assert set(plan.selected) == {"input_quality", "color", "fps"}
    assert not plan.conditional
    frames = registry.plan(requested=set(), all_requested=True, has_frames=True)
    assert set(frames.selected) == {"temporal"}


def test_unavailable_capability_is_skipped_and_refused(monkeypatch) -> None:
    broken = replace(registry.get("color"), requirements=("module:not_installed_anywhere",))
    monkeypatch.setattr(registry, "CAPABILITIES", tuple(broken if c.name == "color" else c for c in registry.CAPABILITIES))
    monkeypatch.setitem(registry._BY_NAME, "color", broken)
    plan = registry.plan(requested={"color"}, all_requested=False, image_count=1)
    assert plan.skipped["color"] == "unavailable, needs module:not_installed_anywhere"
    with pytest.raises(ValidationError) as err:
        registry.load("color")
    assert err.value.code == "capability_unavailable"


def _loaded_modules(argv: list[str]) -> set[str]:
    """Run the real entry script in a fresh process and report which via modules it imported."""
    probe = (
        "import contextlib, io, json, runpy, sys\n"
        f"sys.argv = ['x'] + {argv!r}\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    try:\n"
        f"        runpy.run_path({str(SCRIPTS_DIR / 'analyze_visual_inference.py')!r}, run_name='__main__')\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code == 0\n"
        "print(json.dumps([m for m in sys.modules if m.startswith('via')]))\n"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    return set(json.loads(proc.stdout.splitlines()[-1]))


def test_only_selected_analyzers_are_imported(scenes) -> None:
    loaded = _loaded_modules([str(scenes[0]), "--analyzers", "color", "--json"])
    assert "via.analyzers.color" in loaded
    for name in ("spatial", "sharpness", "photometric", "fidelity", "comparability", "hdr", "fps",
                 "radiology", "multiscene", "temporal"):
        assert f"via.analyzers.{name}" not in loaded, name
    assert "via.render" not in loaded


def test_cli_lists_capabilities_without_input() -> None:
    res = run_cli(["--list-capabilities"])
    assert res.returncode == 0, res.stderr
    assert {row["name"] for row in res.payload["capabilities"]} == {c.name for c in registry.CAPABILITIES}


def test_cli_plan_opens_no_file() -> None:
    res = run_cli(["does-not-exist.png", "--analyzers", "color", "--plan"])
    assert res.returncode == 0, res.stderr
    plan = res.payload["plan"]
    assert set(plan["selected"]) == {"input_quality", "color"}
    assert plan["skipped"]["spatial"] == "not in --analyzers"


def test_cli_plan_matches_what_runs(scenes) -> None:
    argv = [*scenes, "--analyzers", "photometric,fidelity"]
    plan = run_cli([*argv, "--plan"]).payload["plan"]
    result = run_cli([*argv, "--json"]).payload["results"][1]
    assert set(plan["selected"]) == {"input_quality", "photometric", "fidelity"}
    assert "tonal_and_light" in result and "pixel_diff_vs_ref" in result
    assert "color" not in result and "oversharpening" not in result


def test_cli_plan_reports_bad_analyzer_as_json() -> None:
    res = run_cli(["x.png", "--analyzers", "nope", "--plan"])
    assert res.returncode == 1
    assert res.payload["error"]["code"] == "invalid_analyzers"
