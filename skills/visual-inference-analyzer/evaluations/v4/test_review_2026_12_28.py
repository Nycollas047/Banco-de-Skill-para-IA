"""The three problems an automated review found in 5.10.0 on 2026-12-28."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from via.core import ValidationError  # noqa: E402
from via.scene_tools import depth  # noqa: E402
from via.workspace import STATE, Workspace, start  # noqa: E402


def _workspace(tmp_path: Path) -> Path:
    root = tmp_path / "work"
    start(root, "Teste", "conferir o caminho das etapas", "low_poly")
    return root


@pytest.mark.parametrize("folder", ["../outside", "ABSOLUTE", ".", None])
def test_a_stage_pointing_outside_the_workspace_is_refused(tmp_path: Path, folder: str | None) -> None:
    root = _workspace(tmp_path)
    state = json.loads((root / STATE).read_text(encoding="utf-8"))
    state["stages"][0]["folder"] = str(tmp_path / "outside") if folder == "ABSOLUTE" else folder
    (root / STATE).write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValidationError) as caught:
        Workspace.open(root)
    assert caught.value.code == "outside_workspace"
    assert not (tmp_path / "outside").exists()


def test_a_link_leading_outside_the_workspace_is_refused(tmp_path: Path) -> None:
    root = _workspace(tmp_path)
    victim = tmp_path / "victim.md"
    victim.write_text("keep", encoding="utf-8")
    sheet = next(root.glob("*/ETAPA.md"))
    sheet.unlink()
    try:
        sheet.symlink_to(victim)
    except OSError:
        pytest.skip("this system does not allow symbolic links")
    with pytest.raises(ValidationError) as caught:
        Workspace.open(root)
    assert caught.value.code == "outside_workspace"
    assert victim.read_text(encoding="utf-8") == "keep"


def _floor(tmp_path: Path, holes: slice | None = None, value: float = np.nan, columns: slice = slice(None)) -> str:
    """A flat floor seen in perspective with standard depth, near 0.1 and far 100."""
    rows = np.arange(200)
    z = 1.0 / np.maximum(0.001 * rows + 0.02, 1e-3)
    raw = (100.0 - 0.1 * 100.0 / z) / (100.0 - 0.1)
    values = np.repeat(raw[:, None], 300, axis=1).astype(np.float32)
    if holes is not None:
        values[holes, columns] = value
    np.save(tmp_path / "depth.npy", values)
    return str(tmp_path / "depth.npy")


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("layout", ["standard", "reversed", "linear"])
def test_invalid_depth_never_breaks_the_answer(tmp_path: Path, value: float, layout: str) -> None:
    for holes in (slice(155, 175), slice(160, 162), slice(0, 200)):
        found = depth(_floor(tmp_path, holes, value), 50, 80, 20, 0.1, 100, layout)
        json.dumps(found, allow_nan=False)
    assert found["state"] == "unknown" and "invalid" in found["reason"]


def test_a_few_holes_keep_the_measurement_and_say_so(tmp_path: Path) -> None:
    whole = depth(_floor(tmp_path), 50, 80, 20, 0.1, 100, "standard")
    holed = depth(_floor(tmp_path, slice(165, 170), np.nan, slice(140, 150)), 50, 80, 20, 0.1, 100, "standard")
    assert holed["state"] == whole["state"] == "touching" and holed["invalid_samples_ignored"] == 50
    assert "invalid_samples_ignored" not in whole


@pytest.mark.parametrize("extra", [["--check-hdr"], ["--hdr-samples", "60"]])
def test_probe_only_refuses_hdr_options(extra: list[str]) -> None:
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "analyze_visual_inference.py"), "--video", "any.mp4", "--probe-only", *extra],
        capture_output=True, text=True, timeout=60)
    assert done.returncode == 1 and json.loads(done.stdout)["error"]["code"] == "video_exclusive"


def test_shading_finds_flat_areas_and_keeps_fine_detail(tmp_path):
    """Left half flat, right half one-pixel noise: only the left can be shaded more coarsely."""
    from via.scene_tools import shading

    rng = np.random.default_rng(0)
    picture = np.full((128, 256, 3), 120, np.uint8)
    picture[:, 128:] = rng.integers(0, 255, (128, 128, 1))
    result = shading(picture, "strict", None, str(tmp_path / "p.png"))
    assert result["tiles_pct"]["1x1"] == 50.0 and result["tiles_pct"]["2x2"] == 50.0
    assert result["pixel_shading_not_needed_pct"] == 37.5
    assert all(cell["x_pct"] < 50 for cell in result["spare_work_at"])
    assert "milliseconds or FPS" in result["cannot_say"]
    preview = np.asarray(Image.open(tmp_path / "p.png").convert("RGB"))
    assert np.abs(preview[:, :128].astype(int) - 120).max() <= 1 and np.array_equal(preview[:, 128:], picture[:, 128:])


def test_shading_reads_the_direction_of_stripes():
    from via.scene_tools import shading

    picture = np.full((128, 128, 3), 60, np.uint8)
    picture[:, ::2] = 200
    assert shading(picture, "strict", None, None)["tiles_pct"]["1x2"] == 100.0
    assert shading(picture.transpose(1, 0, 2), "strict", None, None)["tiles_pct"]["2x1"] == 100.0
