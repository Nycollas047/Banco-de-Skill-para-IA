"""The grid map keeps the colour of each tier, whatever colour the picture has under it."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from fixtures.test_helpers import run_cli
from via.visualization.video_maps import panel_view

_PANEL_W = 290  # the summary panel at the left of the saved map


@pytest.mark.parametrize("colour", [(0, 200, 220), (200, 40, 30), (40, 160, 40)])
def test_an_empty_cell_is_drawn_neutral_over_any_colour(tmp_path, colour):
    picture = tmp_path / "flat.png"
    Image.fromarray(np.full((360, 640, 3), colour, np.uint8)).save(picture)
    res = run_cli([picture, "--maps", "heatmap", "--out-dir", tmp_path / "out", "--json"])
    assert res.returncode == 0, res.stdout
    saved = np.asarray(Image.open(next((tmp_path / "out").glob("*heatmap*.png"))).convert("RGB")).astype(int)
    pixel = saved[30, _PANEL_W + 30]  # inside the first cell, under its figure: "Pouco Visível" is near white
    assert pixel.max() - pixel.min() <= 10, pixel


def test_the_video_panel_grid_is_drawn_over_gray_too():
    frame = np.full((180, 320, 3), (0, 200, 220), np.uint8)
    view, _numbers = panel_view("heatmap", frame, cut=128, grid=(16, 9))
    pixel = view[10, 10].astype(int)
    assert pixel.max() - pixel.min() <= 10, pixel
