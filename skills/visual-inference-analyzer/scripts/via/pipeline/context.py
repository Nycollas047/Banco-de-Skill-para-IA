"""State passed between the steps of one run."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from via.capabilities.registry import Plan
from via.core import FeatureCache


@dataclass
class RunOptions:
    """Command-line arguments plus the values already parsed and validated from them."""

    args: argparse.Namespace
    analyzers: set[str]
    plan: Plan
    grid: tuple[int, int]
    analysis_width: int
    max_megapixels: float
    crop_pct: tuple[float, float, float, float] | None
    exclude_rects_pct: list[tuple[float, float, float, float]]
    neutral_sample: tuple[str, tuple[float, ...]] | None
    roi_mode: str
    roi_box_pct: tuple[float, float, float, float] | None
    requested_maps: set[str]
    colormap: str
    edge_operator: str
    edge_thresholds: tuple[float, float]
    register: bool
    regions: list[dict[str, Any]] | None
    goals: dict[str, Any] | None = None
    source_lossy: bool = False


@dataclass
class Reference:
    """What Mode B keeps from the first image while later ones stream past."""

    viewport_size: tuple[int, int] | None = None
    target_size: tuple[int, int] | None = None
    arr: np.ndarray | None = None
    luma: np.ndarray | None = None
    edges: np.ndarray | None = None
    frequency: dict[str, Any] | None = None
    tone: dict[str, Any] | None = None
    chroma: dict[str, Any] | None = None
    rgb: np.ndarray | None = None
    vignette: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    sunset_look: tuple[float, float, float | None] | None = None


@dataclass
class ImageContext:
    """One image while it is analysed. Dropped as a whole afterwards to free its buffers."""

    options: RunOptions
    reference: Reference
    index: int
    path: Path
    mode: str
    prep_meta: dict[str, Any]
    viewport_img: Image.Image
    work_img: Image.Image
    arr: np.ndarray
    cache: FeatureCache
    exclude_mask: np.ndarray | None
    metrics: dict[str, Any]
    warnings: list[str]
    parity: dict[str, Any] | None = None
    diff_allowed: bool = False
    cells_matrix: list[list[dict[str, Any]]] | None = None
    interest_points: np.ndarray = field(default_factory=lambda: np.empty((0, 3), dtype=np.float32))
    otsu_threshold: int = 128
    sparse_pct: float | None = None
    pixel_diff_map: np.ndarray | None = None
    banding_mask: np.ndarray | None = None
    edge_data: dict[str, Any] | None = None
    region_masks: dict[str, np.ndarray] | None = None
    color_diff: dict[str, Any] | None = None
    ssim_data: dict[str, Any] | None = None
    structure_data: dict[str, Any] | None = None
    look_layers: dict[str, np.ndarray] | None = None
    pair: Any = None  # pipeline.pairs.AlignedPair once a transform has been applied
    verdict: dict[str, Any] | None = None
