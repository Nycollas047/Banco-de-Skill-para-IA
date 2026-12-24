#!/usr/bin/env python3
"""
Visual Inference Analyzer (Pure NumPy + Pillow)

Thin backward-compatible CLI wrapper around the modular `via` package.
Re-exports core and analyzer functions for direct unit testing while keeping
`via.render` strictly lazy-imported until visual overlays are requested.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

# Ensure `scripts/` is on sys.path when invoked directly as a script
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from via import __version__  # noqa: E402
from via.analyzers import (  # noqa: E402
    dilate_3x3,
    gaussian_blur,
    gaussian_blur_1d,
    laplacian_response,
    local_max_5x5,
    local_min_max_3x3,
    sobel_gradients,
)
from via.cli import main  # noqa: E402
from via.core import (  # noqa: E402
    FeatureCache,
    ImageLoadError,
    OutputWriteError,
    VIAError,
    ValidationError,
    apply_pct_crop,
    atomic_save_png,
    atomic_write_json,
    auto_trim_black_bars,
    compute_target_size,
    dumps_strict_json,
    letterbox_to_size,
    load_and_prepare_image,
    parse_analysis_width,
    parse_crop,
    parse_grid,
    parse_max_megapixels,
    parse_roi_spec,
    prepare_image,
    resize_image_safe,
    resolve_output_path,
    to_luma,
)
from via.diagnostics import build_diagnostics  # noqa: E402

_LAZY_RENDER_EXPORTS = {
    "load_font",
    "render_binary_entropy",
    "render_diff_map",
    "render_heatmap",
    "render_keypoints",
    "render_light_flow",
    "render_roi_overlay",
    "render_zoom_crop",
}


# Analyzer re-exports load on first access, so running the CLI imports only what the request selects.
_LAZY_ANALYZER_EXPORTS = {
    name: f"via.analyzers.{module}"
    for module, names in {
        "fidelity": (
            "check_geometric_parity", "compute_pixel_diff", "compute_relative_inference",
            "compute_ssim_lite", "evaluate_oversharpening_warnings",
        ),
        "photometric": ("compute_light_entropy_color", "otsu_threshold", "otsu_threshold_detailed"),
        "sharpness": (
            "compute_edge_coherence", "compute_oversharpening", "estimate_noise_sigma",
            "map_hotspot_to_native",
        ),
        "spatial": (
            "TIER_THRESHOLDS", "TIERS", "classify_tier", "compute_interest_points_per_mp",
            "compute_roi_analysis", "compute_spatial_grid", "detect_interest_points",
        ),
    }.items()
    for name in names
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_RENDER_EXPORTS:
        from via import render

        return getattr(render, name)
    if name in _LAZY_ANALYZER_EXPORTS:
        return getattr(importlib.import_module(_LAZY_ANALYZER_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "TIERS",
    "TIER_THRESHOLDS",
    "FeatureCache",
    "VIAError",
    "ValidationError",
    "ImageLoadError",
    "OutputWriteError",
    "apply_pct_crop",
    "atomic_save_png",
    "atomic_write_json",
    "auto_trim_black_bars",
    "build_diagnostics",
    "check_geometric_parity",
    "classify_tier",
    "compute_edge_coherence",
    "compute_interest_points_per_mp",
    "compute_light_entropy_color",
    "compute_oversharpening",
    "compute_pixel_diff",
    "compute_relative_inference",
    "compute_roi_analysis",
    "compute_spatial_grid",
    "compute_ssim_lite",
    "compute_target_size",
    "detect_interest_points",
    "dilate_3x3",
    "dumps_strict_json",
    "estimate_noise_sigma",
    "evaluate_oversharpening_warnings",
    "gaussian_blur",
    "gaussian_blur_1d",
    "laplacian_response",
    "letterbox_to_size",
    "load_and_prepare_image",
    "local_max_5x5",
    "local_min_max_3x3",
    "main",
    "map_hotspot_to_native",
    "otsu_threshold",
    "otsu_threshold_detailed",
    "parse_analysis_width",
    "parse_crop",
    "parse_grid",
    "parse_max_megapixels",
    "parse_roi_spec",
    "prepare_image",
    "resize_image_safe",
    "resolve_output_path",
    "sobel_gradients",
    "to_luma",
]


if __name__ == "__main__":
    raise SystemExit(main())
