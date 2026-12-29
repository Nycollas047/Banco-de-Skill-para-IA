"""Wave 1 & Wave 2 Calibration ("Gabarito") Test Suite — Proposal item 3.7.

Deterministic synthetic ground-truth tests verifying:
- 1.1: Dense full-frame auto ROI inconclusive (<10% bg, no extreme ratios) vs normal focal ROI
- 1.2: Style-aware halo alert (pixel_art, cel_npr, painterly require 3x zoom confirmation)
- 1.3: Gaussian blur ladder (0.0, 0.3, 0.6, 1.0, 1.5 px) + minimalist flat guard
- 1.4: Gaussian noise ladder (sigma 0, 2, 4, 7, 10, 14) + fine texture control (no false halo/noise)
- 1.5: Intentional dark silhouette (high P99-P01, low P95-P05) vs crushed broken gamma
- 1.6: --exclude-rect HUD/webcam masking vs manually cropped HUD-free baseline
- 2.1: Exact color count, dominant palette, smooth vs 4-bit/step banded gradient, lossy JPEG warning
- 2.2: Synthetic PresentMon, CapFrameX, and MangoHud CSV logs via --fps-csv
- 2.3: Synthetic 16-bit PQ/BT.2020 PNG (real cICP/cLLi chunks) vs 8-bit SDR PNG
- 3.5: Epistemic certainty tags (measured/probable/unmeasurable) on alerts (pt & en)
- 3.6: Mandatory approval gate rule present in SKILL.md
- 4.1: Camera EXIF extraction (ISO, exposure, f-number, focal length, model) & diagnostic context
- Wave 2 E2E: --auto-align, --neutral-sample, --multiscene-targets, --radiograph
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from calibration.calibration_fixtures import (
    add_hud_rect_overlay,
    apply_gaussian_blur,
    apply_gaussian_noise,
    build_known_frametimes_ms,
    make_banded_4bit_gradient_image,
    make_clean_textured_scene,
    make_crushed_broken_gamma_scene,
    make_dark_silhouette_scene,
    make_dense_fullframe_scene,
    make_exact_palette_image,
    make_fine_texture_control_scene,
    make_focal_subject_scene,
    make_minimalist_flat_scene,
    make_smooth_gradient_image,
    make_subtle_step_banded_gradient,
    save_16bit_pq_bt2020_png,
    save_exif_camera_jpeg,
    write_capframex_csv,
    write_mangohud_csv,
    write_presentmon_csv,
)
from fixtures.synthetic_generators import (
    STYLE_GENERATORS,
    apply_camera_shift,
    apply_unsharp_halo,
    make_checkerboard_image,
    make_coherent_stripes_image,
    make_rich_scene,
    make_uniform_image,
    save_16bit_gradient_png,
)
from fixtures.test_helpers import (
    PROJECT_ROOT,
    assert_no_traceback,
    assert_strict_json,
    is_elevated_risk,
    is_low_risk,
    run_cli,
)


VALID_EPISTEMIC_STATUSES = {"measured", "probable", "unmeasurable"}
PT_EPISTEMIC_LABELS = {"medido", "provável", "não deu para medir"}
EN_EPISTEMIC_LABELS = {"measured", "probable", "unmeasurable"}


# ---------------------------------------------------------------------------
# 1.1 Auto ROI: Dense full-frame inconclusive vs Normal focal valid
# ---------------------------------------------------------------------------


def test_1_1_dense_fullframe_roi_inconclusive_and_focal_valid(tmp_path: Path) -> None:
    """Dense full-frame scene (<10% bg) must return roi_status='inconclusive' and null ratios;
    a normal focal scene must still produce a valid ROI with finite ratio."""
    p_dense = tmp_path / "dense_fullframe.png"
    p_focal = tmp_path / "focal_subject.png"
    make_dense_fullframe_scene(640, 360, seed=101).save(p_dense)
    make_focal_subject_scene(640, 360).save(p_focal)

    res_dense = run_cli([p_dense, "--roi", "auto", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_dense.returncode == 0, res_dense.stderr
    assert_strict_json(res_dense.payload)
    roi_dense = res_dense.payload["results"][0]["roi"]

    assert roi_dense["bg_area_pct"] < 10.0, f"Expected <10% bg on dense scene, got {roi_dense}"
    assert roi_dense["roi_status"] == "inconclusive"
    assert roi_dense["roi_vs_bg_valid"] is False
    assert roi_dense["roi_inconclusive_reason"] == "insufficient_background_area"
    deltas = roi_dense["roi_vs_bg_deltas"]
    for key in ("detail_density_ratio", "luma_contrast_delta", "saturation_delta", "warmth_delta", "sharpness_delta"):
        assert deltas[key] is None, f"Inconclusive ROI must null out {key}, got {deltas}"

    # Verify text output + ROI overlay rendering do not crash when ratios are None
    out_dir = tmp_path / "dense_maps"
    res_dense_txt = run_cli(
        [p_dense, "--roi", "auto", "--out-dir", out_dir, "--maps", "roi", "--analysis-width", "0"],
        expect_json=False,
    )
    assert res_dense_txt.returncode == 0, res_dense_txt.stderr
    assert_no_traceback(res_dense_txt)

    # Normal focal subject must produce a valid ROI
    res_focal = run_cli([p_focal, "--roi", "auto", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_focal.returncode == 0, res_focal.stderr
    roi_focal = res_focal.payload["results"][0]["roi"]

    assert roi_focal["roi_status"] == "valid", f"Expected valid ROI on focal scene: {roi_focal}"
    assert roi_focal["roi_vs_bg_valid"] is True
    assert roi_focal["bg_area_pct"] >= 10.0
    ratio = roi_focal["roi_vs_bg_deltas"]["detail_density_ratio"]
    assert ratio is not None and math.isfinite(float(ratio)) and float(ratio) > 1.0


# ---------------------------------------------------------------------------
# 1.2 Style-aware halo alert (pixel_art, cel_npr, painterly)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style_name", ["pixel_art", "cel_npr", "painterly"])
def test_1_2_stylized_halo_requires_zoom_verification(tmp_path: Path, style_name: str) -> None:
    """pixel_art, cel_npr, and painterly crisp edges must not false-alert, and even strong UnsharpMask
    must downgrade SHP-HALO to zoom verification rather than an automatic P1 defect verdict."""
    clean_img = STYLE_GENERATORS[style_name](640, 360)
    halo_img = apply_unsharp_halo(clean_img, radius=2.8, percent=480, threshold=0)

    p_clean = tmp_path / f"{style_name}_clean.png"
    p_halo = tmp_path / f"{style_name}_halo.png"
    clean_img.save(p_clean)
    halo_img.save(p_halo)

    res_clean = run_cli([p_clean, "--style", style_name, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_clean.returncode == 0, res_clean.stderr
    clean_item = res_clean.payload["results"][0]
    assert is_low_risk(clean_item["oversharpening"]["risk_level"])
    clean_halos = [d for d in clean_item["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-HALO"]
    assert not clean_halos, f"Clean {style_name} should not emit SHP-HALO: {clean_halos}"

    res_halo = run_cli([p_halo, "--style", style_name, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_halo.returncode == 0, res_halo.stderr
    halo_item = res_halo.payload["results"][0]
    assert is_elevated_risk(halo_item["oversharpening"]["risk_level"])

    halo_diags = [d for d in halo_item["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-HALO"]
    assert len(halo_diags) == 1, f"Expected verification-gated SHP-HALO for {style_name}: {halo_diags}"
    diag = halo_diags[0]
    assert diag["severity"] == "P2", f"Stylized {style_name} must never auto-emit P0/P1 halo verdict: {diag}"
    assert diag.get("zoom_verification_required") is True
    assert diag.get("verdict_status") == "verification_required"
    alt_blob = " ".join(diag.get("alternative_explanations", [])).lower()
    assert any(tok in alt_blob for tok in ("pixel", "ink", "drawn", "brush"))
    assert any(tok in alt_blob for tok in ("compression", "jpeg", "video"))


def test_1_2_photorealistic_real_halo_keeps_p1_severity(tmp_path: Path) -> None:
    """Control check: photorealistic real UnsharpMask halo still emits P1 (not downgraded)."""
    p_halo = tmp_path / "photo_halo.png"
    apply_unsharp_halo(make_rich_scene(640, 360, seed=42), radius=2.5, percent=400, threshold=0).save(p_halo)

    res = run_cli([p_halo, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    halo_diags = [d for d in res.payload["results"][0]["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-HALO"]
    assert halo_diags and halo_diags[0]["severity"] in ("P0", "P1")


# ---------------------------------------------------------------------------
# 1.3 Gaussian blur ladder (0.0, 0.3, 0.6, 1.0, 1.5 px) + flat scene guard
# ---------------------------------------------------------------------------


def test_1_3_gaussian_blur_ladder_and_flat_guard(tmp_path: Path) -> None:
    """Verify blur sensitivity across 0.0 -> 1.5 px on a textured scene and non-detection on flat sky."""
    base = make_rich_scene(640, 360, seed=42)
    radii = (0.0, 0.3, 0.6, 1.0, 1.5)
    scores: list[float] = []
    widths: list[float] = []
    results_by_r: dict[float, dict[str, Any]] = {}

    for r in radii:
        p = tmp_path / f"blur_{r:.1f}.png"
        apply_gaussian_blur(base, r).save(p)
        res = run_cli([p, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
        assert res.returncode == 0, res.stderr
        assert_strict_json(res.payload)
        item = res.payload["results"][0]
        os_d = item["oversharpening"]
        results_by_r[r] = item
        scores.append(float(os_d["blur_score"]))
        widths.append(float(os_d["edge_transition_width_px"]))

    # Monotonic non-decreasing blur score & edge transition width across the ladder
    for i in range(len(radii) - 1):
        assert scores[i] <= scores[i + 1] + 1e-6, f"blur_score not monotonic: {dict(zip(radii, scores))}"
        assert widths[i] <= widths[i + 1] + 0.05, f"edge_transition_width_px not monotonic: {dict(zip(radii, widths))}"

    # 0.0 & 0.3 px: sharp baseline -> no blur
    assert results_by_r[0.0]["oversharpening"]["blur_detected"] is False
    assert results_by_r[0.0]["oversharpening"]["blur_level"] == "none"
    assert results_by_r[0.3]["oversharpening"]["blur_detected"] is False

    # 1.0 px: clearly detected with SHP-BLUR + mandatory alternative explanations
    os_10 = results_by_r[1.0]["oversharpening"]
    assert os_10["blur_detected"] is True
    assert os_10["blur_level"] in ("mild", "moderate", "severe")
    blur_diags_10 = [d for d in results_by_r[1.0]["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-BLUR"]
    assert blur_diags_10, f"Expected SHP-BLUR diagnosis at r=1.0px: {results_by_r[1.0]['diagnostics']['probable_diagnoses']}"
    alt_text = " ".join(blur_diags_10[0].get("alternative_explanations", [])).lower()
    assert any(k in alt_text for k in ("fog", "neblina", "haze"))
    assert any(k in alt_text for k in ("depth of field", "bokeh", "profundidade de campo"))
    assert any(k in alt_text for k in ("motion", "movimento"))

    # 1.5 px: strong/severe blur diagnosis (NOT mislabeled only as flat image!)
    os_15 = results_by_r[1.5]["oversharpening"]
    assert os_15["blur_detected"] is True
    assert os_15["blur_level"] in ("moderate", "severe")
    assert os_15["blur_score"] > os_10["blur_score"] + 15.0
    diag_ids_15 = [d.get("id") for d in results_by_r[1.5]["diagnostics"]["probable_diagnoses"]]
    assert "SHP-BLUR" in diag_ids_15, f"1.5px blur missed SHP-BLUR diagnosis: {diag_ids_15}"

    # Minimalist flat gradient control must NOT trigger false blur
    p_flat = tmp_path / "flat_minimalist.png"
    make_minimalist_flat_scene(640, 360).save(p_flat)
    res_flat = run_cli([p_flat, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_flat.returncode == 0, res_flat.stderr
    os_flat = res_flat.payload["results"][0]["oversharpening"]
    assert os_flat["blur_detected"] is False
    assert os_flat["blur_measurable"] is False


# ---------------------------------------------------------------------------
# 1.4 Gaussian noise ladder (sigma 0, 2, 4, 7, 10, 14) + fine texture control
# ---------------------------------------------------------------------------


def test_1_4_gaussian_noise_ladder_and_fine_texture_control(tmp_path: Path) -> None:
    """Verify noise-before-halo discounting (sigma=4 never triggers false halo), monotonic
    calibrated detection from weak (4) to high (14), and immunity on structured fine textures."""
    base = make_clean_textured_scene(640, 360)
    sigmas = (0, 2, 4, 7, 10, 14)
    iso_sigmas: list[float] = []
    by_sigma: dict[int, dict[str, Any]] = {}

    for sig in sigmas:
        p = tmp_path / f"noise_sigma_{sig}.png"
        apply_gaussian_noise(base, float(sig), seed=77).save(p)
        res = run_cli([p, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
        assert res.returncode == 0, res.stderr
        assert_strict_json(res.payload)
        item = res.payload["results"][0]
        by_sigma[sig] = item
        iso_sigmas.append(float(item["oversharpening"]["isotropic_noise_sigma_255"]))

        # NONE of the Gaussian noise ladder steps may trigger a false oversharpening halo!
        assert is_low_risk(item["oversharpening"]["risk_level"]), (
            f"Gaussian noise sigma={sig} falsely triggered oversharpening halo: {item['oversharpening']}"
        )
        halo_diags = [d for d in item["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-HALO"]
        assert not halo_diags, f"Gaussian noise sigma={sig} falsely emitted SHP-HALO: {halo_diags}"

    # Strictly increasing estimated isotropic sigma across 0 -> 2 -> 4 -> 7 -> 10 -> 14
    for i in range(len(sigmas) - 1):
        assert iso_sigmas[i] < iso_sigmas[i + 1], f"isotropic_noise_sigma_255 not strictly increasing: {dict(zip(sigmas, iso_sigmas))}"

    # Calibrated severity buckets
    assert by_sigma[0]["oversharpening"]["noise_detected"] is False
    assert by_sigma[0]["oversharpening"]["noise_level"] == "none"
    assert by_sigma[2]["oversharpening"]["noise_level"] == "none"

    # sigma=4: weak noise detected cleanly, zero false halo
    assert by_sigma[4]["oversharpening"]["noise_detected"] is True
    assert by_sigma[4]["oversharpening"]["noise_level"] == "low"
    assert any(d.get("id") == "SHP-NOISE" for d in by_sigma[4]["diagnostics"]["probable_diagnoses"])

    # sigma=7 & 10: moderate noise
    assert by_sigma[7]["oversharpening"]["noise_detected"] is True
    assert by_sigma[7]["oversharpening"]["noise_level"] == "moderate"
    assert by_sigma[10]["oversharpening"]["noise_detected"] is True
    assert by_sigma[10]["oversharpening"]["noise_level"] == "moderate"

    # sigma=14: high noise
    assert by_sigma[14]["oversharpening"]["noise_detected"] is True
    assert by_sigma[14]["oversharpening"]["noise_level"] == "high"
    assert any(d.get("id") == "SHP-NOISE" for d in by_sigma[14]["diagnostics"]["probable_diagnoses"])

    # Structured fine texture controls (grass/weave + diagonal stripes) must NOT be confused with isotropic noise
    for name, img in [
        ("fine_grass", make_fine_texture_control_scene(640, 360)),
        ("coherent_stripes", make_coherent_stripes_image(640, 360, period=10, angle_deg=25.0)),
    ]:
        p_tex = tmp_path / f"{name}.png"
        img.save(p_tex)
        res_tex = run_cli([p_tex, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
        assert res_tex.returncode == 0, res_tex.stderr
        os_t = res_tex.payload["results"][0]["oversharpening"]
        assert os_t["noise_detected"] is False, f"Fine texture '{name}' falsely flagged as isotropic noise: {os_t}"
        assert os_t["isotropic_noise_sigma_255"] < 2.0
        assert not [d for d in res_tex.payload["results"][0]["diagnostics"]["probable_diagnoses"] if d.get("id") == "SHP-NOISE"]


# ---------------------------------------------------------------------------
# 1.5 Intentional dark silhouette vs crushed broken gamma
# ---------------------------------------------------------------------------


def test_1_5_dark_silhouette_vs_broken_gamma(tmp_path: Path) -> None:
    """Intentional dark silhouette (high P99-P01, low P95-P05) must be recognized as possible artistic
    intent without PHO-FLAT condemnation; broken crushed gamma must still trigger flat/crushed alerts."""
    p_sil = tmp_path / "dark_silhouette.png"
    p_brk = tmp_path / "broken_gamma.png"
    make_dark_silhouette_scene(640, 360).save(p_sil)
    make_crushed_broken_gamma_scene(640, 360).save(p_brk)

    res_sil = run_cli([p_sil, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    res_brk = run_cli([p_brk, "--style", "photorealistic", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_sil.returncode == 0 and res_brk.returncode == 0

    item_sil = res_sil.payload["results"][0]
    tl_sil = item_sil["tonal_and_light"]
    assert tl_sil["effective_contrast_p95_p05"] < 0.15
    assert tl_sil["effective_contrast_p99_p01"] > 0.75
    assert tl_sil["bright_accent_pct"] >= 0.5
    assert tl_sil["dark_silhouette_candidate"] is True
    assert "low_contrast_flat" not in tl_sil["flags"]

    sil_diag_ids = [d.get("id") for d in item_sil["diagnostics"]["probable_diagnoses"]]
    sil_inf_ids = [i.get("id") for i in item_sil["diagnostics"]["perceptual_inferences"]]
    assert "PHO-FLAT" not in sil_diag_ids, f"Dark silhouette wrongly condemned as flat: {sil_diag_ids}"
    assert "INF-DARK-SILHOUETTE" in sil_inf_ids
    for d in item_sil["diagnostics"]["probable_diagnoses"]:
        if d.get("id") == "PHO-CRUSH":
            assert d["severity"] == "P2", f"Intentional dark silhouette PHO-CRUSH should be P2, got: {d}"

    item_brk = res_brk.payload["results"][0]
    tl_brk = item_brk["tonal_and_light"]
    assert tl_brk["effective_contrast_p95_p05"] < 0.20
    assert tl_brk["effective_contrast_p99_p01"] < 0.25
    assert tl_brk["dark_silhouette_candidate"] is False
    assert "crushed_blacks" in tl_brk["flags"]
    assert "low_contrast_flat" in tl_brk["flags"]
    brk_flat = [d for d in item_brk["diagnostics"]["probable_diagnoses"] if d.get("id") == "PHO-FLAT"]
    assert brk_flat and brk_flat[0]["severity"] == "P1"


# ---------------------------------------------------------------------------
# 1.6 Exclude rectangle (--exclude-rect) vs manually cropped HUD-free baseline
# ---------------------------------------------------------------------------


def test_1_6_exclude_rect_matches_cropped_hud_free(tmp_path: Path) -> None:
    """--exclude-rect over a bright HUD rectangle must recover contrast/entropy/clipping/spatial
    metrics closely matching the manually cropped HUD-free image."""
    scene = make_rich_scene(640, 360, seed=42)
    scene_hud = add_hud_rect_overlay(scene, 0.0, 0.0, 100.0, 20.0)

    p_hud = tmp_path / "with_hud.png"
    p_cropped = tmp_path / "cropped_hud_free.png"
    scene_hud.save(p_hud)
    # Manually crop out the exact top 20% (72 px)
    scene.crop((0, 72, 640, 360)).save(p_cropped)

    res_raw = run_cli([p_hud, "--json", "--no-overlay", "--analysis-width", "0"])
    res_ex = run_cli([p_hud, "--exclude-rect", "0,0,100,20", "--json", "--no-overlay", "--analysis-width", "0"])
    res_crop = run_cli([p_cropped, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_raw.returncode == 0 and res_ex.returncode == 0 and res_crop.returncode == 0

    raw = res_raw.payload["results"][0]
    ex = res_ex.payload["results"][0]
    cr = res_crop.payload["results"][0]

    # Confirm the HUD genuinely contaminated the unmasked run
    assert raw["tonal_and_light"]["blown_highlights_pct"] > 5.0
    assert raw["tonal_and_light"]["effective_contrast_p95_p05"] > 0.90
    assert raw["interest_points_per_mp"] > cr["interest_points_per_mp"] * 2.0

    # Confirm --exclude-rect recovers HUD-free measurements closely
    assert math.isclose(ex["excluded_area_pct"], 20.0, abs_tol=0.5)
    assert math.isclose(ex["tonal_and_light"]["entropy_bits"], cr["tonal_and_light"]["entropy_bits"], abs_tol=0.05)
    assert math.isclose(
        ex["tonal_and_light"]["effective_contrast_p95_p05"],
        cr["tonal_and_light"]["effective_contrast_p95_p05"],
        abs_tol=0.05,
    )
    assert math.isclose(
        ex["tonal_and_light"]["effective_contrast_p99_p01"],
        cr["tonal_and_light"]["effective_contrast_p99_p01"],
        abs_tol=0.03,
    )
    assert math.isclose(
        ex["tonal_and_light"]["blown_highlights_pct"],
        cr["tonal_and_light"]["blown_highlights_pct"],
        abs_tol=0.2,
    )
    assert math.isclose(ex["interest_points_per_mp"], cr["interest_points_per_mp"], rel_tol=0.08)

    # Multi-rect + overlay rendering sanity check
    out_dir = tmp_path / "ex_maps"
    res_multi = run_cli(
        [
            p_hud,
            "--exclude-rect",
            "0,0,50,20",
            "--exclude-rect",
            "50,0,50,20",
            "--out-dir",
            out_dir,
            "--maps",
            "heatmap,roi",
            "--json",
            "--analysis-width",
            "0",
        ]
    )
    assert res_multi.returncode == 0, res_multi.stderr
    assert math.isclose(res_multi.payload["results"][0]["excluded_area_pct"], 20.0, abs_tol=0.5)
    assert len(list(out_dir.glob("*.png"))) == 2


# ---------------------------------------------------------------------------
# 2.1 Color count, dominant palette, smooth vs 4-bit banded gradient, lossy JPEG
# ---------------------------------------------------------------------------


def test_2_1_color_count_palette_banding_and_lossy_warning(tmp_path: Path) -> None:
    """Verify exact unique color count, dominant palette percentages, smooth vs 4-bit & subtle
    banding separation, and lossy JPEG source warning."""
    p_pal = tmp_path / "exact_5_colors.png"
    p_pal_jpg = tmp_path / "exact_5_colors.jpg"
    p_smooth = tmp_path / "smooth_gradient.png"
    p_band4 = tmp_path / "banded_4bit.png"
    p_band2 = tmp_path / "banded_2step.png"

    pal_img = make_exact_palette_image(400, 200)
    pal_img.save(p_pal, format="PNG")
    pal_img.save(p_pal_jpg, format="JPEG", quality=75)
    make_smooth_gradient_image(512, 256).save(p_smooth)
    make_banded_4bit_gradient_image(512, 256, bits=4).save(p_band4)
    make_subtle_step_banded_gradient(512, 256, step_size=2).save(p_band2)

    # Exact 5-color lossless PNG
    r_pal = run_cli([p_pal, "--analyzers", "color", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_pal.returncode == 0, r_pal.stderr
    c_pal = r_pal.payload["results"][0]["color"]
    assert c_pal["unique_colors_count"] == 5
    assert c_pal["lossy_source_warning"] is False
    pcts = [entry["pct"] for entry in c_pal["dominant_palette"]]
    assert pcts == [40.0, 25.0, 15.0, 12.0, 8.0]
    assert math.isclose(sum(pcts), 100.0, abs_tol=0.05)

    # Lossy JPEG warning + compression color inflation
    r_jpg = run_cli([p_pal_jpg, "--analyzers", "color", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_jpg.returncode == 0, r_jpg.stderr
    c_jpg = r_jpg.payload["results"][0]["color"]
    assert c_jpg["lossy_source_warning"] is True
    assert len(c_jpg["warnings"]) >= 1
    assert c_jpg["unique_colors_count"] > 5

    # Smooth 8-bit gradient -> NO banding
    r_sm = run_cli([p_smooth, "--analyzers", "color", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_sm.returncode == 0, r_sm.stderr
    c_sm = r_sm.payload["results"][0]["color"]
    assert c_sm["banding_detected"] is False, f"Smooth 8-bit gradient falsely flagged for banding: {c_sm}"

    # 4-bit quantized banded gradient -> banding detected!
    r_b4 = run_cli([p_band4, "--analyzers", "color", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_b4.returncode == 0, r_b4.stderr
    c_b4 = r_b4.payload["results"][0]["color"]
    assert c_b4["banding_detected"] is True, f"4-bit banded gradient missed: {c_b4}"
    assert c_b4["banding_score"] > 0.20

    # Subtle 2/255 step-banded gradient -> banding detected!
    r_b2 = run_cli([p_band2, "--analyzers", "color", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_b2.returncode == 0, r_b2.stderr
    c_b2 = r_b2.payload["results"][0]["color"]
    assert c_b2["banding_detected"] is True, f"Subtle 2/255 step-banded gradient missed: {c_b2}"
    assert c_b2["banding_score"] > 0.20


# ---------------------------------------------------------------------------
# 2.2 FPS / Frametime CSV verifier (PresentMon, CapFrameX, MangoHud)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt_name", "writer_fn"),
    [
        ("presentmon", write_presentmon_csv),
        ("capframex", write_capframex_csv),
        ("mangohud", write_mangohud_csv),
    ],
)
def test_2_2_fps_csv_presentmon_capframex_mangohud(tmp_path: Path, fmt_name: str, writer_fn) -> None:
    """CLI --fps-csv accurately parses PresentMon, CapFrameX, and MangoHud CSV telemetry."""
    fts = build_known_frametimes_ms()
    csv_path = writer_fn(tmp_path / f"{fmt_name}.csv", fts)

    res = run_cli(["--fps-csv", csv_path, "--json"])
    assert res.returncode == 0, res.stderr
    assert_strict_json(res.payload)
    assert res.payload["mode"] == "fps_only"

    fps = res.payload["fps"]
    assert fps["status"] == "ok"
    assert fps["measurable"] is True
    assert fps["detected_format"] == fmt_name
    assert fps["sample_count"] == 1000
    assert math.isclose(fps["avg_fps"], 58.59, abs_tol=0.15)
    assert math.isclose(fps["median_fps"], 60.0, abs_tol=0.1)
    assert math.isclose(fps["fps_1_pct_low"], 25.0, abs_tol=0.5)
    assert math.isclose(fps["fps_0_1_pct_low"], 10.0, abs_tol=0.5)
    assert fps["stutter_count"] == 12
    assert math.isclose(fps["stutter_pct"], 1.2, abs_tol=0.05)

    fps_diag = res.payload.get("diagnostics") or res.payload.get("fps_diagnostics")
    assert fps_diag is not None
    for d in fps_diag.get("probable_diagnoses", []):
        assert d.get("epistemic_status") in VALID_EPISTEMIC_STATUSES


def test_2_2_fps_csv_video_warning_and_empty_graceful(tmp_path: Path) -> None:
    """Video source hint emits YouTube/container caveat; empty CSV degrades gracefully without traceback."""
    fts = [16.6667] * 120
    csv_vid = write_presentmon_csv(tmp_path / "vid.csv", fts)
    res_vid = run_cli(["--fps-csv", csv_vid, "--fps-source", "video", "--json"])
    assert res_vid.returncode == 0, res_vid.stderr
    assert any("video" in w.lower() or "youtube" in w.lower() for w in res_vid.payload["fps"]["warnings"])

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    res_empty = run_cli(["--fps-csv", empty_csv, "--json"])
    assert res_empty.returncode == 0, res_empty.stderr
    assert_no_traceback(res_empty)
    assert res_empty.payload["fps"]["measurable"] is False


# ---------------------------------------------------------------------------
# 2.3 HDR Verifier (16-bit PQ/BT.2020 PNG with cICP vs 8-bit SDR PNG)
# ---------------------------------------------------------------------------


def test_2_3_hdr_16bit_pq_vs_8bit_sdr(tmp_path: Path) -> None:
    """16-bit PNG with real cICP PQ (transfer=16, BT.2020) measures >203 nits & wide gamut accurately;
    8-bit SDR PNG without HDR tags returns unverifiable/sdr_only with nits=None."""
    p_pq = save_16bit_pq_bt2020_png(tmp_path / "hdr16_pq_bt2020.png", width=200, height=100)
    p_sdr = tmp_path / "sdr8.png"
    make_clean_textured_scene(200, 100).save(p_sdr, format="PNG")

    res_pq = run_cli([p_pq, "--check-hdr", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_pq.returncode == 0, res_pq.stderr
    assert_strict_json(res_pq.payload)
    hdr_pq = res_pq.payload["results"][0]["hdr"]

    assert hdr_pq["hdr_status"] == "verified_hdr"
    assert hdr_pq["transfer_function"] == "PQ"
    assert hdr_pq["color_primaries"] == "BT.2020"
    assert hdr_pq["bit_depth"] == 16
    assert hdr_pq["peak_nits"] is not None and hdr_pq["peak_nits"] > 600.0
    assert math.isclose(hdr_pq["above_reference_white_pct"], 50.0, abs_tol=1.0)
    assert math.isclose(hdr_pq["wide_gamut_outside_srgb_pct"], 20.0, abs_tol=1.0)
    assert math.isclose(hdr_pq["max_cll"], 1000.0, abs_tol=1.0)

    res_sdr = run_cli([p_sdr, "--check-hdr", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res_sdr.returncode == 0, res_sdr.stderr
    hdr_sdr = res_sdr.payload["results"][0]["hdr"]

    assert hdr_sdr["hdr_status"] in ("unverifiable", "sdr_only")
    assert hdr_sdr["peak_nits"] is None
    assert hdr_sdr["above_reference_white_pct"] is None
    msg_low = hdr_sdr["status_message"].lower()
    assert "unverifiable" in msg_low or "não verificável" in msg_low or "sdr" in msg_low


# ---------------------------------------------------------------------------
# 3.5 Epistemic status, 3.6 SKILL.md approval gate, 4.1 EXIF extraction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang", ["pt", "en"])
def test_3_5_epistemic_status_on_all_alerts_pt_and_en(tmp_path: Path, lang: str) -> None:
    """Every alert in probable_diagnoses & perceptual_inferences carries epistemic_status + localized label."""
    p = tmp_path / "noisy_blurry.png"
    img = apply_gaussian_noise(apply_gaussian_blur(make_clean_textured_scene(640, 360), 1.3), 10.0, seed=12)
    img.save(p)

    res = run_cli([p, "--style", "photorealistic", "--lang", lang, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    diag = res.payload["results"][0]["diagnostics"]
    diags = diag["probable_diagnoses"]
    infs = diag["perceptual_inferences"]
    assert len(diags) >= 1 and len(infs) >= 1

    expected_labels = PT_EPISTEMIC_LABELS if lang == "pt" else EN_EPISTEMIC_LABELS
    for entry in [*diags, *infs]:
        assert entry.get("epistemic_status") in VALID_EPISTEMIC_STATUSES, f"Bad epistemic_status: {entry}"
        assert entry.get("epistemic_label") in expected_labels, f"Bad epistemic_label ({lang}): {entry}"


def test_3_6_mandatory_approval_gate_in_skill_md() -> None:
    """SKILL.md must contain the mandatory user approval gate before making any modification."""
    skill_md = (PROJECT_ROOT / "SKILL.md").read_text(encoding="utf-8")
    required_pt = "Antes de alterar qualquer coisa, apresente problema, mudança, risco e verificação, e aguarde a aprovação do usuário."
    assert required_pt in skill_md, "Missing mandatory approval gate sentence in SKILL.md"


def test_4_1_exif_extraction_and_diagnostic_context(tmp_path: Path) -> None:
    """Extract ISO, exposure time, f-number, focal length, and camera model from synthetic EXIF JPEG
    and contextualize high-ISO noise and slow-shutter blur in diagnostics."""
    noisy_blurry = apply_gaussian_noise(apply_gaussian_blur(make_clean_textured_scene(640, 360), 1.3), 9.0, seed=5)
    p_exif = save_exif_camera_jpeg(
        tmp_path / "photo_exif.jpg",
        noisy_blurry,
        iso=6400,
        exposure_time=(1, 10),
        f_number=(28, 10),
        focal_length=(50, 1),
        camera_model="CalibCam Pro",
    )

    res = run_cli([p_exif, "--style", "photo", "--lang", "en", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    assert_strict_json(res.payload)
    diag = res.payload["results"][0]["diagnostics"]
    exif = diag["objective_measurements"].get("camera_exif")
    assert isinstance(exif, dict)
    assert exif["iso"] == 6400
    assert math.isclose(exif["exposure_time_s"], 0.1, abs_tol=1e-3)
    assert math.isclose(exif["f_number"], 2.8, abs_tol=1e-2)
    assert math.isclose(exif["focal_length_mm"], 50.0, abs_tol=1e-2)
    assert exif["camera_model"] == "CalibCam Pro"

    diags = {d["id"]: d for d in diag["probable_diagnoses"]}
    assert "SHP-NOISE" in diags and "iso" in json.dumps(diags["SHP-NOISE"]).lower()
    assert "SHP-BLUR" in diags and any(
        tok in json.dumps(diags["SHP-BLUR"]).lower() for tok in ("shutter", "exposure", "motion")
    )


# ---------------------------------------------------------------------------
# Wave 2 End-to-End Verification (3.1, 3.2, 3.3, 4.2)
# ---------------------------------------------------------------------------


def test_wave2_auto_align_neutral_multiscene_radiograph(tmp_path: Path) -> None:
    """Verify Wave 2 CLI integration: --auto-align, --neutral-sample, --multiscene-targets, --radiograph."""
    # 3.1 Auto-align: shifted scene recovers exact shift & SSIM=1.0; unrelated scene refuses SSIM
    sc = make_rich_scene(640, 360, seed=42)
    p_a = tmp_path / "ref.png"
    p_b = tmp_path / "shifted.png"
    p_c = tmp_path / "unrelated.png"
    sc.save(p_a)
    apply_camera_shift(sc, dx=12, dy=-8).save(p_b)
    make_checkerboard_image(640, 360, cell=16).save(p_c)

    r_ok = run_cli([p_a, p_b, "--auto-align", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_ok.returncode == 0, r_ok.stderr
    diff_ok = r_ok.payload["results"][1]["pixel_diff_vs_ref"]
    assert diff_ok["alignment_succeeded"] is True
    assert diff_ok["alignment"]["shift_xy"] == [12, -8]
    assert diff_ok["mae_0_255"] == 0.0
    assert diff_ok["ssim_lite"] >= 0.999

    r_fail = run_cli([p_a, p_c, "--auto-align", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_fail.returncode == 0, r_fail.stderr
    diff_fail = r_fail.payload["results"][1]["pixel_diff_vs_ref"]
    assert diff_fail["alignment_succeeded"] is False
    assert diff_fail["ssim_lite"] is None
    assert diff_fail["ssim_refused_reason"] == "alignment_failed"

    # 3.2 Neutral sample light temperature
    p_warm = tmp_path / "warm_neutral.png"
    make_uniform_image(200, 200, (148, 128, 108)).save(p_warm)
    r_ns = run_cli([p_warm, "--neutral-sample", "50,50", "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_ns.returncode == 0, r_ns.stderr
    ns = r_ns.payload["results"][0]["neutral_sample"]
    assert ns["sample_reliable"] is True
    assert ns["neutral_temperature_label_en"] == "Warm"
    assert ns["neutral_warmth_index"] > 0.2

    # 3.3 Multi-scene targets & regression check
    p_s1 = tmp_path / "day.png"
    p_s2 = tmp_path / "night.png"
    make_rich_scene(320, 180, seed=1).save(p_s1)
    make_uniform_image(320, 180, (10, 10, 10)).save(p_s2)
    t_cfg = {
        "scenes": {
            "day": {"effective_contrast_p99_p01": [0.40, 0.99]},
            "night": {"effective_contrast_p99_p01": [0.40, 0.99]},
        }
    }
    p_targets = tmp_path / "targets.json"
    p_targets.write_text(json.dumps(t_cfg), encoding="utf-8")
    r_ms = run_cli([p_s1, p_s2, "--multiscene-targets", p_targets, "--json", "--no-overlay", "--analysis-width", "0"])
    assert r_ms.returncode == 0, r_ms.stderr
    ms = r_ms.payload["multiscene"]
    assert ms["scene_count"] == 2
    assert ms["scenes_passed"] == 1
    assert ms["scenes_failed"] == 1
    assert ms["overall_pass"] is False

    # 4.2 Radiograph tonal calibration reference (16-bit preserved, NEVER medical diagnosis)
    p_rad = save_16bit_gradient_png(tmp_path / "xray16.png", 256, 128)
    r_rad = run_cli(["--radiograph", p_rad, "--json"])
    assert r_rad.returncode == 0, r_rad.stderr
    assert_strict_json(r_rad.payload)
    rad = r_rad.payload["radiograph"]
    assert rad["status"] == "ok"
    assert rad["is_medical_diagnosis"] is False
    assert "NÃO É DIAGNÓSTICO MÉDICO" in rad["disclaimer"]
    assert rad["source_bit_depth"] == 16 and rad["bit_depth_preserved"] is True
    assert set(rad["non_transferable_excluded"]) >= {"color_temperature", "light_direction", "game_target_ranges"}


# ---------------------------------------------------------------------------
# 3.4 Before & After single labeled side-by-side image + version check
# ---------------------------------------------------------------------------


def test_3_4_before_after_side_by_side_and_v21_version(tmp_path: Path) -> None:
    """Verify --maps before_after (and alias comparison) renders a valid side-by-side PNG with
    ANTES/DEPOIS or BEFORE/AFTER headers, handles --auto-align, --exclude-rect, collision-safe
    naming, and confirms the 5.13.0 version bump."""
    from PIL import Image
    import via

    assert via.__version__ == "5.13.0"
    pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "5.13.0"' in pyproject_text
    assert "v5.13.0 — GUIA" in (PROJECT_ROOT / "COMO_USAR.txt").read_text(encoding="utf-8")

    sc = make_rich_scene(480, 270, seed=42)
    p_ref = tmp_path / "before_ref.png"
    p_cand = tmp_path / "after_cand.png"
    sc.save(p_ref)
    apply_camera_shift(sc, dx=6, dy=-4).save(p_cand)

    out_pt = tmp_path / "out_pt"
    r_pt = run_cli(
        [
            p_ref,
            p_cand,
            "--maps",
            "before_after",
            "--auto-align",
            "--exclude-rect",
            "0,0,15,15",
            "--lang",
            "pt",
            "--out-dir",
            out_pt,
            "--json",
            "--analysis-width",
            "0",
        ]
    )
    assert r_pt.returncode == 0, r_pt.stderr
    assert_strict_json(r_pt.payload)
    cand_pt = r_pt.payload["results"][1]
    ba_path = Path(cand_pt["artifacts"]["before_after"])
    assert ba_path.exists() and ba_path.name.endswith("_before_after.png")
    assert not list(out_pt.glob("*.tmp*"))

    with Image.open(ba_path) as im:
        w, h = im.size
        # Side-by-side of two 480x270 panels (+ divider + header/footer bars)
        assert w >= 480 * 2, f"Expected side-by-side width >= 960, got {w}x{h}"
        assert h > 270, f"Expected header/footer bars adding height > 270, got {w}x{h}"

    # Second run without --overwrite preserves first file via collision-safe suffix
    r_pt2 = run_cli(
        [
            p_ref,
            p_cand,
            "--maps",
            "comparison",
            "--lang",
            "en",
            "--out-dir",
            out_pt,
            "--json",
            "--analysis-width",
            "0",
        ]
    )
    assert r_pt2.returncode == 0, r_pt2.stderr
    ba_path2 = Path(r_pt2.payload["results"][1]["artifacts"]["before_after"])
    assert ba_path2.exists() and ba_path2 != ba_path
    assert len(list(out_pt.glob("*before_after*.png"))) == 2

