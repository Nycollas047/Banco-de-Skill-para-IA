"""Integration tests for Mode B A/B comparisons, geometric parity, selective CLI flags, and I/O safety."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from fixtures.synthetic_generators import (
    add_letterbox_bars,
    apply_camera_shift,
    apply_lighting_change,
    apply_unsharp_halo,
    make_checkerboard_image,
    make_hud_contaminated_scene,
    make_rich_scene,
)
from fixtures.test_helpers import (
    assert_no_traceback,
    assert_strict_json,
    is_elevated_risk,
    run_cli,
)


def _json_or_none(text: str):
    s = text.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def test_ab_same_image(tmp_path: Path) -> None:
    """Identical A/B inputs -> MAE=0, psnr_infinite=True, psnr_db=None, relative_inference=100%."""
    p = tmp_path / "scene.png"
    make_rich_scene(640, 360, seed=42).save(p)

    res = run_cli([p, p, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    assert_strict_json(res.payload)
    assert res.payload["mode"] == "comparison"

    ref, cand = res.payload["results"]
    assert ref["is_reference"] is True
    assert cand["is_reference"] is False
    assert ref["relative_inference_pct"] == 100.0
    assert cand["relative_inference_pct"] == 100.0
    assert cand["negative_inference_delta_pct"] == 0.0

    dm = cand["pixel_diff_vs_ref"]
    assert dm["mae_0_255"] == 0.0
    assert dm["psnr_infinite"] is True
    assert dm["psnr_db"] is None
    assert dm.get("ssim_lite", 1.0) >= 0.999
    assert dm.get("geometric_mismatch", False) is False
    assert dm.get("pixel_diff_valid", True) is True


def test_ab_resized_same_aspect(tmp_path: Path) -> None:
    """Different resolutions with same 16:9 aspect ratio compare cleanly without geometric_mismatch."""
    p_hd = tmp_path / "scene_720p.png"
    p_sd = tmp_path / "scene_360p.png"
    scene = make_rich_scene(1280, 720, seed=42)
    scene.save(p_hd)
    scene.resize((640, 360), Image.Resampling.BOX).save(p_sd)

    res = run_cli([p_hd, p_sd, "--json", "--no-overlay"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    dm = cand["pixel_diff_vs_ref"]
    assert dm.get("geometric_mismatch", False) is False
    assert dm.get("pixel_diff_valid", True) is True
    assert dm["mae_0_255"] > 0.0
    assert dm["psnr_db"] is not None and dm["psnr_db"] > 15.0


def test_ab_different_aspect_ratios_align_modes(tmp_path: Path) -> None:
    """Mismatched aspect ratios (16:9 vs 4:3) refused by default (--align-mode error), warned on letterbox/stretch."""
    p_wide = tmp_path / "wide_16_9.png"
    p_four3 = tmp_path / "classic_4_3.png"
    make_rich_scene(640, 360, seed=42).save(p_wide)
    make_rich_scene(480, 360, seed=42).save(p_four3)

    # Default (--align-mode error): refuses silent stretch, sets geometric_mismatch=True & pixel_diff_valid=False
    res_err = run_cli([p_wide, p_four3, "--json", "--no-overlay"])
    assert res_err.returncode == 0, res_err.stderr
    cand_err = res_err.payload["results"][1]
    dm_err = cand_err["pixel_diff_vs_ref"]
    assert dm_err["geometric_mismatch"] is True
    assert dm_err["pixel_diff_valid"] is False
    assert dm_err.get("psnr_db") is None

    # Explicit --align-mode letterbox & stretch: compute diff WITH explicit warning
    for mode in ("letterbox", "stretch"):
        res_m = run_cli([p_wide, p_four3, "--align-mode", mode, "--json", "--no-overlay"])
        assert res_m.returncode == 0, f"--align-mode {mode} failed: {res_m.stderr}"
        cand_m = res_m.payload["results"][1]
        dm_m = cand_m["pixel_diff_vs_ref"]
        assert dm_m["geometric_mismatch"] is True
        assert dm_m.get("warning") or dm_m.get("warnings") or dm_m.get("align_mode") == mode
        assert dm_m.get("mae_0_255") is not None


def test_ab_camera_shift_2px_detected(tmp_path: Path) -> None:
    """A 2-pixel camera shift is clearly detected via elevated MAE, lowered PSNR, and changed pixels."""
    p_ref = tmp_path / "ref.png"
    p_shift = tmp_path / "shift_2px.png"
    scene = make_rich_scene(640, 360, seed=42)
    scene.save(p_ref)
    apply_camera_shift(scene, dx=2, dy=0).save(p_shift)

    res = run_cli([p_ref, p_shift, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    dm = res.payload["results"][1]["pixel_diff_vs_ref"]
    assert dm["mae_0_255"] > 1.5
    assert dm["psnr_infinite"] is False
    assert dm["psnr_db"] is not None and dm["psnr_db"] < 40.0
    assert dm["changed_pixels_over_5pct"] > 1.0


def test_ab_lighting_change(tmp_path: Path) -> None:
    """Exposure/lighting shift shows clear mae_luma and tonal mean_luma increase."""
    p_ref = tmp_path / "ref.png"
    p_lit = tmp_path / "brighter.png"
    scene = make_rich_scene(640, 360, seed=42)
    scene.save(p_ref)
    apply_lighting_change(scene, gain=1.22, bias=22.0).save(p_lit)

    res = run_cli([p_ref, p_lit, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    ref, cand = res.payload["results"]
    assert cand["tonal_and_light"]["mean_luma"] > ref["tonal_and_light"]["mean_luma"] + 0.12
    dm = cand["pixel_diff_vs_ref"]
    assert dm["mae_luma_0_255"] > 20.0


def test_ab_oversharpening_inflation_warning(tmp_path: Path) -> None:
    """Downscaled + aggressively sharpened candidate triggers oversharpening & inflation warning."""
    p_ref = tmp_path / "ref_720p.png"
    p_sharp = tmp_path / "down_360p_oversharp.png"
    scene = make_rich_scene(1280, 720, seed=42)
    scene.save(p_ref)
    down = scene.resize((640, 360), Image.Resampling.BOX)
    apply_unsharp_halo(down, radius=2.2, percent=420, threshold=0).save(p_sharp)

    res = run_cli([p_ref, p_sharp, "--json", "--no-overlay"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    assert is_elevated_risk(cand["oversharpening"]["risk_level"]), f"Expected elevated oversharpening: {cand['oversharpening']}"
    assert cand["oversharpening"]["score"] > res.payload["results"][0]["oversharpening"]["score"] + 15.0


def test_ab_jpeg_compression(tmp_path: Path) -> None:
    """Heavy JPEG compression vs PNG reference is captured by lossy flag and MAE/PSNR degradation."""
    p_png = tmp_path / "ref.png"
    p_jpg = tmp_path / "low_q.jpg"
    scene = make_rich_scene(640, 360, seed=42)
    scene.save(p_png, format="PNG")
    scene.save(p_jpg, format="JPEG", quality=20)

    res = run_cli([p_png, p_jpg, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    assert cand["lossy_jpeg_input"] is True
    dm = cand["pixel_diff_vs_ref"]
    assert dm["mae_0_255"] > 1.0
    assert dm["psnr_db"] is not None and dm["psnr_db"] < 42.0


def test_ab_upscaling_1080p_to_4k_sharpen_triggers_upscaled_warning(tmp_path: Path) -> None:
    """1080p reference vs 4K upscaled+oversharpened candidate MUST trigger upscaled_oversharpening_warning."""
    p_1080 = tmp_path / "ref_1080p.png"
    p_4k_up = tmp_path / "upscaled_4k_sharp.png"
    scene = make_rich_scene(1920, 1080, seed=42)
    scene.save(p_1080)
    up_4k = scene.resize((3840, 2160), Image.Resampling.BILINEAR)
    apply_unsharp_halo(up_4k, radius=3.5, percent=450, threshold=0).save(p_4k_up)

    res = run_cli([p_1080, p_4k_up, "--json", "--no-overlay", "--analysis-width", "1280"])
    assert res.returncode == 0, res.stderr
    cand = res.payload["results"][1]
    assert is_elevated_risk(cand["oversharpening"]["risk_level"]), f"4K upscaled halo missed: {cand['oversharpening']}"
    assert cand.get("upscaled_oversharpening_warning") is True, (
        f"Expected upscaled_oversharpening_warning=True on 1080p->4K sharpened pair: {cand}"
    )


def test_ab_content_differences(tmp_path: Path) -> None:
    """Completely different scenes produce large MAE, low PSNR, and high changed pixel percentage."""
    p_a = tmp_path / "scene_a.png"
    p_b = tmp_path / "scene_b.png"
    make_rich_scene(320, 180, seed=1).save(p_a)
    make_checkerboard_image(320, 180, cell=16).save(p_b)

    res = run_cli([p_a, p_b, "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    dm = res.payload["results"][1]["pixel_diff_vs_ref"]
    assert dm["mae_0_255"] > 40.0
    assert dm["psnr_db"] is not None and dm["psnr_db"] < 18.0
    assert dm["changed_pixels_over_5pct"] > 70.0


def test_selective_analyzers_and_maps(tmp_path: Path) -> None:
    """Selective --analyzers and --maps only generate requested PNG maps."""
    p = tmp_path / "scene.png"
    out_dir = tmp_path / "maps_out"
    make_rich_scene(320, 180, seed=42).save(p)

    # Request only light_flow map
    res = run_cli([p, "--out-dir", out_dir, "--maps", "light_flow", "--json"])
    assert res.returncode == 0, res.stderr
    pngs = sorted(x.name for x in out_dir.glob("*.png"))
    assert len(pngs) == 1 and "light_flow" in pngs[0], f"Expected only light_flow PNG, got {pngs}"

    # Request selective analyzer only (photometric)
    res_sel = run_cli([p, "--analyzers", "photometric", "--json", "--no-overlay"])
    assert res_sel.returncode == 0, res_sel.stderr
    item = res_sel.payload["results"][0]
    assert "tonal_and_light" in item


def test_roi_modes_and_hud_contamination(tmp_path: Path) -> None:
    """Test --roi off, auto, thirds, explicit x,y,w,h, plus HUD border contamination detection."""
    p = tmp_path / "scene.png"
    p_hud = tmp_path / "hud_scene.png"
    make_rich_scene(640, 360, seed=42).save(p)
    make_hud_contaminated_scene(640, 360, seed=7).save(p_hud)

    for roi_arg in ("off", "auto", "thirds", "20,20,60,60"):
        res = run_cli([p, "--roi", roi_arg, "--json", "--no-overlay"])
        assert res.returncode == 0, f"--roi {roi_arg} failed: {res.stderr}"
        item = res.payload["results"][0]
        if roi_arg == "off":
            assert item.get("roi_analysis") is None and item.get("roi") is None
        else:
            roi = item.get("roi_analysis") or item.get("roi")
            assert roi is not None

    res_hud = run_cli([p_hud, "--roi", "auto", "--json", "--no-overlay"])
    assert res_hud.returncode == 0, res_hud.stderr
    item_hud = res_hud.payload["results"][0]
    roi_hud = item_hud.get("roi_analysis") or item_hud.get("roi") or {}
    assert roi_hud.get("suspected_hud_or_overlay_contamination") is True, f"HUD border contamination missed: {roi_hud}"


def test_atomic_writes_collision_safety_and_overwrite(tmp_path: Path) -> None:
    """Atomic writes leave no .tmp files; repeated runs preserve prior outputs unless --overwrite is set."""
    p = tmp_path / "scene.png"
    out_dir = tmp_path / "out"
    make_rich_scene(320, 180, seed=42).save(p)

    # First run
    r1 = run_cli([p, "--out-dir", out_dir, "--maps", "heatmap", "--json"])
    assert r1.returncode == 0, r1.stderr
    first_pngs = sorted(out_dir.glob("*.png"))
    assert len(first_pngs) == 1
    first_path = first_pngs[0]
    first_bytes = first_path.read_bytes()
    assert not list(out_dir.glob("*.tmp*"))

    # Second run WITHOUT --overwrite -> must NOT clobber first_path; must create a new collision-safe filename
    r2 = run_cli([p, "--out-dir", out_dir, "--maps", "heatmap", "--json"])
    assert r2.returncode == 0, r2.stderr
    second_pngs = sorted(out_dir.glob("*.png"))
    assert len(second_pngs) == 2, f"Expected collision-safe 2nd file without --overwrite, got {[x.name for x in second_pngs]}"
    assert first_path.read_bytes() == first_bytes

    # Third run WITH --overwrite -> overwrites canonical filename without adding a 3rd file
    r3 = run_cli([p, "--out-dir", out_dir, "--maps", "heatmap", "--overwrite", "--json"])
    assert r3.returncode == 0, r3.stderr
    third_pngs = sorted(out_dir.glob("*.png"))
    assert len(third_pngs) == 2
    assert not list(out_dir.glob("*.tmp*"))
    # Verify generated PNG is completely valid & readable
    with Image.open(first_path) as im:
        im.verify()


def test_invalid_cli_flags_structured_errors(tmp_path: Path) -> None:
    """Invalid --crop nan, --analysis-width -5, and --out-dir as a file must return structured errors (no traceback)."""
    p = tmp_path / "scene.png"
    make_rich_scene(160, 90, seed=1).save(p)
    blocking_file = tmp_path / "not_a_dir.txt"
    blocking_file.write_text("hello")

    bad_invocations = [
        [p, "--crop", "nan,0,0,0", "--json", "--no-overlay"],
        [p, "--analysis-width", "-5", "--json", "--no-overlay"],
        [p, "--analysis-width", "10", "--json", "--no-overlay"],
        [p, "--out-dir", blocking_file, "--json"],
    ]
    for argv in bad_invocations:
        res = run_cli(argv)
        assert res.returncode != 0, f"Expected non-zero exit for {argv}"
        assert_no_traceback(res)
        # Ensure clean error message (either JSON error or argparse error, never raw traceback)
        assert (res.stdout.strip() or res.stderr.strip()), f"Empty error output for {argv}"
        if blocking_file in argv:
            parsed = _json_or_none(res.stdout) or _json_or_none(res.stderr)
            assert parsed is not None and "error" in parsed, f"Expected structured JSON error for file out-dir: {res.stdout}/{res.stderr}"


def test_auto_trim_bars_and_crop(tmp_path: Path) -> None:
    """Letterbox black bars are cleanly stripped by --auto-trim-bars and reflected in effective_viewport."""
    p_bar = tmp_path / "letterboxed.png"
    inner = make_rich_scene(640, 360, seed=42)
    add_letterbox_bars(inner, top=60, bottom=60).save(p_bar)

    res = run_cli([p_bar, "--auto-trim-bars", "--json", "--no-overlay", "--analysis-width", "0"])
    assert res.returncode == 0, res.stderr
    item = res.payload["results"][0]
    assert item["native_resolution"]["height"] == 480
    assert "effective_viewport" in item
    assert item["effective_viewport"]["height"] == 360
    assert item["effective_viewport"]["width"] == 640
