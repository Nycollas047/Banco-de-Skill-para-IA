"""Turn a finished payload into files and terminal output."""

from __future__ import annotations

import argparse
from typing import Any

from via import __version__
from via.core import atomic_write_json, dumps_strict_json
from via.evidence import build_report, query, summarize
from via.evidence_media import build_media_report
from via.evidence_verifier import answer, verify
from via.provenance import source_files


def _print_fps_section(fps: dict[str, Any], fps_diag: dict[str, Any] | None = None) -> None:
    print("[FPS / Frametime CSV Analysis]")
    print(f"  Format / Status   : {fps.get('detected_format')} | status={fps.get('status')} | samples={fps.get('sample_count', 0)}")
    if fps.get("measurable"):
        print(
            f"  Framerate         : avg {fps['avg_fps']:.1f} FPS | median {fps['median_fps']:.1f} FPS | "
            f"1% low {fps['fps_1_pct_low']:.1f} FPS | 0.1% low {fps['fps_0_1_pct_low']:.1f} FPS"
        )
        generation = fps.get("frame_generation")
        if generation:
            shown = generation["displayed_fps"]
            print(
                f"  Displayed         : {'unknown' if shown is None else format(shown, '.1f') + ' FPS'} with "
                f"{generation['generated_frames']} generated frames ({', '.join(generation['technologies'])}); "
                "the figures here are application frames"
            )
        print(
            f"  Worst-frame mean  : 1% low {fps['fps_1_pct_low_mean_worst']:.1f} FPS | "
            f"0.1% low {fps['fps_0_1_pct_low_mean_worst']:.1f} FPS"
        )
        print(
            f"  Frametime         : avg {fps['avg_frametime_ms']:.2f} ms | p99 {fps['frametime_p99_ms']:.2f} ms | "
            f"p99.9 {fps['frametime_p999_ms']:.2f} ms | max {fps['max_frametime_ms']:.2f} ms | cv {fps['frame_pacing_cv']:.3f}"
        )
        if fps.get("uneven_pacing_pct") is not None:
            print(
                f"  Pacing            : {fps['uneven_pacing_pct']:.1f}% uneven | neighbour delta p95 "
                f"{fps['frame_delta_p95_ms']:.2f} ms, p99 {fps['frame_delta_p99_ms']:.2f} ms"
            )
        print(
            f"  Stutters          : {fps['stutter_count']} ({fps['stutter_pct']:.2f}%, threshold > {fps['stutter_threshold_ms']:.1f} ms)"
        )
    elif fps.get("error"):
        print(f"  Error             : {fps['error']}")
    if fps.get("artifacts"):
        print(f"  Pacing graph      : p95 {fps['frametime_p95_ms']:.2f} ms | {fps['artifacts']['frame_pacing']}")
    for w_msg in fps.get("warnings", []):
        print(f"  Warning           : {w_msg}")
    if fps_diag is not None:
        conf = fps_diag["confidence"]
        diags = fps_diag["probable_diagnoses"]
        print(f"  Confidence        : {conf['level']} ({conf['score']:.2f}) | Diagnoses: {len(diags)}")
        for d_item in diags:
            ep = d_item.get("epistemic_label", d_item.get("epistemic_status", ""))
            ep_tag = f" [{ep}]" if ep else ""
            print(f"    - [{d_item['severity']}]{ep_tag} {d_item['id']}: {d_item['hypothesis']}")
    print()


def _print_text_report(
    payload: dict[str, Any],
    grid_spec: tuple[int, int],
) -> None:
    mode = payload["mode"]
    ar = payload.get("analysis_resolution")
    print(f"=== Visual Inference Analysis v{__version__} ({mode.upper()}) ===")
    if ar is not None:
        print(
            f"Reference analysis canvas: {ar['width']}x{ar['height']} | "
            f"Grid: {grid_spec[0]}x{grid_spec[1]} | Style: {payload['style']}\n"
        )
    else:
        print(f"Standalone telemetry mode | Style: {payload['style']}\n")
    for idx, item in enumerate(payload["results"], 1):
        nr = item["native_resolution"]
        tag = " [REFERENCE]" if item.get("is_reference") else ""
        print(f"[{idx}] {item['name']}{tag}")
        quality = item.get("input_quality") or {}
        flags = [
            label
            for key, label in (
                ("suspected_prior_compression", "compression block grid"),
                ("low_high_frequency_content", "little high-frequency content"),
                ("small_image", "small image"),
            )
            if quality.get(key)
        ]
        if flags:
            print(f"  Input quality     : {', '.join(flags)} (affects confidence)")
        print(f"  File resolution   : {nr['width']}x{nr['height']} ({nr['megapixels']} MP, {item['format']}, {item['color_mode']})")
        if "effective_viewport" in item:
            ev = item["effective_viewport"]
            print(f"  Effective viewport: {ev['width']}x{ev['height']} ({ev['megapixels']} MP)")
        if item.get("excluded_area_pct", 0.0) > 0.0:
            print(
                f"  Excluded regions  : {item['excluded_area_pct']:.2f}% area "
                f"({len(item.get('exclude_rects_pct', []))} rect(s))"
                + (f", regions: {', '.join(item['excluded_regions'])}" if item.get("excluded_regions") else "")
            )
        if item.get("camera_exif"):
            ce = item["camera_exif"]
            parts = []
            if ce.get("camera_model"):
                parts.append(str(ce["camera_model"]))
            if ce.get("iso") is not None:
                parts.append(f"ISO {ce['iso']}")
            if ce.get("exposure_time_s") is not None:
                parts.append(f"{ce['exposure_time_s']}s")
            if ce.get("f_number") is not None:
                parts.append(f"f/{ce['f_number']}")
            if ce.get("focal_length_mm") is not None:
                parts.append(f"{ce['focal_length_mm']}mm")
            if parts:
                print(f"  Camera EXIF       : {' | '.join(parts)}")
        if "weighted_detail_macro_pct" in item:
            macro = item["weighted_detail_macro_pct"]
            print(
                f"  Weighted details  : Ultra/Alto {macro['Ultra / Alto']:.2f}% | "
                f"Medianos {macro['Medianos']:.2f}% | Baixos {macro['Baixos']:.2f}% | "
                f"Gini {item.get('detail_gini', 0.0):.2f} | C/P {item.get('center_periphery_ratio', 1.0):.2f}x"
            )
            print(f"  Sparse cells      : {item['sparse_cells_pct']:.2f}% (Ultra Baixo + Pouco Visível)")
            ip_str = f"  Interest points   : {item['interest_points']:,} ({item.get('interest_points_per_mp', 0.0):,.0f}/MP)"
            if "relative_inference_pct" in item:
                rel = item["relative_inference_pct"]
                delta = item["negative_inference_delta_pct"]
                if rel is not None and delta is not None:
                    ip_str += f" ({rel:.2f}%, delta {delta:+.2f}%)"
                else:
                    ip_str += " (undefined: ref has 0 points)"
            print(ip_str)
        if "pixel_diff_vs_ref" in item:
            dm = item["pixel_diff_vs_ref"]
            if not dm.get("pixel_diff_valid", True):
                print(f"  Pixel diff vs ref : INVALID ({dm.get('warning', 'geometric mismatch')})")
            else:
                psnr_s = "inf" if dm.get("psnr_infinite") else f"{dm['psnr_db']} dB"
                ssim_s = (
                    f"REFUSED ({dm.get('ssim_refused_reason')})"
                    if dm.get("ssim_lite") is None and dm.get("ssim_refused_reason")
                    else str(dm.get("ssim_lite"))
                )
                print(
                    f"  Pixel diff vs ref : PSNR {psnr_s} | MAE {dm['mae_0_255']} "
                    f"(Y:{dm['mae_luma_0_255']} C:{dm['mae_chroma_0_255']}) | "
                    f"SSIM {ssim_s} | changed(>5%) {dm['changed_pixels_over_5pct']}%"
                )
                pair = dm.get("comparability")
                if pair:
                    flag = "" if pair["per_pixel_metrics_reliable"] else " -> do not use per-pixel numbers"
                    print(f"  Comparability     : {pair['verdict']}{flag}")
                al = dm.get("alignment")
                if isinstance(al, dict) and al.get("enabled"):
                    if al.get("succeeded"):
                        sx, sy = al.get("shift_xy", [0, 0])
                        print(
                            f"  Auto-alignment    : OK shift=({sx},{sy})px | corr={al.get('correlation')} | "
                            f"overlap={al.get('overlap_pct')}%"
                        )
                    else:
                        print(
                            f"  Auto-alignment    : FAILED (corr={al.get('correlation')}, "
                            f"overlap={al.get('overlap_pct')}%) — SSIM refused"
                        )
        if "oversharpening" in item:
            os_i = item["oversharpening"]
            print(
                f"  Oversharpening    : {os_i['risk_level']} (score {os_i['score']}, "
                f"HF/grad {os_i['hf_gradient_ratio']}, overshoot {os_i['overshoot_edge_pct']}%, "
                f"clip {os_i['edge_clip_pct']}%)"
            )
            iso_sig = os_i.get("isotropic_noise_sigma_255", os_i["estimated_noise_sigma_255"])
            n_lvl = os_i.get("noise_level", "high" if os_i["noise_dominated"] else "none")
            print(
                f"  Noise vs detail   : sigma {os_i['estimated_noise_sigma']:.4f} "
                f"(iso {iso_sig:.2f}/255, level={n_lvl}) | coherence {os_i['edge_coherence']:.3f} | "
                f"noise_dominated={os_i['noise_dominated']}"
            )
            if os_i.get("blur_level") is not None:
                if os_i.get("blur_measurable", True):
                    print(
                        f"  Blur / Defocus    : {os_i['blur_level']} (score {os_i['blur_score']:.1f}/100, "
                        f"local_sharpness {os_i['local_sharpness']:.3f}, edge_width {os_i['edge_transition_width_px']:.2f}px)"
                    )
                else:
                    print("  Blur / Defocus    : unmeasurable (insufficient structured edges)")
            if "note" in os_i:
                print(f"  Edge note         : {os_i['note']}")
        if item.get("oversharpening_inflation_warning"):
            print("  WARNING           : Higher detail/point score appears inflated by oversharpening — inspect native zoom crop!")
        if item.get("upscaled_oversharpening_warning"):
            print("  WARNING           : Upscaled output shows elevated oversharpening halos — inspect native zoom crop!")
        if "tonal_and_light" in item:
            td = item["tonal_and_light"]
            lz = td["light_flow_zones_pct"]
            flags_str = f" | flags: {', '.join(td['flags'])}" if td["flags"] else ""
            print(
                f"  Light & entropy   : entropy {td['entropy_bits']:.2f} bits | key={td['key_type']} | "
                f"bright(Otsu>{td['otsu_threshold']}, eta={td['otsu_bimodality_eta']:.2f}) {td['binary_bright_pct']:.1f}% | "
                f"zones S:{lz['shadows']:.1f}% M:{lz['midtones']:.1f}% H:{lz['highlights']:.1f}%"
            )
            p99_str = (
                f" | P99-P01 {td['effective_contrast_p99_p01']:.3f}"
                if td.get("effective_contrast_p99_p01") is not None
                else ""
            )
            ds_str = " | dark_silhouette=True" if td.get("dark_silhouette_candidate") else ""
            print(
                f"  Tonal & color     : contrast {td['effective_contrast_p95_p05']:.3f}{p99_str} | "
                f"blk {td['crushed_blacks_pct']:.2f}% | wht {td['blown_highlights_pct']:.2f}% | "
                f"temp {td['color_temperature']} (norm {td['normalized_warmth_index']:+.3f}, spread {td['warm_cool_spread']:.3f}) | "
                f"sat {td['mean_saturation']:.3f}{ds_str}{flags_str}"
            )
        if item.get("edges") is not None:
            ed = item["edges"]
            change = ""
            if ed.get("retained_pct") is not None:
                change = f" | vs ref: kept {ed['retained_pct']}%, new {ed['added_pct']}%"
            elif ed.get("comparison_note"):
                change = f" | {ed['comparison_note']}"
            print(
                f"  Edges             : density {ed['edge_density_pct']}% | width {ed['edge_width_px_median']} px | "
                f"axis-aligned {ed['axis_aligned_pct']}%{change}"
            )
        if item.get("registration") is not None:
            rg = item["registration"]
            if rg["succeeded"]:
                print(
                    f"  Registration      : scale {rg['scale']} | rotation {rg['rotation_deg']} deg | "
                    f"shift {rg['shift_xy']} px | ncc {rg['ncc']}{' (already aligned)' if rg.get('identity') else ''}"
                )
            else:
                print(f"  Registration      : not applied - {rg['reason']}")
        if item.get("frequency") is not None:
            fq = item["frequency"]
            if fq.get("measurable"):
                change = ""
                if fq.get("band_power_ratio"):
                    ratios = fq["band_power_ratio"]
                    change = f" | B/A power low {ratios['low']} mid {ratios['mid']} high {ratios['high']}"
                    if item.get("registration", {}).get("applied"):
                        change += " (B resampled: high ratio not evidence of lost detail)"
                elif fq.get("comparison_note"):
                    change = f" | {fq['comparison_note']}"
                print(
                    f"  Frequency         : low {fq['low_share_pct']}% | high {fq['high_share_pct']}% | "
                    f"rolloff95 {fq['rolloff_95_cpp']} c/px | periodic {len(fq['periodic_candidates'])}{change}"
                )
            else:
                print(f"  Frequency         : not measurable - {fq.get('reason')}")
        for goal in (item.get("goals") or {}).get("items", []):
            why = f" ({goal['reason']})" if goal["reason"] else f" = {goal['measured']}"
            print(f"  Goal              : {goal['entity']}.{goal['goal']}: {goal['status']}{why}")
        for region in (item.get("regions") or {}).get("items", []):
            if not region["measurable"]:
                print(f"  Region {region['name'][:11]:<11}: not measurable - {region.get('reason')}")
                continue
            surround = region.get("surround") or {}
            change = region.get("change_vs_ref") or {}
            extra = f" | vs ref: dE {change['color_delta_e76']}" if change.get("measurable") else ""
            print(
                f"  Region {region['name'][:11]:<11}: area {region['area_pct']}% | luma {region['luma_mean']} | "
                f"vs surround dY {surround.get('luma_delta')} dE {surround.get('color_delta_e76')} | "
                f"weak outline {region['weak_boundary_pct']}%{extra}"
            )
        if "neutral_sample" in item and item["neutral_sample"] is not None:
            ns = item["neutral_sample"]
            if ns.get("sample_reliable"):
                print(
                    f"  Neutral sample    : temp {ns['neutral_temperature_label']} "
                    f"(warmth {ns['neutral_warmth_index']:+.3f}) | tint {ns['neutral_tint_label']} "
                    f"({ns['neutral_tint_gm']:+.3f}) | RGB {ns['neutral_rgb_mean']}"
                )
            else:
                print(
                    f"  Neutral sample    : UNRELIABLE ({', '.join(ns.get('unreliable_reasons', []))})"
                )
        if "color" in item and item["color"] is not None:
            col = item["color"]
            pal_str = ", ".join(f"{c['hex']}({c['pct']:.1f}%)" for c in col.get("dominant_palette", [])[:4])
            print(
                f"  Color & banding   : unique {col['unique_colors_count']:,} | "
                f"banding={col['banding_detected']} (score {col['banding_score']:.3f}, area {col['banding_region_pct']:.2f}%)"
                + (f" | lossy_warn=True" if col.get("lossy_source_warning") else "")
            )
            if pal_str:
                print(f"  Dominant palette  : {pal_str}")
        if "hdr" in item and item["hdr"] is not None:
            hd = item["hdr"]
            if hd.get("hdr_status") == "verified_hdr":
                print(
                    f"  HDR verification  : VERIFIED ({hd['transfer_function']}, {hd['bit_depth']}-bit, {hd.get('color_primaries')}) | "
                    f"peak {hd['peak_nits']} nits | p99 {hd['p99_nits']} nits | "
                    f">203 nits {hd['above_reference_white_pct']}% | wide-gamut {hd['wide_gamut_outside_srgb_pct']}%"
                )
            else:
                print(
                    f"  HDR verification  : {hd.get('hdr_status', 'unverifiable').upper()} — {hd.get('status_message', 'unverifiable')}"
                )
        if "roi" in item and item["roi"] is not None:
            r = item["roi"]
            d = r["roi_vs_bg_deltas"]
            if r.get("roi_status") == "inconclusive" or d.get("detail_density_ratio") is None:
                reason = r.get("roi_inconclusive_reason", "insufficient_background_area")
                print(
                    f"  ROI ({r['mode']:6s})      : box% {r['box_pct']} | INCONCLUSIVE ({reason}) | "
                    f"HUD suspected={r['suspected_hud_or_overlay_contamination']}"
                )
            else:
                print(
                    f"  ROI ({r['mode']:6s})      : box% {r['box_pct']} | detail ratio {d['detail_density_ratio']:.2f}x | "
                    f"HUD suspected={r['suspected_hud_or_overlay_contamination']}"
                )
        if "diagnostics" in item:
            conf = item["diagnostics"]["confidence"]
            diags = item["diagnostics"]["probable_diagnoses"]
            print(f"  Confidence        : {conf['level']} ({conf['score']:.2f}) | Diagnoses: {len(diags)}")
            for d_item in diags:
                ep = d_item.get("epistemic_label", d_item.get("epistemic_status", ""))
                ep_tag = f" [{ep}]" if ep else ""
                zm_tag = " [3x zoom verify]" if d_item.get("zoom_verification_required") else ""
                print(f"    - [{d_item['severity']}]{ep_tag}{zm_tag} {d_item['id']}: {d_item['hypothesis']}")
        if item.get("validation_warnings"):
            for w_msg in item["validation_warnings"]:
                print(f"  Warning           : {w_msg}")
        if "artifacts" in item:
            for k, v in item["artifacts"].items():
                print(f"  Artifact ({k:14s}): {v}")
        print()
    if payload.get("fps") is not None:
        _print_fps_section(payload["fps"], payload.get("fps_diagnostics"))
    if payload.get("multiscene") is not None:
        ms = payload["multiscene"]
        print("[Multi-Scene Calibration Report]")
        print(
            f"  Scenes            : {ms['scene_count']} | passed={ms['scenes_passed']} | "
            f"failed={ms['scenes_failed']} | verdict={ms.get('overall_verdict')}"
        )
        for sc in ms.get("scenes", []):
            print(f"    - {sc['scene']}: {sc['status']} (pass={sc['passed_count']}, fail={sc['failed_count']})")
        for reg in ms.get("cross_scene_regressions", []):
            print(f"  REGRESSION        : {reg.get('summary')}")
        print()
    if payload.get("radiograph") is not None:
        rad = payload["radiograph"]
        print("[Radiograph Calibration Reference]")
        print(f"  DISCLAIMER        : {rad.get('disclaimer')}")
        print(
            f"  Status            : {rad.get('status')} | format={rad.get('format')} | "
            f"bit_depth={rad.get('source_bit_depth')}->{rad.get('effective_bit_depth')} | "
            f"phi_present={rad.get('phi_present')}"
        )
        m = rad.get("measurements")
        if isinstance(m, dict):
            print(
                f"  Tonal/Noise/Blur  : P99-P01={m.get('global_contrast_p99_p01')} | "
                f"P95-P05={m.get('global_contrast_p95_p05')} | "
                f"blk={m.get('clipped_blacks_pct')}% | wht={m.get('clipped_whites_pct')}% | "
                f"noise={m.get('noise_sigma_norm')} | blur={m.get('blur_score')}"
            )
        for w_msg in rad.get("warnings", []):
            print(f"  Warning           : {w_msg}")
        print()


def wants_report(args: argparse.Namespace) -> bool:
    return bool(args.report is not None or args.summary or args.query or args.verify or args.answer)


def print_report_view(args: argparse.Namespace, build) -> bool:
    """Write --report and print the requested view of it. True when something was printed."""
    report = build()
    if args.report is not None:
        atomic_write_json(report, args.report)
    if args.answer:
        view = answer(report, args.claims)
        if args.answer_out is not None:
            atomic_write_json(view, args.answer_out)
        print(dumps_strict_json(view))
    elif args.verify:
        print(dumps_strict_json({"analysis_id": report["analysis_id"], **verify(report, args.claims)}))
    elif args.query:
        patterns = [p.strip() for p in args.query.split(",") if p.strip()]
        print(dumps_strict_json({"analysis_id": report["analysis_id"], "measurements": query(report, patterns)}))
    elif args.summary:
        print(dumps_strict_json(summarize(report)))
    else:
        return False
    return True


def emit_media(args: argparse.Namespace, payload: dict, shown: dict) -> int:
    """Same outputs for video, sequence and audio payloads; ``shown`` is the shortened stdout version."""
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if not (wants_report(args) and print_report_view(args, lambda: build_media_report(payload, source_files(args)))):
        print(dumps_strict_json(shown))
    return 0


def emit(
    payload: dict[str, Any],
    args: argparse.Namespace,
    environment: dict[str, Any] | None,
    grid_spec: tuple[int, int],
) -> int:
    """Write the requested files and print exactly one of: verification, query, summary, JSON or text."""
    if args.json_out is not None:
        atomic_write_json(payload, args.json_out)
    if wants_report(args) and print_report_view(args, lambda: build_report(payload, environment, source_files(args))):
        return 0
    if args.json:
        print(dumps_strict_json(payload))
        return 0
    _print_text_report(payload, grid_spec)
    return 0
