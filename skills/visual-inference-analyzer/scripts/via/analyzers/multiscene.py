"""Multi-scene tonal/quality calibration evaluation and cross-scene regression detection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

# Known nested sub-dictionaries inside standard VIA single-image reports
_KNOWN_SECTIONS: tuple[str, ...] = (
    "tonal_and_light",
    "oversharpening",
    "color",
    "hdr",
    "roi",
    "pixel_diff_vs_ref",
    "objective_measurements",
    "metrics",
    "spatial_detail",
    "sharpness_and_noise",
)

# Default summary snapshot metrics when no explicit targets are configured
_SUMMARY_SNAPSHOT_METRICS: tuple[str, ...] = (
    "mean_luma",
    "effective_contrast_p99_p01",
    "effective_contrast_p95_p05",
    "crushed_blacks_pct",
    "blown_highlights_pct",
    "entropy_bits",
    "noise_sigma",
    "banding_score",
)


def _safe_float(val: float | None, ndigits: int = 4) -> float | None:
    """Return a JSON-safe rounded Python float or None if non-finite."""
    if val is None or not math.isfinite(val):
        return None
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _as_finite_float(val: Any) -> float | None:
    """Convert numeric value (excluding booleans) to finite float, else None."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    return None


def _parse_bound_pair(spec: Any, metric_name: str) -> tuple[float | None, float | None]:
    """Parse target range spec from `[min, max]` list/tuple or `{"min": ..., "max": ...}` dict."""
    if isinstance(spec, (list, tuple)):
        if len(spec) != 2:
            raise ValueError(f"Target range for '{metric_name}' must have exactly 2 elements [min, max].")
        lo_raw, hi_raw = spec[0], spec[1]
    elif isinstance(spec, dict):
        lo_raw = spec.get("min")
        hi_raw = spec.get("max")
    else:
        raise ValueError(
            f"Target range for '{metric_name}' must be [min, max] or {{'min': ..., 'max': ...}}, got {type(spec).__name__}."
        )

    lo = None if lo_raw is None else _as_finite_float(lo_raw)
    hi = None if hi_raw is None else _as_finite_float(hi_raw)
    if lo_raw is not None and lo is None:
        raise ValueError(f"Invalid non-finite min bound for '{metric_name}': {lo_raw!r}")
    if hi_raw is not None and hi is None:
        raise ValueError(f"Invalid non-finite max bound for '{metric_name}': {hi_raw!r}")
    if lo is not None and hi is not None and lo > hi:
        raise ValueError(f"Invalid target range for '{metric_name}': min ({lo}) > max ({hi}).")
    return lo, hi


def load_targets_json(path: str | Path) -> dict[str, Any]:
    """Load and validate a multi-scene targets JSON file.

    Supported schema::

        {
          "defaults": {
            "effective_contrast_p99_p01": [0.40, 0.95],
            "crushed_blacks_pct": [0.0, 20.0]
          },
          "scenes": {
            "night_cave": {
              "crushed_blacks_pct": [0.0, 75.0]
            }
          }
        }
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Targets JSON file not found: {p}")

    raw_text = p.read_text(encoding="utf-8-sig")
    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError("Targets JSON root must be an object with 'defaults' and/or 'scenes'.")

    defaults_raw = data.get("defaults") or {}
    scenes_raw = data.get("scenes") or {}
    if not isinstance(defaults_raw, dict):
        raise ValueError("'defaults' in targets JSON must be a dict mapping metric -> [min, max].")
    if not isinstance(scenes_raw, dict):
        raise ValueError("'scenes' in targets JSON must be a dict mapping scene_name -> {metric: [min, max]}.")

    norm_defaults: dict[str, list[float | None]] = {}
    for m_name, spec in defaults_raw.items():
        lo, hi = _parse_bound_pair(spec, str(m_name))
        norm_defaults[str(m_name)] = [lo, hi]

    norm_scenes: dict[str, dict[str, list[float | None]]] = {}
    for s_name, s_metrics in scenes_raw.items():
        if not isinstance(s_metrics, dict):
            raise ValueError(f"Scene target entry '{s_name}' must be a dict of metric -> [min, max].")
        norm_scenes[str(s_name)] = {}
        for m_name, spec in s_metrics.items():
            lo, hi = _parse_bound_pair(spec, f"{s_name}.{m_name}")
            norm_scenes[str(s_name)][str(m_name)] = [lo, hi]

    return {"defaults": norm_defaults, "scenes": norm_scenes}


def _extract_scene_identifiers(report: dict[str, Any], index: int) -> tuple[str, list[str]]:
    """Return (canonical_display_name, candidate_match_keys) for a scene report."""
    keys: list[str] = []

    for field in ("scene", "scene_name", "name", "id"):
        val = report.get(field)
        if isinstance(val, str) and val.strip():
            keys.append(val.strip())

    for path_field in ("file", "image_path", "path", "input_path"):
        val = report.get(path_field)
        if isinstance(val, str) and val.strip():
            p = Path(val.strip())
            if p.stem:
                keys.append(p.stem)
            if p.name:
                keys.append(p.name)
            keys.append(val.strip())

    # Deduplicate preserving order
    dedup: list[str] = []
    seen: set[str] = set()
    for k in keys:
        if k not in seen:
            seen.add(k)
            dedup.append(k)

    display_name = dedup[0] if dedup else f"scene_{index}"
    dedup.append(str(index))
    return display_name, dedup


def _extract_metric_value(report: dict[str, Any], metric_key: str) -> float | None:
    """Resolve a dotted or flat metric name from a VIA report or flat scene dictionary."""
    # 0. "regions.<region or entity name>.<metric>" from an analysis run with --regions
    if metric_key.startswith("regions."):
        parts = metric_key.split(".")
        section = report.get("regions")
        items = section.get("items", []) if isinstance(section, dict) else []
        for item in items:
            if len(parts) >= 3 and parts[1] in (item.get("name"), item.get("entity")):
                cur: Any = item
                for part in parts[2:]:
                    cur = cur.get(part) if isinstance(cur, dict) else None
                return _as_finite_float(cur)
        return None

    # 1. Dotted path lookup (e.g. "tonal_and_light.crushed_blacks_pct")
    if "." in metric_key:
        cur: Any = report
        for part in metric_key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        return _as_finite_float(cur)

    # 2. Direct top-level lookup
    if metric_key in report:
        val = _as_finite_float(report[metric_key])
        if val is not None:
            return val

    # 3. Search known VIA sub-sections (1 level deep, plus nested sub-dicts like roi_vs_bg_deltas)
    for sec in _KNOWN_SECTIONS:
        sub = report.get(sec)
        if isinstance(sub, dict):
            if metric_key in sub:
                val = _as_finite_float(sub[metric_key])
                if val is not None:
                    return val
            # Check nested dicts inside known sections (e.g., percentiles_luma, roi_vs_bg_deltas)
            for sub_val in sub.values():
                if isinstance(sub_val, dict) and metric_key in sub_val:
                    val = _as_finite_float(sub_val[metric_key])
                    if val is not None:
                        return val

    return None


def _resolve_scene_targets(
    match_keys: list[str],
    targets_config: dict[str, Any] | None,
) -> tuple[dict[str, tuple[float | None, float | None]], str | None]:
    """Merge default targets with scene-specific overrides matched by name, stem, or index."""
    if not targets_config:
        return {}, None

    defaults_raw = targets_config.get("defaults") or {}
    scenes_raw = targets_config.get("scenes") or {}

    merged: dict[str, tuple[float | None, float | None]] = {}
    if isinstance(defaults_raw, dict):
        for m_name, spec in defaults_raw.items():
            merged[str(m_name)] = _parse_bound_pair(spec, str(m_name))

    matched_key: str | None = None
    if isinstance(scenes_raw, dict) and scenes_raw:
        # Exact match first
        for mk in match_keys:
            if mk in scenes_raw:
                matched_key = mk
                break
        # Case-insensitive exact match fallback
        if matched_key is None:
            lower_map = {str(k).lower(): str(k) for k in scenes_raw.keys()}
            for mk in match_keys:
                if mk.lower() in lower_map:
                    matched_key = lower_map[mk.lower()]
                    break

        if matched_key is not None:
            override = scenes_raw[matched_key]
            if isinstance(override, dict):
                for m_name, spec in override.items():
                    merged[str(m_name)] = _parse_bound_pair(spec, f"{matched_key}.{m_name}")

    return merged, matched_key


def _eval_metric_against_bounds(
    value: float | None,
    lo: float | None,
    hi: float | None,
) -> dict[str, Any]:
    """Evaluate a single numeric value against [lo, hi] bounds."""
    if value is None:
        return {
            "value": None,
            "target_min": _safe_float(lo, 4),
            "target_max": _safe_float(hi, 4),
            "status": "missing",
            "delta": None,
            "violation": None,
        }

    if lo is not None and value < lo:
        delta = value - lo  # negative
        violation = lo - value
        status = "below_min"
    elif hi is not None and value > hi:
        delta = value - hi  # positive
        violation = value - hi
        status = "above_max"
    else:
        delta = 0.0
        violation = 0.0
        status = "pass"

    return {
        "value": _safe_float(value, 4),
        "target_min": _safe_float(lo, 4),
        "target_max": _safe_float(hi, 4),
        "status": status,
        "delta": _safe_float(delta, 4),
        "violation": _safe_float(violation, 4),
    }


def _match_baseline_report(
    scene_keys: list[str],
    index: int,
    baseline_reports: list[dict[str, Any]],
    baseline_key_index: dict[str, int],
    same_length: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    """Match a candidate scene to its corresponding baseline scene by key/stem or positional index."""
    for mk in scene_keys[:-1]:  # exclude trailing stringified index from name matching
        lk = mk.lower()
        if lk in baseline_key_index:
            b_idx = baseline_key_index[lk]
            b_name, _ = _extract_scene_identifiers(baseline_reports[b_idx], b_idx)
            return baseline_reports[b_idx], b_name

    if same_length and 0 <= index < len(baseline_reports):
        b_name, _ = _extract_scene_identifiers(baseline_reports[index], index)
        return baseline_reports[index], b_name

    return None, None


def evaluate_multiscene(
    scene_reports: list[dict[str, Any]],
    targets_config: dict[str, Any] | None = None,
    *,
    baseline_reports: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate multiple VIA scene reports against per-scene target ranges and optional baselines.

    Parameters
    ----------
    scene_reports : list[dict[str, Any]]
        List of single-scene VIA metric dictionaries (or flat dicts with scene names and metrics).
    targets_config : dict[str, Any] | None, default None
        Optional config dict with ``"defaults"`` and/or ``"scenes"`` mapping metric names to
        ``[min, max]`` bounds (loaded directly or via :func:`load_targets_json`).
    baseline_reports : list[dict[str, Any]] | None, default None
        Optional list of pre-change baseline reports to detect improvements and cross-scene
        regressions (e.g., improving scene A while breaking scene B).

    Returns
    -------
    dict[str, Any]
        JSON-safe multi-scene evaluation summary including per-scene results, cross-scene
        regression list, ``overall_verdict``, and a compact table-ready summary.
    """
    warnings_list: list[str] = []
    if not scene_reports:
        return {
            "scene_count": 0,
            "targets_configured": bool(targets_config),
            "baseline_compared": baseline_reports is not None,
            "overall_pass": None,
            "overall_verdict": "unchanged" if baseline_reports is not None else None,
            "scenes_passed": 0,
            "scenes_failed": 0,
            "scenes_without_targets": 0,
            "scenes": [],
            "improved_scenes": [],
            "regressed_scenes": [],
            "cross_scene_regressions": [],
            "table_columns": ["scene", "status", "passed", "failed", "missing"],
            "table_rows": [],
            "warnings": ["No scene reports provided for multi-scene evaluation."],
        }

    # Build baseline lookup by normalized scene key
    baseline_key_index: dict[str, int] = {}
    if baseline_reports is not None:
        for b_idx, b_rep in enumerate(baseline_reports):
            if not isinstance(b_rep, dict):
                continue
            _, b_keys = _extract_scene_identifiers(b_rep, b_idx)
            for bk in b_keys[:-1]:
                lk = bk.lower()
                if lk not in baseline_key_index:
                    baseline_key_index[lk] = b_idx
        if len(baseline_reports) != len(scene_reports):
            warnings_list.append(
                f"Baseline scene count ({len(baseline_reports)}) differs from candidate scene "
                f"count ({len(scene_reports)}); matching by scene name/stem only."
            )

    same_length = baseline_reports is not None and len(baseline_reports) == len(scene_reports)

    scene_results: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    scenes_passed = 0
    scenes_failed = 0
    scenes_without_targets = 0

    improved_scenes: list[str] = []
    regressed_scenes: list[str] = []
    raw_regressions: list[dict[str, Any]] = []
    raw_improvements: list[dict[str, Any]] = []

    for idx, rep in enumerate(scene_reports):
        if not isinstance(rep, dict):
            warnings_list.append(f"Skipped non-dict scene report at index {idx}.")
            continue

        scene_name, match_keys = _extract_scene_identifiers(rep, idx)
        targets, matched_target_key = _resolve_scene_targets(match_keys, targets_config)

        base_rep: dict[str, Any] | None = None
        base_name: str | None = None
        if baseline_reports is not None:
            base_rep, base_name = _match_baseline_report(
                match_keys, idx, baseline_reports, baseline_key_index, same_length
            )
            if base_rep is None:
                warnings_list.append(f"No matching baseline report found for scene '{scene_name}'.")

        metric_evals: dict[str, dict[str, Any]] = {}
        passed_cnt = 0
        failed_cnt = 0
        missing_cnt = 0
        failed_metrics: list[str] = []

        scene_improved_metrics: list[str] = []
        scene_regressed_metrics: list[str] = []

        for m_name, (lo, hi) in targets.items():
            cand_val = _extract_metric_value(rep, m_name)
            ev = _eval_metric_against_bounds(cand_val, lo, hi)

            if ev["status"] == "pass":
                passed_cnt += 1
            elif ev["status"] in ("below_min", "above_max"):
                failed_cnt += 1
                failed_metrics.append(m_name)
            else:
                missing_cnt += 1

            # Compare against matched baseline if available
            if base_rep is not None:
                base_val = _extract_metric_value(base_rep, m_name)
                base_ev = _eval_metric_against_bounds(base_val, lo, hi)
                raw_delta = (
                    (cand_val - base_val)
                    if (cand_val is not None and base_val is not None)
                    else None
                )
                ev["baseline_value"] = base_ev["value"]
                ev["baseline_status"] = base_ev["status"]
                ev["delta_vs_baseline"] = _safe_float(raw_delta, 4)

                b_viol = base_ev["violation"]
                c_viol = ev["violation"]
                change_label = "unchanged"

                if b_viol is not None and c_viol is not None:
                    if base_ev["status"] == "pass" and ev["status"] in ("below_min", "above_max"):
                        change_label = "regressed_newly_failed"
                    elif c_viol > b_viol + 1e-6:
                        change_label = "regressed_worsened"
                    elif base_ev["status"] in ("below_min", "above_max") and ev["status"] == "pass":
                        change_label = "improved_fixed"
                    elif c_viol < b_viol - 1e-6:
                        change_label = "improved_closer"

                ev["change_vs_baseline"] = change_label

                if change_label.startswith("regressed"):
                    scene_regressed_metrics.append(m_name)
                    raw_regressions.append(
                        {
                            "scene": scene_name,
                            "metric": m_name,
                            "regression_type": change_label,
                            "baseline_value": base_ev["value"],
                            "candidate_value": ev["value"],
                            "delta_vs_baseline": ev["delta_vs_baseline"],
                            "target_min": ev["target_min"],
                            "target_max": ev["target_max"],
                            "baseline_status": base_ev["status"],
                            "candidate_status": ev["status"],
                        }
                    )
                elif change_label.startswith("improved"):
                    scene_improved_metrics.append(m_name)
                    raw_improvements.append(
                        {
                            "scene": scene_name,
                            "metric": m_name,
                            "improvement_type": change_label,
                            "baseline_value": base_ev["value"],
                            "candidate_value": ev["value"],
                            "delta_vs_baseline": ev["delta_vs_baseline"],
                        }
                    )

            metric_evals[m_name] = ev

        if not targets:
            scene_status = "no_targets"
            scenes_without_targets += 1
        elif failed_cnt > 0:
            scene_status = "fail"
            scenes_failed += 1
        elif passed_cnt > 0:
            scene_status = "pass"
            scenes_passed += 1
        else:
            scene_status = "incomplete"

        # Compact metric snapshot for quick table inspection
        snapshot_keys = list(targets.keys()) if targets else list(_SUMMARY_SNAPSHOT_METRICS)
        metrics_snapshot: dict[str, float | None] = {}
        for sk in snapshot_keys:
            v = _extract_metric_value(rep, sk)
            if v is not None or sk in targets:
                metrics_snapshot[sk] = _safe_float(v, 4)

        if scene_regressed_metrics:
            regressed_scenes.append(scene_name)
        elif scene_improved_metrics:
            improved_scenes.append(scene_name)

        scene_change = "unchanged"
        if scene_regressed_metrics and scene_improved_metrics:
            scene_change = "tradeoff"
        elif scene_regressed_metrics:
            scene_change = "regressed"
        elif scene_improved_metrics:
            scene_change = "improved"

        scene_entry: dict[str, Any] = {
            "scene": scene_name,
            "index": idx,
            "matched_target_key": matched_target_key,
            "status": scene_status,
            "passed_count": passed_cnt,
            "failed_count": failed_cnt,
            "missing_count": missing_cnt,
            "failed_metrics": failed_metrics,
            "metrics": metric_evals,
            "metrics_snapshot": metrics_snapshot,
        }
        if baseline_reports is not None:
            scene_entry["baseline_scene"] = base_name
            scene_entry["change_vs_baseline"] = scene_change
            scene_entry["improved_metrics"] = scene_improved_metrics
            scene_entry["regressed_metrics"] = scene_regressed_metrics

        scene_results.append(scene_entry)

        row: dict[str, Any] = {
            "scene": scene_name,
            "status": scene_status,
            "passed": passed_cnt,
            "failed": failed_cnt,
            "missing": missing_cnt,
            "failed_metrics": ", ".join(failed_metrics) if failed_metrics else "-",
        }
        if baseline_reports is not None:
            row["vs_baseline"] = scene_change
        table_rows.append(row)

    # Build cross-scene regressions with explicit cross-scene tradeoff context
    improved_scene_names = sorted({item["scene"] for item in raw_improvements})
    cross_scene_regressions: list[dict[str, Any]] = []
    for reg in raw_regressions:
        other_improved = [s for s in improved_scene_names if s != reg["scene"]]
        reg_copy = dict(reg)
        reg_copy["improved_other_scenes"] = other_improved
        if other_improved:
            reg_copy["summary"] = (
                f"Tradeoff regression: improved {', '.join(other_improved)} but regressed "
                f"'{reg['scene']}' on {reg['metric']} ({reg['baseline_value']} -> {reg['candidate_value']}, "
                f"target [{reg['target_min']}, {reg['target_max']}])."
            )
        else:
            reg_copy["summary"] = (
                f"Regression on '{reg['scene']}' ({reg['metric']}: {reg['baseline_value']} -> "
                f"{reg['candidate_value']}, target [{reg['target_min']}, {reg['target_max']}])."
            )
        cross_scene_regressions.append(reg_copy)

    # Determine overall_verdict (when baseline compared) and overall_pass
    overall_verdict: str | None = None
    if baseline_reports is not None:
        has_reg = len(raw_regressions) > 0
        has_imp = len(raw_improvements) > 0
        if has_reg and has_imp:
            overall_verdict = "tradeoff_regression"
        elif has_reg:
            overall_verdict = "regressed"
        elif has_imp:
            overall_verdict = "improved_all"
        else:
            overall_verdict = "unchanged"

    evaluated_with_targets = scenes_passed + scenes_failed
    if evaluated_with_targets > 0:
        overall_pass: bool | None = scenes_failed == 0
    else:
        overall_pass = None

    table_columns = ["scene", "status", "passed", "failed", "missing", "failed_metrics"]
    if baseline_reports is not None:
        table_columns.append("vs_baseline")

    return {
        "scene_count": len(scene_results),
        "targets_configured": bool(targets_config),
        "baseline_compared": baseline_reports is not None,
        "overall_pass": overall_pass,
        "overall_verdict": overall_verdict,
        "scenes_passed": scenes_passed,
        "scenes_failed": scenes_failed,
        "scenes_without_targets": scenes_without_targets,
        "scenes": scene_results,
        "improved_scenes": improved_scenes,
        "regressed_scenes": regressed_scenes,
        "cross_scene_regressions": cross_scene_regressions,
        "table_columns": table_columns,
        "table_rows": table_rows,
        "warnings": warnings_list,
    }
