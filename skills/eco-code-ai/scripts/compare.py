#!/usr/bin/env python3
"""Compare two JSON reports from measure.py without claiming functional equivalence."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


METRICS = ("duration_seconds", "cpu_seconds", "sampled_cpu_seconds", "peak_rss_bytes", "energy_total_joules")


def samples(report: dict[str, Any], metric: str) -> list[float]:
    values = []
    for run in report.get("runs", []):
        value = run.get(metric)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    return values


def metric_comparison(before: list[float], after: list[float]) -> dict[str, Any]:
    if not before or not after:
        return {"status": "unavailable", "baseline": None, "candidate": None, "change_percent_from_medians": None}
    before_median = statistics.median(before)
    after_median = statistics.median(after)
    percent = None if before_median == 0 else (after_median - before_median) / before_median * 100
    if len(before) < 3 or len(after) < 3 or len(before) != len(after):
        return {
            "status": "inconclusive_insufficient_or_unequal_samples",
            "baseline": {"median": before_median, "minimum": min(before), "maximum": max(before), "runs": len(before)},
            "candidate": {"median": after_median, "minimum": min(after), "maximum": max(after), "runs": len(after)},
            "change_percent_from_medians": percent,
        }
    # Entire observed ranges must separate before calling a change clear. This is
    # deliberately conservative and is not a statistical significance test.
    before_min, before_max = min(before), max(before)
    after_min, after_max = min(after), max(after)
    if before_max < after_min:
        status = "higher_across_observed_ranges"
    elif after_max < before_min:
        status = "lower_across_observed_ranges"
    elif before_median == after_median and before_min == after_min and before_max == after_max:
        status = "unchanged_in_observed_samples"
    else:
        status = "ranges_overlap_or_samples_are_insufficient"
    return {
        "status": status,
        "baseline": {"median": before_median, "minimum": before_min, "maximum": before_max, "runs": len(before)},
        "candidate": {"median": after_median, "minimum": after_min, "maximum": after_max, "runs": len(after)},
        "change_percent_from_medians": percent,
    }


def compare_reports(
    baseline: dict[str, Any], candidate: dict[str, Any], functional_status: str, mode: str
) -> dict[str, Any]:
    metrics = {
        metric: metric_comparison(samples(baseline, metric), samples(candidate, metric))
        for metric in METRICS
    }
    measured = [item["status"] for item in metrics.values() if item["status"] != "unavailable"]
    lower = any(status == "lower_across_observed_ranges" for status in measured)
    higher = any(status == "higher_across_observed_ranges" for status in measured)
    uncertain = any(status in {
        "ranges_overlap_or_samples_are_insufficient",
        "inconclusive_insufficient_or_unequal_samples",
    } for status in measured)

    baseline_runs_ok = bool(baseline.get("runs")) and all(
        run.get("exit_code") == 0 and not run.get("timed_out", False) for run in baseline["runs"]
    )
    candidate_runs_ok = bool(candidate.get("runs")) and all(
        run.get("exit_code") == 0 and not run.get("timed_out", False) for run in candidate["runs"]
    )
    # Different measuring conditions make the numbers incomparable; a different command or folder may be intended.
    mismatched = [key for key in ("schema_version", "sandbox", "limits") if baseline.get(key) != candidate.get(key)]
    notes = [f"{key} differs; confirm both runs did the same work"
             for key in ("command", "cwd") if baseline.get(key) != candidate.get(key)]
    if functional_status == "failed":
        decision = "reject_functional_regression"
    elif functional_status != "passed":
        decision = "inconclusive_functional_validation_not_passed"
    elif not baseline_runs_ok or not candidate_runs_ok:
        decision = "inconclusive_measurement_run_failed_or_missing"
    elif mismatched:
        decision = "inconclusive_incomparable_measurement_conditions"
    elif higher and lower:
        decision = "tradeoff_requires_review"
    elif higher:
        decision = "measured_regression"
    elif uncertain:
        decision = "inconclusive_observed_ranges_overlap"
    elif lower:
        decision = "measured_resource_or_time_improvement"
    else:
        decision = "inconclusive_no_measured_improvement"

    return {
        "schema_version": 1,
        "mode": mode,
        "functional_status": functional_status,
        "decision": decision,
        "measurement_runs_valid": baseline_runs_ok and candidate_runs_ok,
        "metrics": metrics,
        "mismatched_conditions": mismatched,
        "comparability_notes": notes,
        "interpretation_note": "Ranges describe observed samples; they are not confidence intervals or a statistical significance test. RSS is sampled from the visible process tree.",
        "fidelity_note": "This report trusts the supplied functional status; it does not run or prove functional or visual tests.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--functional-status", choices=("passed", "failed", "not-run"), default="not-run")
    parser.add_argument("--mode", choices=("preserve", "balanced", "constrained-hardware"), default="preserve")
    parser.add_argument("--budget-note", help="record the user-defined limits for balanced/constrained comparisons")
    args = parser.parse_args(argv)
    if args.mode != "preserve" and not args.budget_note:
        parser.error("--mode balanced/constrained-hardware requires --budget-note with the user's limits")
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: could not read measurement JSON: {exc}", file=sys.stderr)
        return 2
    if not all(isinstance(document, dict) and isinstance(document.get("runs"), list) for document in (baseline, candidate)):
        print("error: both inputs must be EcoCode measurement JSON with a runs array", file=sys.stderr)
        return 2
    report = compare_reports(baseline, candidate, args.functional_status, args.mode)
    report["budget_note"] = args.budget_note
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
