from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare import compare_reports


def report(durations, rss, energy):
    return {
        "runs": [
            {"duration_seconds": d, "sampled_cpu_seconds": d / 2, "peak_rss_bytes": m, "energy_total_joules": e, "exit_code": 0, "timed_out": False}
            for d, m, e in zip(durations, rss, energy)
        ]
    }


class CompareTests(unittest.TestCase):
    def test_synthetic_consistent_decrease_reports_measured_improvement(self) -> None:
        baseline = report([1.0, 1.1, 1.0], [100, 101, 100], [20, 21, 20])
        candidate = report([0.8, 0.9, 0.8], [90, 91, 90], [15, 16, 15])
        result = compare_reports(baseline, candidate, "passed", "preserve")
        self.assertEqual(result["decision"], "measured_resource_or_time_improvement")
        self.assertEqual(result["metrics"]["energy_total_joules"]["status"], "lower_across_observed_ranges")

    def test_synthetic_memory_improvement_energy_regression_is_tradeoff(self) -> None:
        baseline = report([1, 1, 1], [100, 101, 99], [10, 11, 9])
        candidate = report([1, 1, 1], [80, 81, 79], [15, 16, 14])
        result = compare_reports(baseline, candidate, "passed", "balanced")
        self.assertEqual(result["decision"], "tradeoff_requires_review")

    def test_functional_failure_vetoes_faster_candidate(self) -> None:
        baseline = report([2, 2], [100, 100], [20, 20])
        candidate = report([1, 1], [50, 50], [10, 10])
        result = compare_reports(baseline, candidate, "failed", "preserve")
        self.assertEqual(result["decision"], "reject_functional_regression")

    def test_unavailable_energy_is_not_zero_and_overlapping_ranges_are_inconclusive(self) -> None:
        baseline = report([1.0, 1.2], [100, 110], [None, None])
        candidate = report([1.05, 1.15], [95, 115], [None, None])
        result = compare_reports(baseline, candidate, "passed", "preserve")
        energy = result["metrics"]["energy_total_joules"]
        self.assertEqual(energy["status"], "unavailable")
        self.assertIsNone(energy["baseline"])
        self.assertEqual(result["decision"], "inconclusive_observed_ranges_overlap")

    def test_nonzero_measurement_run_cannot_be_accepted(self) -> None:
        baseline = report([1, 1, 1], [100, 100, 100], [10, 10, 10])
        candidate = report([0.5, 0.5, 0.5], [50, 50, 50], [5, 5, 5])
        candidate["runs"][0]["exit_code"] = 2
        result = compare_reports(baseline, candidate, "passed", "preserve")
        self.assertEqual(result["decision"], "inconclusive_measurement_run_failed_or_missing")

    def test_different_measuring_conditions_are_not_comparable(self) -> None:
        baseline = report([2, 2, 2], [100, 100, 100], [20, 20, 20])
        candidate = report([1, 1, 1], [50, 50, 50], [10, 10, 10])
        baseline["sandbox"], candidate["sandbox"] = "bubblewrap", "none"
        result = compare_reports(baseline, candidate, "passed", "preserve")
        self.assertEqual(result["decision"], "inconclusive_incomparable_measurement_conditions")
        self.assertEqual(result["mismatched_conditions"], ["sandbox"])


if __name__ == "__main__":
    unittest.main()
