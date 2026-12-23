from __future__ import annotations

import sys
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import host_probe
from measure import process_tree_usage


class HostProbeTests(unittest.TestCase):
    def test_package_energy_delta_and_no_subdomain_double_count(self) -> None:
        domains = [
            {"name": "package-0", "energy_file": "p", "max_energy_range_uj": 1_000_000},
            {"name": "dram", "energy_file": "d", "max_energy_range_uj": 1_000_000},
        ]
        rows = host_probe.energy_deltas(domains, {"p": 900_000, "d": 100_000}, {"p": 100_000, "d": 300_000})
        self.assertAlmostEqual(rows[0]["joules"], 0.2)
        self.assertAlmostEqual(rows[1]["joules"], 0.2)
        self.assertAlmostEqual(host_probe.package_energy_joules(rows), 0.2)
        self.assertEqual(rows[0]["measurement"], "direct_counter_delta")

    def test_unknown_counter_reset_is_omitted_not_zero(self) -> None:
        domain = {"name": "package-0", "energy_file": "p", "max_energy_range_uj": None}
        self.assertEqual(host_probe.energy_deltas([domain], {"p": 9}, {"p": 3}), [])
        self.assertIsNone(host_probe.package_energy_joules([]))

    def test_discover_reads_nested_powercap_zones(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "intel-rapl:0"
            child = package / "intel-rapl:0:0"
            child.mkdir(parents=True)
            (package / "name").write_text("package-0", encoding="utf-8")
            (package / "energy_uj").write_text("100", encoding="ascii")
            (package / "max_energy_range_uj").write_text("1000", encoding="ascii")
            (child / "name").write_text("dram", encoding="utf-8")
            (child / "energy_uj").write_text("20", encoding="ascii")
            found = host_probe.discover_energy_domains(root)
        self.assertEqual({row["name"] for row in found}, {"package-0", "dram"})
        self.assertEqual({row["max_energy_range_uj"] for row in found}, {None, 1000})

    def test_ram_and_vram_are_separate_and_missing_vram_stays_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / "proc"
            powercap = root / "sys" / "class" / "powercap"
            proc.mkdir()
            powercap.mkdir(parents=True)
            (proc / "cpuinfo").write_text("model name : Example CPU\n", encoding="utf-8")
            (proc / "meminfo").write_text("MemTotal:       1024 kB\n", encoding="ascii")
            with patch("host_probe.shutil.which", return_value=None):
                result = host_probe.detect_host(root / "sys", proc)
        self.assertEqual(result["cpu"]["model"], "Example CPU")
        self.assertEqual(result["memory"]["ram_total_bytes"], 1024 * 1024)
        self.assertIsNone(result["memory"]["vram_total_mib"])
        self.assertEqual(result["energy"]["status"], "unavailable")

    def test_cpu_index_is_not_mistaken_for_cpu_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / "cpuinfo").write_text("processor : 0\nmodel name : Example CPU\n", encoding="utf-8")
            self.assertEqual(host_probe._cpu_model(proc), "Example CPU")

    def test_rss_counts_visible_descendants_not_unrelated_processes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            self._process(proc, 100, 1, 10, 1)
            self._process(proc, 101, 100, 20, 2)
            self._process(proc, 102, 1, 900, 100)
            usage = process_tree_usage(100, proc)
            self.assertIsNotNone(usage)
            assert usage is not None
            self.assertEqual(usage[0], 30 * 1024)
            self.assertAlmostEqual(usage[1], 3 / os.sysconf("SC_CLK_TCK"))

    @staticmethod
    def _process(proc: Path, pid: int, ppid: int, rss_kib: int, cpu_ticks: int) -> None:
        process = proc / str(pid)
        process.mkdir()
        fields = ["S", str(ppid)] + ["0"] * 9 + [str(cpu_ticks), "0"]
        (process / "stat").write_text(f"{pid} (test name) {' '.join(fields)}\n", encoding="ascii")
        (process / "status").write_text(f"Name:\ttest\nVmRSS:\t{rss_kib} kB\n", encoding="ascii")


if __name__ == "__main__":
    unittest.main()
