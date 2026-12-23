"""Small Linux host and powercap probes used by EcoCode AI scripts."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any


def discover_energy_domains(powercap_root: Path) -> list[dict[str, Any]]:
    """Find readable Linux powercap energy counters without double listing symlinks."""
    if not powercap_root.exists():
        return []

    try:
        pending = [path for path in powercap_root.iterdir() if path.is_dir()]
    except OSError:
        return []
    visited: set[Path] = set()
    result: list[dict[str, Any]] = []
    while pending:
        zone = pending.pop()
        try:
            resolved = zone.resolve()
        except OSError:
            continue
        if resolved in visited:
            continue
        visited.add(resolved)

        energy_file = zone / "energy_uj"
        if energy_file.is_file() and os.access(energy_file, os.R_OK):
            try:
                name = (zone / "name").read_text(encoding="utf-8").strip()
            except OSError:
                name = zone.name
            try:
                max_range = int((zone / "max_energy_range_uj").read_text(encoding="ascii").strip())
            except (OSError, ValueError):
                max_range = None
            result.append({
                "name": name,
                "energy_file": str(energy_file),
                "max_energy_range_uj": max_range,
            })
        try:
            pending.extend(child for child in zone.iterdir() if child.is_dir())
        except OSError:
            pass

    return sorted(result, key=lambda item: (item["name"], item["energy_file"]))


def read_energy_snapshot(domains: list[dict[str, Any]]) -> dict[str, int]:
    """Read available counters; unreadable counters are omitted, never replaced by zero."""
    snapshot: dict[str, int] = {}
    for domain in domains:
        try:
            snapshot[domain["energy_file"]] = int(Path(domain["energy_file"]).read_text(encoding="ascii").strip())
        except (OSError, ValueError):
            continue
    return snapshot


def energy_deltas(
    domains: list[dict[str, Any]], start: dict[str, int], end: dict[str, int]
) -> list[dict[str, Any]]:
    """Return direct counter deltas in joules, handling one documented counter wrap."""
    rows: list[dict[str, Any]] = []
    for domain in domains:
        key = domain["energy_file"]
        if key not in start or key not in end:
            continue
        delta_uj = end[key] - start[key]
        if delta_uj < 0:
            max_range = domain.get("max_energy_range_uj")
            if max_range is None:
                continue
            delta_uj += max_range
        if delta_uj < 0:
            continue
        rows.append({
            "name": domain["name"],
            "joules": delta_uj / 1_000_000,
            "measurement": "direct_counter_delta",
            "source": domain["energy_file"],
        })
    return rows


def package_energy_joules(rows: list[dict[str, Any]]) -> float | None:
    """Sum only package domains so package subdomains are not counted twice."""
    package_rows = [row["joules"] for row in rows if row["name"].lower().startswith("package-")]
    if not package_rows:
        return None
    return sum(package_rows)


def _cpu_model(proc_root: Path) -> str | None:
    cpuinfo = proc_root / "cpuinfo"
    values: dict[str, str] = {}
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            key, separator, value = line.partition(":")
            normalized_key = key.strip().lower()
            if separator and normalized_key in {"model name", "hardware"} and value.strip():
                values.setdefault(normalized_key, value.strip())
    except OSError:
        pass
    return values.get("model name") or values.get("hardware") or platform.processor() or None


def _memory_total_bytes(proc_root: Path) -> int | None:
    try:
        for line in (proc_root / "meminfo").read_text(encoding="ascii").splitlines():
            key, _, remainder = line.partition(":")
            if key == "MemTotal":
                fields = remainder.split()
                if len(fields) >= 2 and fields[1] == "kB":
                    return int(fields[0]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _nvidia_gpus() -> list[dict[str, Any]]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return []
    try:
        completed = subprocess.run(
            [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if completed.returncode != 0:
        return []
    cards = []
    for line in completed.stdout.splitlines():
        name, separator, memory = line.partition(",")
        if not separator:
            continue
        item: dict[str, Any] = {"vendor": "NVIDIA", "name": name.strip(), "vram_total_mib": None}
        try:
            item["vram_total_mib"] = int(memory.strip())
        except ValueError:
            pass
        cards.append(item)
    return cards


def detect_host(sys_root: Path = Path("/sys"), proc_root: Path = Path("/proc")) -> dict[str, Any]:
    """Report detected facts and explicit unknowns for the current host."""
    powercap_root = sys_root / "class" / "powercap"
    domains = discover_energy_domains(powercap_root)
    gpu_tools = {name: shutil.which(name) for name in ("nvidia-smi", "amd-smi", "rocm-smi", "intel_gpu_top")}
    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine_architecture": platform.machine() or None,
            "supported_by_toolkit": platform.system() == "Linux",
        },
        "cpu": {
            "model": _cpu_model(proc_root),
            "logical_processors": os.cpu_count(),
            "physical_cores": None,
            "physical_cores_note": "not inferred from logical processor count",
        },
        "memory": {"ram_total_bytes": _memory_total_bytes(proc_root), "vram_total_mib": None},
        "gpu": {"nvidia": _nvidia_gpus(), "telemetry_tools": gpu_tools},
        "energy": {
            "direct_powercap_domains": domains,
            "status": "available" if domains else "unavailable",
            "scope_note": "domain counters are not per-process energy attribution",
        },
        "profiling_tools": {name: shutil.which(name) for name in ("bwrap", "perf")},
    }

