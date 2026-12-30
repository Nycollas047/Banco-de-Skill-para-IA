#!/usr/bin/env python3
"""Run an explicit command repeatedly and report Linux resource observations."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import resource
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from host_probe import discover_energy_domains, energy_deltas, package_energy_joules, read_energy_snapshot


MINIMUM_RSS_SAMPLES = 10


def process_tree_usage(root_pid: int, proc_root: Path = Path("/proc")) -> tuple[int, float] | None:
    """Return sampled RSS bytes and CPU seconds for visible descendants."""
    parents: dict[int, int] = {}
    rss_bytes: dict[int, int] = {}
    cpu_ticks: dict[int, int] = {}
    try:
        entries = proc_root.iterdir()
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            stat_fields = (entry / "stat").read_text(encoding="ascii").rsplit(")", 1)[1].split()
            ppid = int(stat_fields[1])
            process_ticks = int(stat_fields[11]) + int(stat_fields[12])
            status = (entry / "status").read_text(encoding="ascii", errors="replace")
            rss_kib = next(int(line.split()[1]) for line in status.splitlines() if line.startswith("VmRSS:"))
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        parents[pid] = ppid
        rss_bytes[pid] = rss_kib * 1024
        cpu_ticks[pid] = process_ticks

    if root_pid not in rss_bytes:
        return None
    members = {root_pid}
    while True:
        new_members = {pid for pid, ppid in parents.items() if ppid in members} - members
        if not new_members:
            break
        members.update(new_members)
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    rss = sum(rss_bytes[pid] for pid in members if pid in rss_bytes)
    cpu = sum(cpu_ticks[pid] for pid in members if pid in cpu_ticks) / ticks_per_second
    return rss, cpu


def process_tree_rss_bytes(root_pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """Sum RSS for the visible process tree rooted at root_pid, if it still exists."""
    usage = process_tree_usage(root_pid, proc_root)
    return usage[0] if usage else None


def build_command(
    command: list[str],
    cwd: Path,
    sandbox: str,
    bwrap_path: str | None,
    inherited_env: dict[str, str],
) -> list[str]:
    """Build the exact executable vector; bubblewrap never falls back silently."""
    if sandbox == "none":
        return command
    if not bwrap_path:
        raise RuntimeError("bubblewrap was requested but bwrap is not installed or not on PATH")
    wrapped = [
        bwrap_path,
        "--die-with-parent",
        "--unshare-all",
        # The command is the sandbox init, so its CPU time reaches wait4 instead of being lost in a helper.
        "--as-pid-1",
        "--unshare-user",
        "--disable-userns",
        "--ro-bind", "/", "/",
        "--dev", "/dev",
        "--proc", "/proc",
        "--size", str(256 * 1024 * 1024),
        "--tmpfs", "/tmp",
        "--dir", "/tmp/ecocode-home",
        "--dir", "/tmp/ecocode-workspace",
        "--ro-bind", str(cwd), "/tmp/ecocode-workspace",
    ]
    for host_path in ("/run", "/root", "/home", "/var/home"):
        if Path(host_path).exists():
            wrapped.extend(("--size", str(16 * 1024 * 1024), "--tmpfs", host_path))
    wrapped.extend([
        "--chdir", "/tmp/ecocode-workspace",
        "--clearenv",
        "--setenv", "PATH", "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "--setenv", "HOME", "/tmp/ecocode-home",
        "--setenv", "TMPDIR", "/tmp",
        "--setenv", "ECOCODE_WORKSPACE", "/tmp/ecocode-workspace",
    ])
    for key, value in sorted(inherited_env.items()):
        wrapped.extend(("--setenv", key, value))
    return wrapped + ["--"] + command


def preflight_sandbox(sandbox_command: list[str], timeout_seconds: float = 5) -> tuple[bool, str | None]:
    """Check namespace/mount setup once before collecting any workload samples."""
    separator = sandbox_command.index("--")
    probe = sandbox_command[: separator + 1] + ["/usr/bin/true"]
    try:
        completed = subprocess.run(probe, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)
    if completed.returncode == 0:
        return True, None
    detail = completed.stderr.strip() or f"preflight exited with status {completed.returncode}"
    return False, detail


def _set_limit(resource_id: int, soft_limit: int) -> None:
    _, hard_limit = resource.getrlimit(resource_id)
    effective_limit = soft_limit if hard_limit == resource.RLIM_INFINITY else min(soft_limit, hard_limit)
    resource.setrlimit(resource_id, (effective_limit, effective_limit))


def _user_thread_count(proc_root: Path = Path("/proc")) -> int:
    """Threads already owned by this user. RLIMIT_NPROC counts all of them, not only the workload's."""
    uid, total = os.getuid(), 0
    for entry in proc_root.glob("[0-9]*"):
        try:
            status = (entry / "status").read_text(encoding="ascii", errors="replace")
            fields = dict(line.split(":", 1) for line in status.splitlines() if ":" in line)
            if int(fields["Uid"].split()[0]) == uid:
                total += int(fields["Threads"])
        except (OSError, KeyError, ValueError, IndexError):
            continue
    return total


def _limit_process(cpu_seconds: int, memory_mib: int, process_limit: int) -> None:
    _set_limit(resource.RLIMIT_CPU, cpu_seconds)
    memory_bytes = memory_mib * 1024 * 1024
    _set_limit(resource.RLIMIT_AS, memory_bytes)
    _set_limit(resource.RLIMIT_NPROC, process_limit)
    _set_limit(resource.RLIMIT_CORE, 0)


def run_once(
    command: list[str],
    cwd: Path,
    sandbox_command: list[str],
    timeout_seconds: float,
    cpu_limit_seconds: int,
    memory_limit_mib: int,
    process_limit: int,
    energy_domains: list[dict[str, Any]],
    show_output: bool = False,
    sample_interval_seconds: float = 0.02,
    units_per_run: int | None = None,
    unit_name: str | None = None,
) -> dict[str, Any]:
    user_process_limit = _user_thread_count() + process_limit
    start_energy = read_energy_snapshot(energy_domains)
    with tempfile.TemporaryFile() as error_log:
        started = time.monotonic()
        process = subprocess.Popen(
            sandbox_command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            # Workload output goes to stderr so that stdout stays valid JSON.
            stdout=2 if show_output else subprocess.DEVNULL,
            stderr=None if show_output else error_log,
            start_new_session=True,
            preexec_fn=lambda: _limit_process(cpu_limit_seconds, memory_limit_mib, user_process_limit),
        )
        peak_rss = None
        timed_out = False
        while True:
            # wait4 returns the CPU time of the process and every descendant it waited for.
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                break
            tree = process_tree_usage(process.pid)
            if tree is not None:
                peak_rss = tree[0] if peak_rss is None else max(peak_rss, tree[0])
            elapsed = time.monotonic() - started
            if elapsed >= timeout_seconds:
                timed_out = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(process.pid, 0)
                break
            time.sleep(min(sample_interval_seconds, max(0.001, timeout_seconds - elapsed)))
        duration = time.monotonic() - started
        return_code = os.waitstatus_to_exitcode(status)
        process.returncode = return_code
        error_tail = None
        if (return_code != 0 or timed_out) and not show_output:
            size = error_log.seek(0, os.SEEK_END)
            error_log.seek(max(0, size - 2000))
            error_tail = error_log.read().decode("utf-8", errors="replace").strip() or None
    # A few samples cannot find a peak: report unavailable instead of a misleading number.
    if duration < MINIMUM_RSS_SAMPLES * sample_interval_seconds:
        peak_rss = None
    end_energy = read_energy_snapshot(energy_domains)
    deltas = energy_deltas(energy_domains, start_energy, end_energy)
    package_joules = package_energy_joules(deltas)
    return {
        "duration_seconds": duration,
        "exit_code": return_code,
        "timed_out": timed_out,
        "cpu_seconds": usage.ru_utime + usage.ru_stime,
        "stderr_tail": error_tail,
        "peak_rss_bytes": peak_rss,
        "peak_rss_measurement": "sampled_visible_process_tree",
        "energy_domains": deltas,
        "energy_total_joules": package_joules,
        "average_package_power_watts": package_joules / duration if package_joules is not None and duration > 0 else None,
        "energy_per_unit_joules": package_joules / units_per_run if package_joules is not None and units_per_run else None,
        "energy_unit": unit_name if units_per_run else None,
    }


def _stats(values: list[float | int | None]) -> dict[str, float | int | None]:
    present = [value for value in values if value is not None]
    if not present:
        return {"median": None, "minimum": None, "maximum": None, "population_stddev": None}
    return {
        "median": statistics.median(present),
        "minimum": min(present),
        "maximum": max(present),
        "population_stddev": statistics.pstdev(present) if len(present) > 1 else 0.0,
    }


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", type=int, default=5, help="number of sequential runs (1-100)")
    parser.add_argument("--cwd", type=Path, default=Path.cwd(), help="work directory visible to the command")
    parser.add_argument("--timeout", type=float, default=90, help="wall-clock limit per run in seconds")
    parser.add_argument("--cpu-limit", type=int, default=60, help="CPU-seconds limit per run")
    parser.add_argument("--memory-limit-mib", type=int, default=4096, help="address-space limit per run")
    parser.add_argument("--process-limit", type=int, default=256, help="processes and threads the command may add to those your user already has")
    parser.add_argument("--sample-interval-ms", type=int, default=20, help="RSS sampling interval")
    units = parser.add_mutually_exclusive_group()
    units.add_argument("--operations-per-run", type=int, help="known operation count in each run, for energy normalization")
    units.add_argument("--frames-per-run", type=int, help="known frame count in each run, for energy normalization")
    parser.add_argument("--inherit-env", action="append", default=[], metavar="NAME", help="pass one named environment variable into bubblewrap")
    parser.add_argument("--no-sandbox", action="store_true", help="run directly on the host; requires --allow-host-execution")
    parser.add_argument("--allow-host-execution", action="store_true", help="explicit acknowledgement for --no-sandbox")
    parser.add_argument("--show-output", action="store_true", help="show the command output (sent to stderr, the report stays on stdout)")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command after --")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        print("error: provide a command after --", file=sys.stderr)
        return 2
    if platform.system() != "Linux":
        print("error: the measurement runner currently supports Linux only", file=sys.stderr)
        return 2
    if not 1 <= args.repeat <= 100 or args.timeout <= 0 or args.cpu_limit <= 0 or args.memory_limit_mib <= 0 or args.process_limit <= 0 or args.sample_interval_ms <= 0:
        print("error: repeat must be 1-100 and all limits/intervals must be positive", file=sys.stderr)
        return 2
    if (args.operations_per_run is not None and args.operations_per_run <= 0) or (args.frames_per_run is not None and args.frames_per_run <= 0):
        print("error: operation/frame counts must be positive", file=sys.stderr)
        return 2
    if args.no_sandbox and not args.allow_host_execution:
        print("error: --no-sandbox requires --allow-host-execution", file=sys.stderr)
        return 2
    if not args.no_sandbox and args.allow_host_execution:
        print("error: --allow-host-execution is only valid with --no-sandbox", file=sys.stderr)
        return 2
    try:
        cwd = args.cwd.resolve(strict=True)
    except OSError as exc:
        print(f"error: invalid working directory: {exc}", file=sys.stderr)
        return 2
    if not cwd.is_dir():
        print("error: --cwd must name a directory", file=sys.stderr)
        return 2

    inherited_env: dict[str, str] = {}
    for key in args.inherit_env:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or key not in os.environ:
            print(f"error: environment variable is missing or has an invalid name: {key}", file=sys.stderr)
            return 2
        inherited_env[key] = os.environ[key]

    sandbox = "none" if args.no_sandbox else "bubblewrap"
    bwrap_path = shutil.which("bwrap") if sandbox == "bubblewrap" else None
    try:
        sandbox_command = build_command(command, cwd, sandbox, bwrap_path, inherited_env)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: only for code you trust, --no-sandbox --allow-host-execution measures without isolation", file=sys.stderr)
        return 2
    if sandbox == "bubblewrap":
        available, detail = preflight_sandbox(sandbox_command)
        if not available:
            print("error: bubblewrap preflight failed; no workload was measured", file=sys.stderr)
            if detail:
                print(detail, file=sys.stderr)
            print("hint: host/container policy may prohibit user, PID, or network namespaces; the runner will not fall back to host execution", file=sys.stderr)
            return 2

    energy_domains = discover_energy_domains(Path("/sys/class/powercap"))
    results = []
    try:
        for _ in range(args.repeat):
            results.append(run_once(
                command=command,
                cwd=cwd,
                sandbox_command=sandbox_command,
                timeout_seconds=args.timeout,
                cpu_limit_seconds=args.cpu_limit,
                memory_limit_mib=args.memory_limit_mib,
                process_limit=args.process_limit,
                energy_domains=energy_domains,
                show_output=args.show_output,
                sample_interval_seconds=args.sample_interval_ms / 1000,
                units_per_run=args.operations_per_run or args.frames_per_run,
                unit_name="operation" if args.operations_per_run else ("frame" if args.frames_per_run else None),
            ))
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"error: could not run measurement: {exc}", file=sys.stderr)
        return 2

    all_energy = bool(results) and all(run["energy_total_joules"] is not None for run in results)
    energy_status = "available" if all_energy else ("partial" if any(run["energy_domains"] for run in results) else "unavailable")
    report = {
        "schema_version": 2,
        "command": command,
        "cwd": str(cwd),
        "sandbox": sandbox,
        "limits": {
            "wall_timeout_seconds": args.timeout,
            "cpu_limit_seconds": args.cpu_limit,
            "address_space_limit_mib": args.memory_limit_mib,
            "process_limit": args.process_limit,
            "rss_sampling_interval_ms": args.sample_interval_ms,
        },
        "measurement_notes": [
            "duration is wall-clock time around the command and sandbox wrapper",
            "CPU seconds come from wait4: the command and the descendants it waited for; detached processes are not counted",
            "RSS is sampled from descendants visible in the host /proc; short peaks may be missed, and runs shorter than 10 sampling intervals report it as unavailable",
            "energy is a direct powercap counter delta for a hardware domain, not per-process attribution",
            "VRAM and functional or visual equivalence are not measured by this helper",
        ],
        "energy_status": energy_status,
        "runs": results,
        "summary": {
            "duration_seconds": _stats([run["duration_seconds"] for run in results]),
            "cpu_seconds": _stats([run["cpu_seconds"] for run in results]),
            "peak_rss_bytes": _stats([run["peak_rss_bytes"] for run in results]),
            "energy_total_joules": _stats([run["energy_total_joules"] for run in results]) if all_energy else _stats([]),
            "average_package_power_watts": _stats([run["average_package_power_watts"] for run in results]) if all_energy else _stats([]),
            "energy_per_unit_joules": _stats([run["energy_per_unit_joules"] for run in results]) if all_energy and (args.operations_per_run or args.frames_per_run) else _stats([]),
            "runs_completed": len(results),
            "runs_timed_out": sum(1 for run in results if run["timed_out"]),
            "runs_nonzero_exit": sum(1 for run in results if run["exit_code"] != 0),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    failed = [run for run in results if run["exit_code"] != 0 or run["timed_out"]]
    if failed:
        print(f"error: {len(failed)} of {len(results)} runs failed or timed out; these numbers do not describe the workload", file=sys.stderr)
        if failed[0]["stderr_tail"]:
            print(failed[0]["stderr_tail"], file=sys.stderr)
        if sandbox == "bubblewrap":
            print("hint: the sandbox is read-only and hides /home, /root and /run (use paths relative to --cwd); "
                  "Node and WebAssembly may need --memory-limit-mib 65536", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
