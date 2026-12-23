# Hardware profiling choices

Start with `scripts/detect_environment.py`; include its output when it materially affects a recommendation. The report does not infer physical core count, cache topology, SIMD support, driver version, or a GPU model from missing data.

## Linux

- CPU/RAM inventory: `/proc`, Python standard library, and system tools already available.
- Energy: Linux powercap `energy_uj` counters (often Intel RAPL, sometimes compatible AMD/platform counters). The [kernel Power Capping Framework](https://docs.kernel.org/power/powercap/powercap.html) documents energy counters, ranges, and hierarchical zones. Check permissions, domain names, wrap range, and counter scope. A package counter is not process attribution.
- CPU profiling: use `perf` only if installed and permitted. Kernel `perf_event_paranoid`, container policy, and permissions can block it; report that instead of silently substituting a timing guess.
- NVIDIA GPU: `nvidia-smi` can report device inventory; the [NVML reference](https://docs.nvidia.com/deploy/nvml-api/latest/) documents supported power, memory, and process queries. The included runner does not collect NVML energy or process VRAM.
- AMD GPU: prefer current `amd-smi`/AMD SMI tooling; its [CLI guide](https://rocm.docs.amd.com/projects/amdsmi/en/docs-7.2.0/how-to/amdsmi-cli-tool.html) says the CLI is intended to replace/deprecate the older `rocm_smi` CLI. Driver/platform support varies. Detection of an executable alone proves no telemetry is available.
- AMD CPU energy: support varies by CPU, kernel and powercap/monitoring driver. Do not assume Intel-style counters exist.

## Other systems and hardware

Windows and macOS need platform-specific adapters and are outside this toolkit's implemented measurement path. External wall-power meters can measure a whole-system boundary; record meter, sampling rate, idle baseline, included components and uncertainty. Never label a whole-system reading as CPU/GPU-only.

Treat cache, memory channels/bandwidth, SIMD, core topology, and accelerator availability as unknown until an authoritative OS, vendor or profiling interface reports them. An optimization should be validated on each materially different target family.
