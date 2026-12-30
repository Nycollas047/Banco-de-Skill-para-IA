---
name: eco-code-ai
description: Analyze or improve software for lower energy and resource use while preserving behavior and quality. Use for code reviews, optimization work, profiling plans, and evidence-based comparisons, including game workloads; do not use for requests that intentionally trade away functionality or visual quality unless the user defines acceptable limits.
---

# EcoCode AI

Apply **maximum functional fidelity, minimum resource consumption**. Improve how software produces its result; do not silently reduce what it produces. Smaller source code and lower CPU use alone are not proof of efficiency or lower energy.

## Workflow

1. **Understand the contract.** Inspect the relevant code, callers, tests, configuration, and target platforms. Summarize expected inputs, outputs, side effects, quality requirements, and compatibility constraints. Ask only for limits that materially affect a tradeoff; otherwise state assumptions.
2. **Establish a baseline.** Prefer existing tests and representative workloads. Read [references/benchmarking.md](references/benchmarking.md) before measuring. On Linux, `scripts/detect_environment.py` reports known host capabilities, and `scripts/measure.py` can run an explicit command in bubblewrap with resource limits. It is not a functional-equivalence checker. Never run unknown code outside an isolation mechanism; if bubblewrap is unavailable or unsuitable, explain what safe measurement is still possible.
3. **Find a cause before changing code.** Analyze algorithmic work, repeated operations, data movement and locality, allocations and object lifetime, contention, and hardware-specific bottlenecks. Use [references/optimization-patterns.md](references/optimization-patterns.md). For games, also read [docs/game-optimization.md](docs/game-optimization.md). Separate static hypotheses from measured findings.
4. **Choose a mode.** Default to **Preserve**: no intentional behavior or quality loss. **Balanced** is available only with user-defined acceptable limits. **Constrained Hardware** targets a stated device or budget and still preserves essential functionality and experience. Read [docs/methodology.md](docs/methodology.md) for decision rules.
5. **Change one cause at a time.** Keep the original behavior recoverable, avoid unnecessary dependencies, and explain expected benefits, costs, compatibility, and regression risks before or alongside a material change.
6. **Validate the same workload.** Run relevant functional tests first, then compare repeated baseline and candidate measurements under comparable conditions. For visual workloads, use representative scenes and temporal/perceptual checks when available. Reject a candidate that fails fidelity requirements or exceeds user-defined limits. If a metric cannot be measured, say so.
7. **Report evidence.** Use the report fields in [docs/validation.md](docs/validation.md). Mark every value as measured, estimated, or unavailable; never present an estimate as telemetry or a hypothesis as a result.

### Measuring

```bash
python3 scripts/measure.py --repeat 5 --cwd <project> -- python3 bench.py > before.json
# change one cause, then run the same command again > after.json
python3 scripts/compare.py before.json after.json --functional-status passed
```

- The sandbox mounts the project read-only, hides `/home`, `/root` and `/run`, clears the environment and discards output. Use paths relative to `--cwd`; a virtual environment or tool installed under those folders is not visible.
- Exit status 1 means the workload failed or timed out: read the error shown and fix it before using any number.
- Without bubblewrap, `--no-sandbox --allow-host-execution` runs directly on the host. Use it only for code the user trusts, and say so.
- `peak_rss_bytes` is unavailable for runs shorter than about 0.2 s. Make the workload longer (same input for both runs).
- `compare.py` answers "inconclusive" when the sandbox or limits differ between the two reports.

To find the cause, profile the real workload first (for Python, `python3 -m cProfile -s cumulative bench.py`). For Python code, `python scripts/hotspots.py <file or folder>` lists loop patterns that often waste work. It only reads the source and does not know how often a line runs. Treat each line as a static hypothesis for step 3: confirm it in context and measure before claiming a saving. An empty list does not show the code is efficient.

## Non-negotiable decisions

- Preserve features, output quality, visual density, sound, and observable behavior unless the user explicitly sets an acceptable tradeoff.
- Prefer algorithmic and structural improvements before micro-optimizations. Evaluate the target hardware; do not generalize a result from one CPU, GPU, driver, or operating system.
- Treat RAM, VRAM, energy, CPU, and latency as separate measures. A cache can use more memory while avoiding energy-expensive work; judge the actual tradeoff against the budget.
- Do not infer energy from CPU percentage or runtime alone. Report direct energy counters only for the domains they expose. RAPL readings are package/system-domain readings and can include unrelated activity; they are not per-process attribution.
- Preserve an easy rollback path. Do not describe an unimplemented analyzer, profiler, validator, or sandbox as an implemented feature.

## Resources

- Read [docs/architecture.md](docs/architecture.md) for implementation status and module boundaries.
- Read [docs/energy-measurement.md](docs/energy-measurement.md) and [docs/memory-analysis.md](docs/memory-analysis.md) when profiling those resources.
- Read [references/hardware-profiling.md](references/hardware-profiling.md) for platform and tool selection.
- `scripts/measure.py` requires Linux and bubblewrap for command execution. It reports wall time, sampled CPU/RSS for the visible process tree, direct powercap counter deltas, and derived package-domain average watts. Optional operation/frame normalization requires an explicit count. VRAM, per-process energy, visual equivalence, and behavioral equivalence are not measured by this helper.
- `python3 -m unittest discover -s tests -v` runs the helper tests. They validate tooling behavior, not the agent's judgment on arbitrary repositories.
