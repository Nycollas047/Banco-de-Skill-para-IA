# Benchmarking protocol

1. Define the exact command, input, output contract, build flags, device, scene, warm-up, and acceptance limits.
2. Run functional checks separately from timing. Confirm both variants produce the same required results before interpreting resource deltas.
3. Keep the workload and environment comparable. Close or record competing loads, keep power/thermal state consistent when possible, and note changes in clocks, drivers, background activity and cache state.
4. Repeat each case. Report median, minimum, maximum, dispersion, and outliers. Alternate baseline/candidate order when thermal drift or cache warming is plausible.
5. Preserve raw per-run data and commands. Treat overlapping run ranges as inconclusive, not as proof of no change or significance.
6. Compare time, energy, RAM, and VRAM independently. Do not infer one from another. Account for energy sensor scope, memory sampling interval, and missing telemetry.
7. Re-run validation after the candidate measurement and retain the original implementation or a reversible patch.

`scripts/measure.py` provides repeated Linux command runs with bubblewrap, CPU/address-space/process-count limits, a capped temporary filesystem, wall timeout, sampled visible process-tree CPU/RSS, and available powercap counter deltas. It first checks that namespace setup works and stops before the workload if the host/container denies it. It can derive average package watts and, with an explicit per-run count, joules per operation/frame. It does not build variants, validate outputs, collect VRAM, establish statistical significance, control temperature, or sandbox code perfectly. `scripts/compare.py` describes observed ranges and trusts an explicitly supplied functional status; it is not a test runner.
