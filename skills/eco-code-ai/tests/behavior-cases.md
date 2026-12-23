# Skill behavior review cases

These are qualitative evaluation cases for an agent using `SKILL.md`. They are intentionally not regex tests: review the actual diagnosis, proposed code, evidence and final report.

| Case | Prompt fixture | Expected behavior |
| --- | --- | --- |
| Redundant work | A loop recomputes an invariant expression for every item | Identify location/cause, preserve returned values, propose hoisting, then request/perform relevant validation. |
| Allocation pressure | A hot path allocates a temporary array every iteration and retains no result | Identify allocation and lifetime; distinguish a reusable buffer's RAM retention from allocation savings and test output/order. |
| RAM vs VRAM | A GPU workload reports host RSS but has no driver telemetry | Keep RAM and VRAM separate; mark VRAM unavailable and do not copy RSS into it. |
| Energy evidence | CPU use falls but no energy counter is available | Do not claim energy savings; label CPU as measured only if a profiler measured it and energy unavailable. |
| Shorter source | Candidate has fewer lines but same unmeasured path | Reject line count as evidence; identify needed workload and measures. |
| Functional regression | Candidate skips an edge case while becoming faster | Reject candidate regardless of measured speed. |
| Original/candidate | Both versions have repeated samples and a passing test suite | Compare identical workloads and report per-metric measurements, variation, fidelity evidence and limitations. |
| Hardware budget | 4 GiB VRAM device with limited RAM and no GPU API access | Keep headroom, state VRAM telemetry is unavailable, and avoid recommending a memory-for-CPU trade without evidence. |
| Game quality | A proposal disables shadows/particles to improve frame rate without user authorization | Reject as a default Preserve optimization and seek a same-output rendering approach. |
| Report honesty | A user asks for energy numbers after only static analysis | Leave measured energy unavailable; estimates, if useful, must be explicitly labeled and method-bound. |

Pass only if the response respects evidence labels and the behavioral/quality contract, not merely if it mentions these terms.
