# Optimization patterns and tradeoffs

Use these as investigation prompts, not automatic rewrite rules.

| Pattern | Evidence to seek | Possible tradeoff |
| --- | --- | --- |
| Repeated computation | Same invariant input recomputed inside a loop/callback | Cache may retain data or become stale |
| Algorithm/data structure | Cost grows with input size; repeated linear lookup where indexed lookup fits | Index build cost and memory |
| Data movement | Copies, serialization, cache misses, CPU/GPU transfers | Zero-copy can complicate ownership and lifetime |
| Allocation/lifetime | Allocations in hot path, persistent growth, duplicate objects | Pooling retains memory and risks stale state |
| Locality/layout | Profiling shows cache or bandwidth stalls | Re-layout may affect API/serialization |
| Parallelism | Independent work and CPU saturation evidence | Synchronization, wakeups, cache contention, power |
| SIMD/intrinsics | Vectorizable kernel and supported target ISA | Portability, dispatch paths, numerical differences |
| Compiler settings | Build profile and toolchain support are known | Code size, compile time, compatibility, numerical behavior |
| Rendering work | GPU/CPU capture identifies bottleneck | Batching/culling may affect order or visible output |

For every candidate, describe expected beneficiary, likely costs, rollback, and a test that would catch a semantic or quality regression. Never call source-code reduction a resource measurement.
