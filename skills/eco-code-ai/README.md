# EcoCode AI

EcoCode AI is a Codex Skill and a small, dependency-free Linux profiling toolkit for evidence-based software optimization. Its principle is: **build the same experience, preserve the same functionality, waste fewer resources**.

The agent workflow covers semantic review, static reasoning, hardware-aware optimization, and validation. The packaged scripts make only the host and measurements that can be supported by the available interfaces; they do not pretend to perform general code analysis or prove equivalence.

The helpers require Python 3.10 or newer and use only the standard library. Command measurement additionally requires Linux and bubblewrap with permission to create user, PID and network namespaces.

## Quick start

```sh
python3 scripts/detect_environment.py
python3 -m unittest discover -s tests -v
```

On Linux with bubblewrap, profile a trusted or reviewable command from the current project directory:

```sh
python3 scripts/measure.py --repeat 5 --cwd "$PWD" -- python3 examples/python/reuse_work.py
```

Save baseline and candidate measurement JSON separately, run functional checks independently, then compare the files:

```sh
python3 scripts/compare.py baseline.json candidate.json --functional-status passed
```

The comparator requires at least three successful, equally numerous samples per metric to describe separated observed ranges. Its ranges are descriptive, not a significance test.

The runner first checks that bubblewrap can create its required namespaces. It then uses a read-only project mount, hides common home and runtime-socket directories, isolates the network namespace, caps temporary filesystem size, and applies wall, CPU, address-space and process-count limits. The project appears as `/tmp/ecocode-workspace` inside the sandbox; temporary writes are discarded at exit. Bubblewrap is an isolation aid, not a complete security boundary: system files and hardware interfaces visible to the process remain accessible. Review commands and source before running them. If the host/container blocks namespaces, measurement stops before the workload and does not fall back to unsandboxed execution.

Profile outputs are JSON on stdout. Energy is reported only when a readable Linux powercap energy counter is found; average package watts are derived from the energy delta and duration. CPU time and RAM are sampled from the visible process tree and may miss short-lived processes or peaks. Add `--operations-per-run N` or `--frames-per-run N` only when that exact count is known for every run. VRAM and per-process energy are not reported by this runner.

## Project map

- `SKILL.md`: discovery metadata and workflow.
- `scripts/`: environment detection and sandboxed measurement helpers.
- `docs/`: methodology, architecture, measurement, memory, games, and validation.
- `references/`: focused profiling and optimization guidance.
- `examples/`: behavior-preserving examples and game guidance.
- `tests/`: automated tests for the scripts and human-reviewed behavior cases.

See [docs/architecture.md](docs/architecture.md) for the implemented, partial, experimental, and planned scope.
