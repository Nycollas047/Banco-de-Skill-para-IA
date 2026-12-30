# Changelog

## Unreleased

- Fixed: CPU time of child processes was missed (now read with `wait4`; the sandbox runs the command as its init process).
- Fixed: very short runs reported a false memory peak; it is now unavailable.
- Fixed: a failed workload looked successful. `measure.py` now shows the error and exits 1.
- Fixed: the process limit counted every thread the user already had.
- Fixed: `--show-output` broke the JSON report.
- Changed: report `schema_version` 2 (`cpu_seconds` replaces `sampled_cpu_seconds`); `compare.py` refuses reports measured under different sandbox or limits.
- Changed: `hotspots.py` skips work whose input changes per iteration and error messages, and now reads comprehensions, import aliases and annotated lists.

## 0.1.0 — Initial skill

- Added Codex Skill instructions for behavior-preserving, hardware-aware optimization.
- Added Linux environment detection and a bubblewrap-based repeated command measurement helper.
- Added guidance for energy, memory, game, and validation workflows plus examples and tests.
- Documented unavailable telemetry and analysis that remains agent-led.
