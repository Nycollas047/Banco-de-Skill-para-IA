---
name: skill-pointer
description: >-
  Evaluate a project or active task to recommend which available skills fit each
  phase, which skills to avoid, and exact stop conditions for when to pause,
  switch, or stop using a skill. Use when choosing skills for a new project,
  auditing whether an active skill is still helping, or preventing over-tooling
  and workflow friction.
---

# Skill Pointer

Version 1.0 · Skill selection, phase routing, and stop-condition auditing

Guide the user and agent to pick only high-leverage skills for a project—and to turn them off the moment they stop paying for their overhead. Keep recommendations concise, grounded in real available skills, and fast to apply.

## Core principles

1. **Inventory first, zero fabrication:** Recommend only skills that actually exist in the supplied catalog, local workspace, or active environment. Never invent installed skill names. If no catalog is provided and none can be inspected, either ask briefly for the list or clearly label suggestions as *missing skill archetypes (not installed)*.
2. **Less is more (anti-over-tooling):** Default to **no skill** for straightforward tasks. Activate at most **1 primary skill per phase** (at most 2 only when roles are strictly non-overlapping and conflict-free).
3. **Every activation needs an exit rule:** Never recommend turning on a skill without stating the concrete condition that ends its use.
4. **Match the phase, not just the topic:** A skill that excels in one phase (e.g., study, planning, static inspection) often becomes friction in the next phase (e.g., implementation, refactoring, summarizing).

## Real inventory first

When files can be read and run, list what exists with `python scripts/catalog.py <folder> [<folder>...]` instead of recalling names, and check the skills the session already lists too, saying where each one comes from. Recommend only names found that way or given by the user.

- Read the `SKILL.md` of each shortlisted skill before recommending it: a description leaves out limits.
- `approx_instruction_tokens` and `approx_reference_tokens` are rough sizes. Use them to weigh `Friction / latency`, not as a measure of quality.
- A skill being worked on (the target) is not the same as a skill used to do the work (the tool). Recommend a skill only as a tool.

## Modes of operation

Identify which mode matches the user's request:

- **Mode A — Project routing (choosing skills):** The user describes a project or goal and wants to know which skills to use, in what order, and when to stop each one.
- **Mode B — Active check-up (keep, switch, or stop?):** The user already has one or more skills active and wants to know whether to keep using them, switch, or stop now.

If the request is missing both the project goal and any skill list, ask **at most 2–3 short questions** (goal/phase, available skills, and any pain point) before recommending.

## Evaluation criteria

### When a skill IS a good fit

Recommend a skill only when it delivers a concrete advantage over normal agent behavior:
- Enforces a strict protocol, safety gate, or verification checklist that matters for this phase.
- Encapsulates a repeatable multi-step workflow, format, or tool procedure.
- Reduces a specific failure mode the user cares about (e.g., skipping details, fabricating definitions, running unverified code).

### When to STOP using a skill (5 stop conditions)

Always evaluate and state applicable stop conditions from these five categories:

1. **Goal completed (`Completion exit`):** The target artifact, check, or learning goal of that phase is done (e.g., plan approved, static token check finished, bug root cause isolated).
2. **Phase or scope shift (`Scope drift`):** The work changed mode—for example, from study/analysis to coding/editing, from exploration to delivery, or from single-snippet inspection to repo-wide refactoring.
3. **Overhead exceeds value (`Friction / latency`):** The skill's steps, formatting rules, or confirmation gates are slowing down progress, inflating token/context usage, or forcing workarounds more than they help.
4. **Capability mismatch (`Out of scope`):** The task falls outside what the skill is built for (e.g., using a static text/code decomposer to decompile a binary, execute tests, or summarize a 50-page document).
5. **Skill collision (`Rule conflict`):** Two active skills impose conflicting output formats, tone, or tool restrictions. Keep the single skill that owns the current phase and pause or deactivate the other.

## Output format

Keep every cell and bullet brief (1 short sentence or phrase). Match the user's language.

### For Mode A — Project routing

1. **Project and current phase** — 2–3 lines summarizing goal, current phase, and main constraint.
2. **Recommended skills and exit triggers** — one row per recommended skill/phase:

   | Phase / Moment | Skill | Concrete gain | Start trigger | Stop trigger |
   | --- | --- | --- | --- | --- |

   If no available skill fits, state explicitly: **Use no skill** (and explain briefly why normal execution is better).
3. **Skills to avoid (or defer)** — available skills that look tempting by keyword but do not fit this phase, with a 1-line reason each.
4. **Early stop signals** — 3–4 project-specific warning signs that mean "turn the skill off now."
5. **Gaps (optional)** — only when a real recurring need has no available skill; label explicitly as *not installed* and note whether it is worth creating/finding one or simply working without a skill.

### For Mode B — Active check-up

1. **Verdict per active skill** — **KEEP**, **PAUSE / SWITCH**, or **STOP NOW**.
2. **Reason** — cite the exact fit criterion or stop condition triggered (1–2 lines).
3. **Next step** — if **KEEP**, state the next concrete stop trigger; if **PAUSE / SWITCH**, name the replacement skill (or normal workflow); if **STOP NOW**, state how to hand off cleanly without losing completed work.

## Calibration examples

- **Correct routing + exit:** A user studying a tricky Rust snippet from a catalog containing `lexical-text-decomposer` gets `lexical-text-decomposer` for the *study/reading* phase, with stop trigger: *"Stop as soon as you switch to editing, compiling, or debugging the crate."*
- **Capability mismatch:** A user asking to decompile a lost binary with `lexical-text-decomposer` gets **STOP NOW / Do not use** (`Out of scope`) and a clear gap note pointing to dedicated reverse-engineering tools instead of forcing the skill.
- **Anti-over-tooling:** A user asking to fix a 1-line typo with a catalog of heavy planning/swarm/analysis skills gets **Use no skill**—the overhead exceeds the task value (`Friction / latency`).
