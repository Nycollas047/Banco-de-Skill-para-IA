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

Version 1.1 · Skill selection, phase routing, and stop-condition auditing

Guide the user and agent to pick only high-leverage skills for a project—and to turn them off the moment they stop paying for their overhead. Keep recommendations concise, grounded in real available skills, and fast to apply.

## Core principles

1. **Zero fabrication:** Recommend only skills found in the supplied catalog, the session list, or `catalog.py`. If none can be inspected, ask briefly for the list, or label ideas as *not installed*.
2. **Less is more:** Default to **no skill** for straightforward tasks. At most **1 primary skill per phase** (2 only when their roles do not overlap).
3. **Every activation needs an exit rule:** State the concrete condition that ends the use.
4. **Match the phase, not just the topic:** A skill that helps while studying or planning often gets in the way while implementing.

## How much to read

Answer from the names and descriptions already at hand. Do more only when it can change the answer:

- **No list yet:** run `python scripts/catalog.py <folder> [<folder>...]` instead of recalling names, and check the skills the session lists.
- **Two skills look right, or the choice depends on a limit the description may omit:** read those `SKILL.md` files, not every one.
- `approx_instruction_tokens` and `approx_reference_tokens` are rough sizes: use them to weigh friction, not quality.
- A skill being worked on (the target) is not a skill used to do the work (the tool). Recommend it only as a tool.

## Modes of operation

Identify which mode matches the user's request:

- **Mode A — Project routing (choosing skills):** The user describes a project or goal and wants to know which skills to use, in what order, and when to stop each one.
- **Mode B — Active check-up (keep, switch, or stop?):** The user already has one or more skills active and wants to know whether to keep using them, switch, or stop now.

If the request is missing both the project goal and any skill list, ask **at most 2–3 short questions** (goal/phase, available skills, and any pain point) before recommending.

## When a skill is worth it

Only when it beats normal agent behavior: a protocol or safety check that matters in this phase, a repeatable multi-step procedure or tool, or protection against a failure the user cares about.

## Stop conditions

1. **`Completion exit`:** the goal of the phase is done.
2. **`Scope drift`:** the work changed mode (study to coding, exploration to delivery, one snippet to the whole repository).
3. **`Friction / latency`:** the skill's steps cost more than they return.
4. **`Out of scope`:** the task is outside what the skill does.
5. **`Rule conflict`:** two active skills demand incompatible things. Keep the one that owns the current phase.

## Output format

Match the user's language and use the **smallest format that answers**.

### Short (default): one task, one phase

One to three lines, with no headings or tables:

> Use `name` for <concrete gain>. Stop when <condition>.

or

> No skill: <reason>. <If a real need has no skill, say it is not installed.>

Add one "not `other-name`: reason" only when a keyword makes the other skill look right.

### Full project routing (Mode A): several phases, or the user asks for a plan

| Phase | Skill | Concrete gain | Start | Stop |
| --- | --- | --- | --- | --- |

Then, only the parts that have content: skills to avoid (tempting but wrong now), early warning signs, and gaps labeled *not installed*.

### Active check-up (Mode B): the user has a skill running

For each active skill: **KEEP**, **PAUSE / SWITCH** or **STOP NOW**, the stop condition or gain behind it, and the next step (next stop trigger, replacement, or how to hand off without losing work). One or two lines each.

## Calibration examples

- **Correct routing + exit:** A user studying a tricky Rust snippet from a catalog containing `lexical-text-decomposer` gets `lexical-text-decomposer` for the *study/reading* phase, with stop trigger: *"Stop as soon as you switch to editing, compiling, or debugging the crate."*
- **Capability mismatch:** A user asking to decompile a lost binary with `lexical-text-decomposer` gets **STOP NOW / Do not use** (`Out of scope`) and a clear gap note pointing to dedicated reverse-engineering tools instead of forcing the skill.
- **Anti-over-tooling:** A user asking to fix a 1-line typo with a catalog of heavy planning/swarm/analysis skills gets **Use no skill**—the overhead exceeds the task value (`Friction / latency`).
