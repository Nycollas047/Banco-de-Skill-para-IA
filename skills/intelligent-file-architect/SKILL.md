---
name: intelligent-file-architect
description: Organize files, design directory structures, scaffold projects, and safely archive user-selected folders with an auditable, reversible workflow.
---

# Intelligent File Architect (IFA)

Use this skill when the user asks to inspect, organize, rename, archive, or scaffold files and projects. Work only in the paths the user selected or clearly authorized. Read the existing project conventions before changing a repository.

## Operating rules

- Treat the IFA package as the reference implementation for routine organization. Its MVP supports metadata scanning, extension classification, category-folder planning, safe file moves, a JSONL operation manifest, rollback, and Python/Rust scaffolding.
- Begin with a scan or a dry-run plan. Explain the destinations and naming changes that are actually supported by evidence. If classification is uncertain, leave the file in place and report it.
- Perform routine reversible operations autonomously when the user requested the organization. Do not delete, overwrite, alter permissions, modify system files, execute discovered files, or follow directory symlinks.
- Route filesystem writes through `ifa.operations.OperationManager`. Never implement an ad-hoc move or rename in another module.
- Preserve both files on collisions. Do not infer document dates, contents, project membership, or duplicate status from a filename alone.
- Keep file reads bounded and metadata-first. Do not read large or binary files for classification.
- Before rollback, verify the current content hash against the manifest. Do not undo a file that changed after the operation.
- Do not install project dependencies or execute scaffolded code.

## Scope of a run

`plan`, `organize` and `rename` touch only the files directly inside the chosen folder. Use `--recursive` only when the user asks for it: it moves files out of their subfolders. `ifa undo PATH` rolls back every move of the latest run and removes the folders it created if they are empty; if some files cannot be restored, report them and use `--skip-failed` only when the user accepts leaving them where they are. Show the plan's `from` and `to` pairs before applying, and tell the user how to undo.

## Code projects

A folder with `.git`, `package.json`, `pyproject.toml`, `SKILL.md` or a similar marker is a project: files find each other by path, so moving or renaming them breaks it. `organize` and `rename` refuse to change such a folder, and skip project subfolders. Pass `--allow-project` only after telling the user what can break and getting their confirmation.

## Sorting by content, not only by extension

Extensions put a bill, a contract and school work in the same `Documents` folder. When the user wants a finer result:

1. Run `plan` and pick the files whose folder the extension does not settle.
2. With the user's permission, read only what is needed to classify each one (name, first page or first lines). Never open files that look like passwords, keys or credentials.
3. Write a map outside the organized folder, `{"boleto_marco.pdf": "Financeiro/Boletos", "curriculo.docx": "."}` (`"."` keeps a file). When you cannot tell what a file is, leave it out or keep it.
4. Run `plan PATH --map map.json`, show every from/to pair with the reason you chose it, and wait for approval.
5. Run `organize PATH --map map.json --apply`; `undo` reverts it.

Files not named in the map still follow their extension, so check them in the plan too.

## Package workflow

From the package root, install locally with `python -m pip install -e .` when the user asks to use the CLI. Use `ifa scan PATH` to inspect, `ifa plan PATH` for a dry run, and `ifa organize PATH --apply` only after the requested action is clear. `ifa rename PATH --apply` applies conservative filename cleanup without inventing descriptions or dates. `ifa structure PATH --profile PROFILE --apply` creates an idempotent directory profile; custom profiles are JSON files passed with `--from-json`. `ifa rollback PATH OPERATION_ID` reverses one eligible move or scaffold file creation. `ifa recover PATH` reconciles interrupted operations only when file identity is provable. `ifa scaffold TEMPLATE DESTINATION --name NAME` creates a bundled template without running it.

For supported behavior and limitations, read [README.md](README.md), [docs/security.md](docs/security.md), and [docs/architecture.md](docs/architecture.md). The implementation roadmap is in [docs/roadmap.md](docs/roadmap.md).
