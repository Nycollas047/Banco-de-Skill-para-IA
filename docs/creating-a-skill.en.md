[Português](criar-skill.md) · **English**

# Create a skill

[← Back to the catalog](../README.en.md)

```
modelos/skill/ ─(novo)─▶ skills/<name>/ ─(validar)─▶ (empacotar) ─▶ dist/<name>.zip
```

1. `python scripts/banco.py novo skill-name`
2. Edit `skills/skill-name/SKILL.md`.
3. `python scripts/banco.py validar`
4. Add a row to the **Catalog** table in the [README](../README.md) and the [English README](../README.en.md).
5. `python scripts/banco.py empacotar skill-name`

The command names are Portuguese: `novo` = new, `validar` = validate, `empacotar` = package.

If a skill has `tools/package_skill.py`, `empacotar` uses it to decide what goes in the package
(VIA leaves its tests out because of the 200-file limit).

For a new VIA version, build the package, replace the file in `downloads/` and update the links in the guides.

## Layout of a skill

```
skill-name/
├── SKILL.md       required: name (same as the folder) and description
├── agents/        optional: metadata for Codex
├── scripts/       optional: code the skill runs
├── references/    optional: reference material
└── evaluations/   optional: scenarios and tests
```

## Evaluations

Say in the catalog what the evaluations prove: expected scenario, manual run or automated test.

Tests for `visual-inference-analyzer` (Python 3.10+):

```bash
cd skills/visual-inference-analyzer
pip install numpy Pillow PyYAML scipy pytest
pytest
```

Tests for `eco-code-ai` (Python 3.10+, standard library only):

```bash
cd skills/eco-code-ai
python3 -m unittest discover -s tests -v
```
