[Português](instalacao.md) · **English**

# Install and use

[← Back to the catalog](../README.en.md)

```
download ──▶ install in your AI app ──▶ ask in plain language ──▶ the AI follows SKILL.md
```

The `python` commands need Python 3.10 or newer (`python3` on some systems)
and, unless noted, run from the repository's top folder.

## 1. Download

- **VIA 5.16.0:** download the [ready `.zip`](https://github.com/Nycollas047/Banco-de-Skill-para-IA/raw/main/downloads/visual-inference-analyzer-5.16.0.zip). No need to extract it before uploading to the Claude app.
- **Another skill:** download the repository (`git clone` or **Code → Download ZIP**) and build the package:

```bash
python scripts/banco.py empacotar lexical-text-decomposer
# creates dist/lexical-text-decomposer.zip
```

### Go back to the previous version

Install the old `.zip` over it: every version stays in [`downloads`](https://github.com/Nycollas047/Banco-de-Skill-para-IA/tree/main/downloads).
In the repository 5.15.0 is commit `d5583c4` (5.14.0 is `72c9594`): `git restore --source=d5583c4 --staged --worktree -- skills/visual-inference-analyzer` brings the folder back.

## 2. Install

### Claude app (web, desktop)

1. Open [claude.ai/plugins](https://claude.ai/plugins) → **Add** → **Upload plugin**.
2. Upload the `.zip`.

If the menu shows **Customize**: Customize → Skills → **+** → Upload a skill.
Code execution must be turned on in settings. Menus may change:
[official help](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

### Claude Code

Put the skill folder in `~/.claude/skills/` ([docs](https://code.claude.com/docs/en/skills)):

```bash
mkdir -p ~/.claude/skills
cp -r skills/lexical-text-decomposer ~/.claude/skills/
# or, with the downloaded .zip:
unzip visual-inference-analyzer-5.16.0.zip -d ~/.claude/skills/
```

On Windows the folder is `%USERPROFILE%\.claude\skills`; copy it with File Explorer.

### Codex (OpenAI)

Same idea, in `~/.agents/skills/` ([docs](https://learn.chatgpt.com/docs/build-skills)).

## 3. Use

Just ask, or name the skill: `/skill-name` in Claude Code, `$skill-name` in Codex.

Quick test:

> Use the lexical-text-decomposer skill: "The bank is by the bank."

Expected: each word listed in order and the ambiguity of "bank" pointed out.

For VIA, see [its own guide](via.en.md).

## Updating

Remove the old version of the skill (in the app, or its folder) and install the new one. Do not mix files from two versions.
