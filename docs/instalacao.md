**Português** · [English](installation.en.md)

# Instalar e usar

[← Voltar ao catálogo](../README.md)

```
baixar ──▶ instalar no seu app de IA ──▶ pedir em linguagem normal ──▶ a IA segue o SKILL.md
```

Os comandos `python` pedem Python 3.10 ou mais novo (em alguns sistemas o nome é `python3`)
e, salvo aviso, rodam na pasta principal do repositório.

## 1. Baixar

- **VIA 5.16.0:** baixe o [`.zip` pronto](https://github.com/Nycollas047/Banco-de-Skill-para-IA/raw/main/downloads/visual-inference-analyzer-5.16.0.zip). Não precisa extrair para enviar ao app do Claude.
- **Outra skill:** baixe o repositório (`git clone` ou **Code → Download ZIP**) e gere o pacote:

```bash
python scripts/banco.py empacotar lexical-text-decomposer
# cria dist/lexical-text-decomposer.zip
```

### Voltar para a versão anterior

Instale o `.zip` antigo por cima: todas as versões ficam em [`downloads`](https://github.com/Nycollas047/Banco-de-Skill-para-IA/tree/main/downloads).
No repositório, a 5.15.0 é o commit `d5583c4` (e a 5.14.0, `72c9594`): `git restore --source=d5583c4 --staged --worktree -- skills/visual-inference-analyzer` traz a pasta como era.

## 2. Instalar

### App do Claude (site, computador)

1. Abra [claude.ai/plugins](https://claude.ai/plugins) → **Add** → **Upload plugin**.
2. Envie o `.zip`.

Se o menu mostrar **Customize**: Customize → Skills → **+** → Upload a skill.
A execução de código precisa estar ativada nas configurações. Os menus podem mudar:
[ajuda oficial](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

### Claude Code

Coloque a pasta da skill em `~/.claude/skills/` ([documentação](https://code.claude.com/docs/en/skills)):

```bash
mkdir -p ~/.claude/skills
cp -r skills/lexical-text-decomposer ~/.claude/skills/
# ou, com o .zip baixado:
unzip visual-inference-analyzer-5.16.0.zip -d ~/.claude/skills/
```

No Windows, a pasta é `%USERPROFILE%\.claude\skills`; copie pelo Explorador de Arquivos.

### Codex (OpenAI)

Mesma ideia, em `~/.agents/skills/` ([documentação](https://learn.chatgpt.com/docs/build-skills)).

## 3. Usar

Peça normalmente, ou cite a skill: no Claude Code `/nome-da-skill`, no Codex `$nome-da-skill`.

Teste rápido:

> Use a skill lexical-text-decomposer: "O banco fica perto do banco."

Esperado: 6 ocorrências, 5 formas distintas e a ambiguidade de "banco" apontada.

Para a VIA, veja o [guia próprio](via.md).

## Atualizar

Apague a versão antiga da skill (no app, ou a pasta) e instale a nova. Não misture arquivos de duas versões.
