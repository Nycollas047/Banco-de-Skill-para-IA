# Instalar e usar

[← Voltar ao catálogo](../README.md)

Baixe o repositório (`git clone` ou **Code → Download ZIP**) e escolha onde usar.
Os exemplos usam `lexical-text-decomposer`; para outra skill, troque o nome.
Os comandos `python` pedem Python 3 e devem ser rodados na pasta principal do repositório.

## App do Claude

1. `python scripts/banco.py empacotar lexical-text-decomposer`
2. Abra [claude.ai/plugins](https://claude.ai/plugins) → **Add** → **Upload plugin**.
3. Envie `dist/lexical-text-decomposer.zip`.

Se o menu ainda mostrar **Customize**: Customize → Skills → **+** → Upload a skill.
A execução de código precisa estar ativada em Settings → Capabilities.
[Ajuda oficial](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

## Claude Code

Copie a pasta da skill e chame com `/lexical-text-decomposer`.
[Documentação](https://code.claude.com/docs/en/skills).

```bash
mkdir -p ~/.claude/skills
cp -r skills/lexical-text-decomposer ~/.claude/skills/
```

## Codex (OpenAI)

Copie a pasta da skill e chame com `$lexical-text-decomposer`.
[Documentação](https://learn.chatgpt.com/docs/build-skills).

```bash
mkdir -p ~/.agents/skills
cp -r skills/lexical-text-decomposer ~/.agents/skills/
```

## Teste rápido

> Use a skill lexical-text-decomposer: "O banco fica perto do banco."

Esperado: 6 ocorrências, 5 formas distintas e a ambiguidade de "banco" apontada.
