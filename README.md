# Banco de Skill para IA

Um lugar único para guardar, validar e instalar skills para assistentes de IA.
Uma **skill** é uma pasta com um arquivo `SKILL.md`: instruções que a IA segue em um tipo de tarefa.

## Como as peças se encaixam

```
modelos/skill/  ──(novo)──▶  skills/<nome>/  ──(validar)──▶  (empacotar)  ──▶  dist/<nome>.zip
                                  │                                               │
                                  └── copiar a pasta ──▶ Claude Code / Codex      └──▶ app do Claude
```

| Caminho | O que é |
| --- | --- |
| `skills/` | O banco: uma pasta por skill |
| `modelos/skill/` | Ponto de partida para uma skill nova |
| `scripts/banco.py` | Cria, valida e empacota (só precisa de Python 3) |
| `dist/` | Pacotes gerados (não vai para o Git) |

## Skills disponíveis

| Skill | Para que serve |
| --- | --- |
| [`lexical-text-decomposer`](skills/lexical-text-decomposer/SKILL.md) | Decompõe texto palavra por palavra e, com confirmação, código token por token |
| [`skill-pointer`](skills/skill-pointer/SKILL.md) | Indica qual skill usar em cada fase de um projeto e quando parar |
| [`visual-inference-analyzer`](skills/visual-inference-analyzer/SKILL.md) | Analisa e compara imagens (jogos, fotos, arte, interfaces) com medições em Python |

## Começar a usar

Baixe o repositório (`git clone` ou **Code → Download ZIP**) e escolha onde usar.
Os exemplos abaixo usam `lexical-text-decomposer`; para outra skill, troque o nome.

### App do Claude

1. `python scripts/banco.py empacotar lexical-text-decomposer`
2. Abra [claude.ai/plugins](https://claude.ai/plugins) → **Add** → **Upload plugin**.
3. Envie `dist/lexical-text-decomposer.zip`.

Se o menu ainda mostrar **Customize**: Customize → Skills → **+** → Upload a skill.
A execução de código precisa estar ativada em Settings → Capabilities.
[Ajuda oficial](https://support.claude.com/en/articles/12512180-use-skills-in-claude).

### Claude Code

Copie a pasta da skill para `~/.claude/skills/` e chame com `/lexical-text-decomposer`.
[Documentação](https://code.claude.com/docs/en/skills).

```bash
mkdir -p ~/.claude/skills
cp -r skills/lexical-text-decomposer ~/.claude/skills/
```

### Codex (OpenAI)

Copie a pasta para `~/.agents/skills/` e chame com `$lexical-text-decomposer`.
[Documentação](https://learn.chatgpt.com/docs/build-skills).

```bash
mkdir -p ~/.agents/skills
cp -r skills/lexical-text-decomposer ~/.agents/skills/
```

### Teste rápido

> Use a skill lexical-text-decomposer: "O banco fica perto do banco."

Esperado: 6 ocorrências, 5 formas distintas e a ambiguidade de "banco" apontada.

## Adicionar uma skill

1. `python scripts/banco.py novo nome-da-skill`
2. Edite `skills/nome-da-skill/SKILL.md`.
3. `python scripts/banco.py validar`
4. Acrescente a linha na tabela **Skills disponíveis**.

As pastas `evaluations/` não são testes automatizados: em `lexical-text-decomposer` registram execuções manuais;
em `skill-pointer` descrevem cenários com o comportamento esperado, ainda sem resultado registrado.

A exceção é a `visual-inference-analyzer`, que tem testes automatizados. Ela precisa de Python 3.10+, NumPy e Pillow
(`pytest` para os testes); o passo a passo está no [guia de uso](skills/visual-inference-analyzer/COMO_USAR.txt).

```bash
cd skills/visual-inference-analyzer
pip install numpy Pillow pytest
pytest
```

## Sobre

Projeto de pesquisa para estudar português e código.

## Licença

[MIT](LICENSE): qualquer pessoa pode usar, copiar, modificar e redistribuir, mantendo o aviso de copyright e da licença.
