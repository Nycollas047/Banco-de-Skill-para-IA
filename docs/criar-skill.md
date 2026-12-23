# Criar uma skill

[← Voltar ao catálogo](../README.md)

```
modelos/skill/ ─(novo)─▶ skills/<nome>/ ─(validar)─▶ (empacotar) ─▶ dist/<nome>.zip
```

1. `python scripts/banco.py novo nome-da-skill`
2. Edite `skills/nome-da-skill/SKILL.md`.
3. `python scripts/banco.py validar`
4. Acrescente a linha na tabela **Catálogo** do [README](../README.md).

## Estrutura de uma skill

```
nome-da-skill/
├── SKILL.md       obrigatório: name (igual ao nome da pasta) e description
├── agents/        opcional: metadados para o Codex
├── scripts/       opcional: código que a skill executa
├── references/    opcional: material de consulta
└── evaluations/   opcional: cenários e testes
```

## Avaliações

Indique no catálogo o que as avaliações comprovam: cenário esperado, execução manual ou teste automatizado.

Para os testes da `visual-inference-analyzer` (Python 3.10+):

```bash
cd skills/visual-inference-analyzer
pip install numpy Pillow pytest
pytest
```

Para os da `eco-code-ai` (Python 3.10+, só biblioteca padrão):

```bash
cd skills/eco-code-ai
python3 -m unittest discover -s tests -v
```
