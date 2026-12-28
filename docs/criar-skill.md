**Português** · [English](creating-a-skill.en.md)

# Criar uma skill

[← Voltar ao catálogo](../README.md)

```
modelos/skill/ ─(novo)─▶ skills/<nome>/ ─(validar)─▶ (empacotar) ─▶ dist/<nome>.zip
```

1. `python scripts/banco.py novo nome-da-skill`
2. Edite `skills/nome-da-skill/SKILL.md`.
3. `python scripts/banco.py validar`
4. Acrescente a linha na tabela **Catálogo** do [README](../README.md) e do [README em inglês](../README.en.md).
5. `python scripts/banco.py empacotar nome-da-skill`

Se a skill tiver `tools/package_skill.py`, o `empacotar` usa essa ferramenta para decidir o que vai no pacote (a VIA deixa os testes de fora por causa do limite de 200 arquivos).

Ao lançar uma versão nova da VIA, gere o pacote, substitua o arquivo em `downloads/` e atualize os links dos guias.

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
pip install numpy Pillow PyYAML scipy pytest
pytest
```

Para os da `eco-code-ai` (Python 3.10+, só biblioteca padrão):

```bash
cd skills/eco-code-ai
python3 -m unittest discover -s tests -v
```
