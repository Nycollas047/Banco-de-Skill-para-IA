# Universal Knowledge Researcher (UKR) 1.0.1

Pesquisadora de conhecimento: entende o problema, divide em perguntas, vai às fontes originais, cruza o que encontrou e diz o que continua sem resposta.

```
SKILL.md ──▶ references/ (fluxo, navegação em wiki, avaliação de evidência)
    │
    ├──▶ data/sources.json   catálogo de fontes por área (ponto de partida, não limite)
    ├──▶ templates/          plano, registro (ledger) e relatório
    └──▶ scripts/ukr.py      confere o registro e gera o relatório (sem rede, só Python)
```

## Instalar

- **Claude (app):** envie o arquivo `universal-knowledge-researcher.skill` na área de skills, se a sua conta permitir.
- **Claude Code:** copie esta pasta para `~/.claude/skills/universal-knowledge-researcher/`.
- **Outro assistente:** entregue o `SKILL.md` e a pasta `references/`.

## Usar

"Pesquise por que meu jogo em Vulkan engasga." · "Confira se isso é verdade e mostre as fontes."

```
python scripts/ukr.py sources --domain game-development
python scripts/ukr.py check evaluations/ledger-shader-stutter.json
python scripts/ukr.py report evaluations/ledger-shader-stutter.json --out relatorio.md
```

Exemplos reais: [engasgo de shader](evaluations/report-shader-stutter.md), [alongamento e lesão](evaluations/report-stretching.md), [dilatação do alumínio](evaluations/report-aluminium.md). Resultado dos cenários: [`evaluations/test-report.md`](evaluations/test-report.md).

## Onde está o que o pedido original listava

| Pedido | Aqui |
|---|---|
| `config/` (pesquisa, avaliação, autonomia) | `SKILL.md` e `references/evidence.md` |
| `knowledge/` em YAML, um arquivo por área e por tipo | `data/sources.json`, com campos `domains` e `type` (JSON dispensa dependência) |
| `workflows/` | `references/workflow.md` e `wiki-navigation.md` |
| `templates/source-assessment.md` | a entrada de fonte em `templates/ledger.json` |
| `tests/*.md` | `evaluations/scenarios.md` e `tests/test_ukr.py` |

## Limitações

- Depende das ferramentas de busca e leitura do assistente; sem web não há pesquisa.
- As notas por critério são atribuídas pelo próprio modelo: servem para ordenar leitura.
- O script só detecta cópias declaradas (`derived_from`, `origin`, DOI ou URL iguais).
- `check.result` no catálogo vale para 02/01/2027 e para a ferramenta usada. Physiopedia e a Cochrane Library deram erro, Britannica foi bloqueada e o NCBI Bookshelf pediu CAPTCHA; o catálogo indica a alternativa (`fallback`).
- O script usa apenas a biblioteca padrão e precisa de Python 3.9 ou mais novo. O GitHub o testa em Linux e Windows (`.github/workflows/ukr.yml`).
- Os cenários foram executados por quem escreveu a skill; falta avaliação independente.
- Mensagens de erro e avisos do script saem em português.

## Próximos passos

1. Rodar os oito cenários numa conversa nova e comparar a resposta com e sem a skill.
2. Ler textos completos num caso de saúde (até aqui, só resumos).
3. Revisar o catálogo a cada poucos meses.
