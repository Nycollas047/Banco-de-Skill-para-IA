# Medição: a skill indica a skill certa?

`scenarios.json` tem pedidos reais com a resposta esperada, usando as oito skills deste repositório. As respostas esperadas são um julgamento humano e podem ser discutidas.

## Procedimento cego

1. `python3 scripts/evaluate.py --blind` gera os pedidos sem o gabarito.
2. O modelo avaliado recebe esses pedidos e a lista de skills (`python3 scripts/catalog.py <pasta skills>`). Ele não pode abrir esta pasta `evaluations/`.
3. Condição A: recebe também o `SKILL.md` do skill-pointer. Condição B: recebe só a lista. A diferença entre as duas é o que a skill acrescenta.
4. Ele responde `{"c01": ["nome-da-skill"], "c11": []}`, com `[]` para "nenhuma".
5. `python3 scripts/evaluate.py respostas.json` corrige.

Quem escreveu os cenários não serve como avaliado: já conhece o gabarito. Uma única rodada não separa acerto de sorte; repita pelo menos três vezes por condição.

## Resultados

Medidos na versão 1.0 da instrução, com os 24 pedidos e as seis skills de então. A versão 1.1, mais curta, e os pedidos c25 a c28 ainda não foram medidos.

### 30/12/2026, Claude Sonnet 5.6, três rodadas por condição

| Condição | Acertos por rodada | Tokens médios por rodada (24 pedidos) |
|---|---|---|
| A: com o skill-pointer | 24, 24, 24 de 24 | cerca de 81 mil |
| B: só a lista | 24, 24, 24 de 24 | cerca de 64 mil |

### 30/12/2026, Claude Haiku (modelo menor), três rodadas por condição

| Condição | Acertos por rodada | Tokens médios por rodada (24 pedidos) |
|---|---|---|
| A: com o skill-pointer | 24, 24, 24 de 24 | cerca de 84 mil |
| B: só a lista | 24, 24, 24 de 24 | cerca de 67 mil |

O que isso mostra: neste catálogo, a skill não melhorou a escolha de nenhum dos dois modelos e custou cerca de um quarto a mais.

O que não mostra:
- O teste atingiu o teto, então não distingue as condições. Eram seis skills com descrições bem diferentes.
- Os dois modelos avaliados são da mesma família do que escreveu o gabarito, e podem repetir o mesmo julgamento.
- Só a escolha foi medida. Regras de parada, ordem das fases e formato da resposta não foram.
- Nada foi medido com modelos de outras empresas, nem com um catálogo grande ou com skills parecidas.
- Os avaliadores foram instruídos a ficar na própria pasta; o isolamento não foi imposto pelo sistema.
