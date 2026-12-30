# Medição: a skill indica a skill certa?

`scenarios.json` tem pedidos reais com a resposta esperada, usando as seis skills deste repositório. As respostas esperadas são um julgamento humano e podem ser discutidas.

## Procedimento cego

1. `python3 scripts/evaluate.py --blind` gera os pedidos sem o gabarito.
2. O modelo avaliado recebe esses pedidos e a lista de skills (`python3 scripts/catalog.py <pasta skills>`). Ele não pode abrir esta pasta `evaluations/`.
3. Condição A: recebe também o `SKILL.md` do skill-pointer. Condição B: recebe só a lista. A diferença entre as duas é o que a skill acrescenta.
4. Ele responde `{"c01": ["nome-da-skill"], "c11": []}`, com `[]` para "nenhuma".
5. `python3 scripts/evaluate.py respostas.json` corrige.

Quem escreveu os cenários não serve como avaliado: já conhece o gabarito. Uma única rodada não separa acerto de sorte; repita pelo menos três vezes por condição.

## Resultados

Nenhuma medição registrada ainda.
