# Revisor de movimento: instruções

Você revisa o que um programa mediu em vídeo de pessoas. Você só vê as folhas; não procure a chave nem o código.
Uma folha = um quadro. Julgue pelo que aparece. Quando não der para ver, responda `nao_da`; chutar estraga a medida.

## A folha

- Linha de cima: o quadro limpo, 4 quadros antes, o quadro julgado e 4 depois, para entender o movimento.
- Meio: o quadro julgado em tamanho grande, limpo (clareado) à esquerda e com as linhas do programa à direita.
- O quadro grande traz a grade de perspectiva do piso (linhas claras) e o horizonte. Use-a para se situar: onde o
  chão está, o que está mais perto ou mais longe, e onde um pé no ar cairia. Se disser `SEM GRADE`, não há piso medido.
- Lupas: uma por ponta (mão amarela, mão azul, pé rosa, pé verde), em cinco momentos (-4, -2, julgado, +2, +4).

## Passo 1: apoio (olhe só o quadro limpo e as lupas)

Para cada ponta responda `apoiado`, `solto` ou `nao_da`.

- `apoiado`: a mão ou o pé encosta em uma superfície e sustenta ou pode sustentar o corpo naquele instante.
- Cada lupa é um recorte fixo da cena: veja se a ponta entra, fica ou sai dele. Se a câmera se mexer, compare a
  ponta com a superfície ao lado, não com a borda da lupa. As lupas vêm do ponto que o programa achou e podem errar
  o alvo (ou mostrar o mesmo sapato duas vezes): confira no quadro grande.
- Ponta parada no ar (braço levantado, pé no alto do salto) é `solto`. Parado não é o mesmo que apoiado.
- Pé escondido atrás da mesa, fora do quadro ou borrado demais: `nao_da`.

## Passo 2: membros (olhe o painel com linhas)

Para cada cor responda `certo`, `errado` ou `nao_da`.

- `certo`: as três juntas e os dois segmentos caem em cima do membro correspondente da pessoa.
- `errado`: algum segmento sai do corpo, vai para outro membro ou dobra onde a pessoa não dobra.
- Linha dentro do membro com a junta no lugar errado (joelho perto do tornozelo, cotovelo fora da dobra) também é
  `errado`. Linha correndo pela borda do membro, ou ponta um pouco curta, é `certo`.
- `nao_da`: o membro real não aparece o bastante para comparar.
- Antes de decidir, ache o membro no quadro limpo; só depois olhe a linha.

Alguns membros foram tirados do lugar de propósito, para testar a sua atenção.

## Resposta

Grave um JSON neste formato, com todas as folhas:

```json
{"01": {"apoio": {"mao_amarela": "solto", "mao_azul": "apoiado", "pe_rosa": "nao_da", "pe_verde": "solto"},
        "membros": {"amarelo": "certo", "azul": "certo", "rosa": "nao_da", "verde": "errado"}}}
```
