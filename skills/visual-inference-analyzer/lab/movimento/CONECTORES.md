# Conectores: VIA normal ↔ VIA Movimento

Para o agente que vai usar as duas. **Nada da VIA Movimento está validado:** a saída é rascunho que alguém vai olhar.

## Como se encaixam

```
VIA normal (estável)                         VIA Movimento (experimental, só nesta pasta)
--scan        cortes, escuro, câmera parada ─┐
perspective.py  ângulo, câmera torta, chão ──┼─► ponte preparar ─► preparo.json ─► extrair | rosto | blocos ─► clipe .json + .mp4
                                             │                                                                     │
o agente responde à pessoa ◄─────────────────┴───────────────── ponte provar ◄──────────────────────────────────────┘
```

A ligação tem um sentido só. A VIA normal não sabe que esta pasta existe, então dá para apagá-la sem quebrar nada.

## Qual das duas usar

| A pessoa quer | Use |
| --- | --- |
| medir imagem, cor, luz, FPS, flicker, fantasma, áudio | VIA normal; não abra esta pasta |
| saber o ângulo da câmera de um jogo | VIA normal: `scripts/perspective.py` |
| comparar dois vídeos do mesmo jogo | VIA normal |
| tirar o movimento de alguém para um boneco | VIA Movimento |
| uma animação nova sem vídeo | VIA Movimento: `pedir` e `mudar` (`KIT.md`); ângulo à mão só em último caso |

## Passo a passo do agente

1. `python via_mov.py ponte testar`. Ele usa a VIA de verdade numa conta de resposta conhecida e diz o que instalar.
   Se `ligada` for falso, pare e avise: alguém desligou de propósito. Item com `ok` falso: veja `sem_isto_para`; o resto funciona.
2. `python via_mov.py ponte preparar VIDEO --saida S`. Abra a `folha` e escolha um trecho com **uma** pessoa, inteira no quadro.
3. Gente: `extrair` ou `rosto`. Personagem de blocos: `blocos`. Se o comando recusar e nada for gravado, leia o motivo e troque o
   trecho ou a `--caixa`. Não contorne.
4. Abra o `.mp4` do clipe (vídeo | boneco). Se não bater, pare aqui.
5. `python via_mov.py ponte provar NOME --banco DIR` **antes de escrever a resposta**.
6. Responda com o que está em `pode_dizer`, diga tudo de `precisa_dizer` e nunca afirme o que está em `nao_pode_dizer`.

| `veredito` | O que fazer |
| --- | --- |
| `feito_a_mao` | pode usar; diga que não veio de vídeo |
| `olhar_antes_de_usar` | mostre o `.mp4` à pessoa antes de montar o mod |
| `revisado_por_agente` | melhor que o anterior, mas ainda precisa do olho da pessoa |
| `refazer` | não entregue; escolha outro trecho |

Numa receita vale o veredito da pior parte.

## Câmera vista de cima

```
python scripts/perspective.py cena.png marcas.json > camera.json          # na pasta da VIA
python via_mov.py ponte preparar VIDEO --saida S --perspectiva camera.json
```

Câmera torta vem em `camera.tombo` e vira `extrair --tombo`. O JSON de `--layers` também serve: dá o tombo, e o ângulo só por lente.
`camera.graus` só vem quando a medida é firme. Se vier vazio, não invente um ângulo: teste o clipe em 25 e em 45.

## Onde está a VIA normal

Só o `via_normal.py` importa a VIA. Ele procura em `VIA_PASTA`, depois na pasta em volta, depois numa vizinha `visual-inference-analyzer`.

| Situação | O que acontece |
| --- | --- |
| VIA não encontrada | menu, pedir, mudar, kit, ver, medir, montar, mao3d, corpo3d e blocos seguem; `extrair` segue sem a conferência pelos pixels |
| versão que não combina | recusa dizendo a versão achada e a que serve |
| função da VIA que mudou | `ponte testar` diz o nome dela e os argumentos novos |

## Como desfazer

| O que deu errado | Volta |
| --- | --- |
| a última gravação de um clipe ficou pior | `python via_mov.py voltar NOME --banco DIR` (repita para voltar mais) |
| não confio na VIA Movimento agora | `python via_mov.py ponte desligar` (nada é apagado; `ponte ligar` religa) |
| não quero mais o laboratório | apague `lab/movimento`; a VIA normal não muda |

## Contrato

`preparo.json` e a resposta de `provar` seguem `via-ponte/1`. Da VIA normal a ponte lê, no JSON da varredura, `source`, `cuts_s`, `dark_s`,
`frozen_s` e `still_stretches`; e, no da perspectiva, `circles` e `camera`. Se um desses campos sumir, ela para com a explicação.
As funções de dentro da VIA que usamos estão listadas em `via_normal.USADAS`, e um teste confere cada uma.
Testada com a VIA 5.15 pública e a 5.16. Quem mudar esses campos na VIA roda `python -m pytest -q testes -k ponte` aqui.
