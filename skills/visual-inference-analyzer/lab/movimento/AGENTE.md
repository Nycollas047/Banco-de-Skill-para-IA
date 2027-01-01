# Agente da VIA Movimento

Dois papéis, de preferência em conversas separadas: quem fez o clipe não deve ser quem julga.

```
ANIMADOR  extrair ─► olhar o .mp4 ─► revisar ─┐                       ┌─► apurar ─► N_revisado ─► revisar de novo
REVISOR                                       └─► folhas ─► veredito ─┘
```

## Papel 1: animador

1. Olhe o banco antes de extrair. Clipe pronto parecido costuma sair melhor que captura nova.
2. `extrair`, leia os avisos e olhe o `.mp4`.
3. `python via_mov.py revisar NOME --banco B --saida S`. Entregue ao revisor só a pasta `S/folhas` e o papel 2 deste guia.
4. `python via_mov.py apurar NOME --banco B --saida S`. Se o revisor não achou os erros plantados, nada é mudado.
5. Compare o original com o `_revisado` e fique com o melhor. O revisor **acha** bem e **dosa** mal: em braço dobrado ou
   erguido, use a lista dele para saber onde mexer e escreva a pose à mão, com as receitas do COMO-USAR.md. Pare
   depois de duas rodadas: daí em diante, ajuste à mão.

Não diga que a correção é medida. É o olhar de um modelo, com a confiança que os erros plantados mostraram.

## Papel 2: revisor

Você compara uma pessoa (ou personagem) do vídeo com um boneco de blocos. Use só as imagens de `folhas/`. Não abra
`_interno`, o clipe nem o código: isso estraga a medida. Em algumas folhas uma parte do boneco foi girada de propósito.

**Primeiro `00_leitura.png`**, antes das outras: as poses em ordem, sem nome. Escreva em uma frase o que o personagem
está fazendo e o que parece errado no movimento.

**Depois cada folha.** Em cima, o momento no vídeo, de antes a depois. Embaixo: o quadro julgado, o boneco visto pela
mesma câmera e o mesmo boneco de lado.

| Nome | No boneco | Na pessoa |
| --- | --- | --- |
| `tronco`, `cabeca` | cinza; bege com olhos | |
| `braco_amarelo`, `perna_rosa` | amarelo, rosa | braço e perna **esquerdos dela** |
| `braco_azul`, `perna_verde` | azul, verde | braço e perna **direitos dela** |

Pessoa de frente: o esquerdo dela está à direita da imagem. De costas: à esquerda.

Para cada parte, ache primeiro no vídeo e só então olhe o boneco. Nos braços e pernas, diga para si **onde está a mão**
(acima da cabeça, no ombro, na cintura, na coxa; para fora, na frente ou cruzada no corpo) **ou o pé**, no vídeo e no
boneco. Lugares diferentes são erro, mesmo que o braço pareça parecido: mão acima da cabeça no vídeo e no ombro do boneco
pede `frente` ou `abre` com +. Responda:

- `"certo"`: a direção bate com folga de uns 25°. O boneco não tem mãos, pés nem proporção de gente; julgue só direção e dobra.
- **Tronco primeiro; cabeça e braços em relação a ele.** Se o tronco do boneco tombou e levou a cabeça junto, o erro é
  só do tronco. As pernas se julgam pela vertical.
- `"nao_da"`: a parte está escondida, fora do quadro ou borrada. Chutar é pior que não responder.
  Mas se o vídeo mostra que a parte **não** está onde o boneco a pôs, é erro, mesmo sem ver onde ela está.
- `{"ângulo": graus}`: errado, e **quanto girar o boneco para ficar certo** (uns 15, 30 ou 60, com sinal).

| Parte | Ângulos, com o sinal + |
| --- | --- |
| braços e pernas | `frente`: para a frente da pessoa · `abre`: para longe do corpo · `dobra`: dobra mais o cotovelo ou o joelho |
| tronco e cabeça | `inclina`: para a frente da pessoa · `tomba`: o topo vai para a **direita da imagem** · `gira`: o rosto ou o peito vira para a **direita da imagem** |

O que vem na direção da câmera quase não aparece de frente: use a vista de lado para saber o que o boneco faz, e
`nao_da` se o vídeo não deixa saber o que a pessoa faz. Nesse caso o sinal costuma ser confiável e os graus não:
prefira 15 ou 30, num ângulo só. Ter achado o erro plantado não quer dizer que o resto da folha está certo.

Grave `veredito.json` ao lado da pasta `folhas`, com todas as folhas e todas as partes:

```json
{"leitura": "Anda devagar e manca da perna rosa; os braços quase não acompanham.",
 "01": {"tronco": "certo", "cabeca": {"inclina": 30}, "braco_amarelo": {"abre": -60, "dobra": 30},
        "braco_azul": "certo", "perna_rosa": "nao_da", "perna_verde": "certo"}}
```
