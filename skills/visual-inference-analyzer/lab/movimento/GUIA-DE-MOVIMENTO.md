# Guia de movimento para modelos

Para criar animação que pareça de ser vivo. Comandos e formatos: [COMO-USAR.md](COMO-USAR.md).

## A ideia central

Um corpo vivo nunca faz uma coisa só. Pense em andares, de baixo para cima; cada um continua enquanto os outros mudam:

```
6 rosto     olhos, pálpebra, boca                     o que ele pensa
5 olhar     cabeça procura o assunto                  o que importa agora
4 gesto     um braço, às vezes os dois                a ação pedida
3 tronco    soma tudo e mantém o equilíbrio           quanto custa
2 pernas    andar, correr, apoiar o peso              para onde vai
1 vida      respirar, trocar o peso de perna          está vivo
```

Antes de animar, responda: **o que não pode parar?** É a base. **O que entra por cima?** É o gesto. **Para onde ele olha?**
**O que o corpo paga por isso?** É a compensação.

## Exemplo: olhar o relógio correndo

| Andar | O que acontece | Por quê |
| --- | --- | --- |
| pernas | seguem no mesmo passo | parar a perna é cair ou frear |
| braço do relógio | sobe quando já vinha para a frente | aproveita o balanço, não briga com ele |
| cabeça | sai depois da mão, chega quase junto | não há o que ver antes de o pulso chegar |
| olhos e pescoço | a cabeça faz parte do caminho, os olhos o resto | ninguém encosta o queixo no peito |
| tronco | gira um pouco mais | o braço parado deixou de cancelar o giro das pernas |
| outro braço | balança um pouco mais | mesma razão |
| braço do relógio | treme de leve com cada pisada | está preso a um corpo que corre |
| volta | a cabeça volta primeiro, o braço depois | a atenção já foi para o caminho |

Em receita, com isso tudo automático:

```json
{"nome": "correr_olhando_relogio", "descricao": "Corre, confere a hora e volta ao ritmo.", "serve_para": ["correr"],
 "base": "correr", "voltas": 8, "respira_por_min": 47,
 "camadas": [{"gesto": "olhar_relogio", "em_s": 1.6, "olhar_para": "mao_e"}]}
```

Salve no seu banco: ela vira um clipe com esse nome. Campos da camada: `gesto`, `em_s`, `olhar_para` (`mao_d`, `mao_e` ou
`[direita, altura, frente]` em metros), `lado` (`d`/`e`, espelha), `partes`, `entra_s`, `sai_s`, `solto` (0 a 1).

## Combinar sem quebrar

| Base | Aceita por cima | Não aceita |
| --- | --- | --- |
| correr | relógio, suor, olhar para trás, gritar | carregar peso com as duas mãos, cena longa no celular |
| andar | acenar, beber, falar, celular, coçar | agachar, chutar |
| parado | quase tudo | |
| golpe | grito, olhar no alvo | outro gesto de braço |

- Um gesto por braço de cada vez. Dois gestos seguidos: deixe meio segundo de base entre eles.
- Gesto que exige equilíbrio (chutar, pegar do chão) não é camada: é um clipe próprio, e a base para.
- Quanto mais difícil o gesto, mais a base perde: reduza a velocidade uns 5 a 15% ou encurte o passo.

## Física em seis regras

1. **Pé no chão não desliza.** A velocidade do personagem é a do passo. `medir` diz quanto escorrega.
2. **Dois corpos não ocupam o mesmo lugar.** `medir` lista o que atravessa; `distancia` diz de onde o golpe encosta.
3. **Nada começa do nada.** Recuo antes do golpe, joelho dobra antes do pulo, olhos antes do corpo.
4. **Nada para de uma vez.** Quadril para, depois tronco, braço, mão. Uns 0,05 a 0,1 s entre um e outro.
5. **O peso fica sobre o apoio.** Num pé só, o quadril vai para cima dele. Inclinou para a frente? Está indo ou caindo.
6. **Mais velocidade não é só tocar mais rápido.** Andar sempre tem um pé no chão; correr tem voo. Pessoas trocam perto de
   Froude 0,5 (velocidade² ÷ (9,81 × perna)). `medir` mostra esse número.

## Contexto muda o mesmo gesto

| Ele está | O que muda no gesto |
| --- | --- |
| cansado | respira mais (40 a 60 por min), tronco cai, gesto mais baixo e lento, volta demorada |
| com pressa | entra e sai rápido, olhar de relance (0,3 a 0,5 s), base não perde ritmo |
| com medo | olha antes de mover, ombros altos, gesto perto do corpo, para no meio |
| confiante | gesto aberto, cabeça erguida, pausa no fim |
| ferido | protege um lado, passo desigual, a mão vai ao lugar |
| criatura | escolha **um** defeito de gente (peso, espasmo, assimetria) e mantenha o resto coerente |

## Variar sem recapturar

Mude uma coisa por vez: ritmo (`t` × 0,8 a 1,3), tamanho do arco (× 0,7 a 1,3), inclinação do tronco (± 10°), lado (`espelhar`),
instante do gesto (`em_s`), para onde olha. Duas pessoas andando iguais parecem clones: dê a cada uma ritmo e postura.

## Rosto

O rosto é mais uma camada. Receita de corpo com rosto:

```json
{"base": "andar_normal", "voltas": 4, "camadas": [{"gesto": "rosto_susto", "em_s": 0.9}, {"gesto": "olhar_para_tras", "em_s": 1.3}]}
```

- O rosto reage **antes** do corpo: 0,1 a 0,3 s antes do gesto ou do passo mudar.
- Susto e dor entram em 0,1 s; alegria e tristeza em 0,4 a 0,7 s. Todas saem mais devagar do que entram.
- Comece por três lugares: sobrancelha, pálpebra, boca. Um só parece máscara; nos três no máximo parece caricatura.
- Sorriso sem pálpebra parece falso. Raiva é sobrancelha baixa com olho **aberto**; com olho fechado vira dor.
- Pisque ao virar a cabeça. Ninguém encara sem piscar por mais de uns 5 s.
- De longe ou de cima o rosto some: leve a emoção para a postura e a cabeça.

## Câmera de cima e inclinada

O movimento fica igual ao real; o que se ajusta é a **leitura**. Veja com `ver NOME --camera 45`.

| Movimento | Visto 45° de cima | O que fazer |
| --- | --- | --- |
| sobe e desce (quadril, mão) | aparece uns 70% | aumentar o arco até 1,3× |
| para a frente, vindo ou indo | aparece uns 70% e se confunde com subir | somar `abre` ou `gira` |
| para o lado | aparece inteiro | é aqui que a ação se lê: abra braços e pernas |
| cabeça baixa | vira só cabelo | inclinar menos, usar o giro |
| mão na frente do peito | some contra o corpo | afastar do tronco, usar o braço do lado da câmera |

- Não incline o personagem para "compensar" a câmera: ele passa a andar caindo.
- Não mude o passo: nessa vista o chão aparece inteiro, e pé que desliza é o que mais se nota.
- Gesto pequeno pede pose final segurada por mais tempo (0,4 s ou mais).
- Se o **vídeo de origem** foi filmado de cima, use `extrair --inclinacao GRAUS`, ou a pessoa sai deitada.

## Roteiro de trabalho

1. Base no banco? Gesto no banco? Então é receita, não animação nova.
2. Gesto novo: 3 a 5 poses, só das partes que usa, corpo em pé. Não inclua as pernas.
3. `medir` → corrija o que ele avisar.
4. `ver` de frente e de lado, depois `ver --camera` na câmera do jogo.
5. Para conferir contra vídeo, `revisar` com um agente ([AGENTE.md](AGENTE.md)).

Os números deste guia são ponto de partida de animador, não medida de vídeo, salvo quando diz `medir`.

## Câmera medida num jogo real (Digimon World: Reloaded, trailer em 360p, 01/01/2027)

| Mapa | `--camera` |
| --- | --- |
| sala de gelo | 22 a 25 |
| arena dos corais | 30 |
| cidade dos circuitos | 35 a 38 |
| gramado da arena | 43 |

- Não existe uma câmera só: cada mapa tem a sua. Teste o clipe em 25 e em 45 antes de dar por pronto.
- O cenário é uma pintura que desliza: o boneco anda, a inclinação não muda.
- No mapa de gelo o personagem encolhe uns 30% por altura de tela. Dentro do próprio corpo isso dá menos de 5%, então a prévia sem perspectiva serve.
- O ângulo sai de `scripts/perspective.py` (círculo no chão); veja o guia de perspectiva da VIA.
