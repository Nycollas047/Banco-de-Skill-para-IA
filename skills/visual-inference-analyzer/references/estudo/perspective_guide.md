# Guia do agente de perspectiva

Base: ideia de Nyck (desenho de arquitetura por cima da cena) e estudo de perspectiva, projeção e grades que ele reuniu.
Três coisas diferentes: **grade** (malha), **guia** (linha que orienta) e **método** (processo). A ferramenta faz grade e guia; o método é do agente.

## Como as partes se encaixam

`--find` numera as retas -> o agente escolhe quais são paralelas no mundo -> a ferramenta ajusta e calcula -> o tipo de projeção diz qual grade vale -> as figuras são comparadas com essa grade.

## Passo a passo

1. `python3 scripts/perspective.py cena.png --find --png numeros.png` e abra a imagem.
2. Escolha 3 ou mais números por direção: `x` e `z` no chão, `up` na vertical. Longos, afastados e de **objetos diferentes**.
   Fora: sombra, rampa, máquina inclinada, folha, coisa redonda.
3. `python3 scripts/perspective.py cena.png marcas.json --svg o.svg --png o.png`
4. Leia `projection.type`, depois `camera.state`, só então as figuras.
5. Abra o desenho. Linha colorida fora da aresta = marca errada: troque e repita.

```json
{"lines": {"x": [3, 8, 11], "z": [5, 6, 14], "up": [2, 9, 17]},
 "figures": [{"who": "heroi", "at": "perto", "feet": [51, 49], "top": [50, 30], "chin": [50, 34], "draw": "cylinder"}],
 "floor_square": [[40, 60], [55, 60], [58, 70], [37, 70]]}
```

`draw`: `box` (volume) ou `cylinder` (anéis nos pés, meio e topo). `chin` dá a altura em cabeças. `floor_square` só serve em 1 ponto.

## Cena sem aresta reta: círculo, caminhada e rolagem

Mapa de grama, praia ou pedra não tem reta. Três pistas resolvem, nesta ordem:

| Pista | O que marcar | O que sai |
|---|---|---|
| **Círculo deitado** (tampa, anel pintado, boca de barril) | `"circles": [{"name": "tampa", "ellipse": [cx, cy, largura, altura]}]`, em % | ângulo de cima **naquele ponto**, quase sem depender da lente |
| **Rolagem** | `perspective.py A.png --scroll B.png C.png` (quadros seguidos) | `slides_flat` = pintura que desliza; `camera_moves` = câmera que anda; `map_shift` de cada quadro |
| **Alguém andando** para o fundo | `"walk": [{"at": [x, y], "size": px, "map_shift": [x, y]}]`, 4 passos ou mais | distância até o horizonte e, junto com um círculo do **mesmo mapa**, a lente |

- Marque a borda de **cima** do objeto. Incluir a espessura aumenta o ângulo: numa tampa real, 49 graus viraram 43.
- Meça dois objetos no mesmo mapa. `circles_agree` diz se contam a mesma câmera.
- Em `walk`, use a **cabeça** (redonda), não a altura: correndo, a altura muda 10% de um passo para outro.
- Em `slides_flat` o centro óptico anda com a pintura. Não suponha que ele está no meio da tela.
- Limite: a ferramenta não sabe se o objeto é mesmo redondo e nivelado. Pintura à mão pode errar alguns graus.

## Qual projeção, qual grade, qual erro

| `type` | Retas | Tamanho da mesma figura | Erro típico |
|---|---|---|---|
| `one_point` | só a profundidade converge | encolhe com a distância | espaço entre linhas do fundo no olho; use `floor_square` |
| `two_point` | duas direções do chão convergem; vertical reta | encolhe | dois horizontes na mesma cena |
| `three_point` | as três convergem | encolhe e inclina | personagem em pé reto numa câmera alta |
| `isometric` | paralelas a 30 graus | **igual em todo lugar** | boneco que encolhe ao andar para o fundo |
| `dimetric` | paralelas; 26,6 graus é a grade 2:1 dos jogos | **igual em todo lugar** | misturar peça de 30 com peça de 26,6 |
| `trimetric` | paralelas, três escalas | **igual em todo lugar** | medir os três eixos com a mesma régua |
| `oblique` | frente reta, profundidade inclinada | **igual em todo lugar** | escolher a profundidade sem regra fixa |
| `parallel_inconsistent` | nenhuma câmera única dá esses eixos | não julgar | peças desenhadas em sistemas diferentes |
| `unknown` | faltam retas boas | não julgar | concluir assim mesmo |

## Quando não acreditar

- `camera.state: weak`: a câmera muda muito se uma marca sair. Não cite o ângulo. Aconteceu num teste real: três "verticais" da mesma máquina
  inclinada deram 61 graus, com margem de 34 a 78.
- `tentative`: retas soltas. Diga "parece".
- `assumes`: a câmera nivelada supõe o centro óptico no meio do quadro, ou que o piso marcado é quadrado.
- `disagreement_deg` baixo com linhas curtas e juntas prova pouco.

## Coerência da cena (olho do agente, com apoio)

| Sistema | Pergunta | Apoio |
|---|---|---|
| projeção | tudo usa a mesma câmera? | este guia |
| profundidade | tamanho, sobreposição e altura na tela concordam? | `size_vs_same_figure`; o resto é visual |
| contato | o pé está no chão? | `scene_tools.py contact` |
| luz | a sombra segue a mesma direção? | `scene_tools.py ground`, `match` |
| ar (perspectiva atmosférica) | o longe perde contraste e puxa para a cor do céu? | `--regions` com perto e longe, comparando contraste e cor |
| corpo | o encurtamento combina com a câmera? | sem instrumento: compare com os anéis do cilindro |

Atmosfera no longe é escolha de clima, não obrigação: em noite, interior ou estilo chapado pode não existir.

## Fora do alcance

Curvilínea (4, 5 e 6 pontos, olho de peixe), anatomia (Loomis, Reilly, Asaro, 8 cabeças como norma), gesto e pose. A ferramenta não os desenha nem
julga. Oito cabeças é convenção de desenho, não regra: personagem de 3 cabeças é estilo.

Círculo, caminhada e rolagem: **experimental**. 45 discos sintéticos com câmera conhecida: erro mediano 0,2 grau, maior 3,2. Num trailer comprimido em
360p, pares de objetos do mesmo mapa concordaram em até 3 graus; não há gabarito do jogo.

Situação: testado em 7 projeções sintéticas (tipo certo em todas) e aberto em cenas de um jogo real. Não validado com pessoas.

## Ângulo estranho: torta, de baixo, a pino

Com arestas em três direções, `camera` traz também:

| Campo | O que é |
|---|---|
| `looks_down_deg` | negativo = a câmera olha **para cima** |
| `roll_deg` | câmera torta para o lado (ângulo holandês); `null` quando ela está a pino, porque aí "torta" não quer dizer nada |
| `field_of_view_deg` | abertura horizontal da lente |
| `shot` | nome da tomada: `high angle`, `low angle, looking up`, `straight down`, `Dutch angle` |

Sem arestas: dois ou mais círculos que tombam para o mesmo lado dão `camera_roll_from_circles`. Um só não serve, pode ser o objeto que está torto.

## Paralaxe: estudar ou recriar um cenário em camadas (experimental)

```bash
python3 scripts/perspective.py A.png --layers B.png C.png --png mapa.png     # 3 quadros seguidos, do mesmo trecho, enquanto a cena rola
```

```
quadros seguidos ─► quanto cada ponto andou ─► poucas velocidades fixas?      ─► camadas planas (2D)
                                            └► cresce em linha para baixo?    ─► chão de verdade, e onde zeraria é o horizonte
```

| `state` | O que é | O que fazer |
|---|---|---|
| `flat_layers` | pinturas em velocidades diferentes | uma imagem por camada; fator = `speed` da camada ÷ `speed` da camada onde o personagem pisa |
| `floor_in_depth` | chão em perspectiva, câmera que corre de lado | use `horizon_y_pct_left_right`; `horizon_tilt_deg` mostra a câmera torta; o ângulo depende da lente (tabela por campo de visão) |
| `one_layer` | o fundo todo anda junto | não há paralaxe neste trecho |
| `mixed_depth` | muitas velocidades sem degraus | cena 3D ou câmera que também gira: olhe o mapa, não a lista |
| `zoom_or_forward`, `mostly_still`, `still` | zoom, câmera que avança, ou só personagens se mexendo | escolha outro trecho |

- Ligue com o resto: `--layers` diz **quantas** camadas e a que velocidade; `--find` e as marcas dizem o ângulo **dentro** de cada uma.
- Camada com `speed` 0 é céu, menu ou o personagem que a câmera segue: a conta não distingue.
- `distance_vs_nearest` num jogo 2D é a distância que o artista imitou, não uma medida.
- Quadros perto um do outro: a cena deve andar entre 2 px e um sexto da largura por quadro. Desenho que se repete (grade, tijolo) é recusado.
- Conferido com cenas desenhadas de resposta conhecida e num trailer de jogo (separou menu de mapa). **Nenhum jogo com paralaxe de gabarito conhecido foi testado ainda.**
