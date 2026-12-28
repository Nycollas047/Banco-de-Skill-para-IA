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

Situação: testado em 7 projeções sintéticas (tipo certo em todas) e aberto em cenas de um jogo real. Não validado com pessoas.
