# Perfis de estilo: critério invertido, não relaxado

Origem: testes de Nyck no projeto Carrinho vs IA e a dissertação "Medir o pixel sem trair o estilo". A ideia central: usar régua de foto e "perdoar"
o resto esconde defeitos. Cada estilo tem o próprio jeito de estar errado.

| Estilo | Não é defeito | Defeito de verdade | Instrumento |
|---|---|---|---|
| `pixel_art` | poucas cores, borda dura, área chapada | pixels de tamanhos diferentes, escala quebrada, borrão | `scene_tools.py pixels` |
| | | emenda no ladrilho | `--texture` |
| | | silhueta que some no fundo | `--regions` (contraste figura e fundo) |
| `low_poly` | face plana, pouca textura | faixa em céu ou névoa | `color.banding_staircase_*` |
| | | figura e chão no mesmo valor de cinza | `--regions`, mapa `value_study` |
| | | luz estourada num canal | `PHO-BLOWN` |
| | | chamadas de desenho e triângulos demais | `scene_tools.py lod`, `budget`; o número vem do motor |
| `cel_npr` | 2 ou 3 tons de luz, contorno escuro | número de tons muda entre objetos | sem instrumento: olhar |
| | | contorno que treme ou engrossa no movimento | sem instrumento: olhar quadro a quadro |
| | | brilho realista perdido no meio do desenho | sem instrumento: olhar |

## Três regras

1. **Declare o estilo** com `--style`. Sem isso, o alerta vale como pergunta.
2. **Separe céu, água, HUD e foco** antes de ler média: `--ignore-sky` na paleta, `--exclude-rect` e `--regions` no resto. Média de tela com 60% de
   céu descreve o céu.
3. **Instrumento e olho.** A ferramenta não vê casa sem janela, mancha oval no lago, listra na textura nem botão em cima do texto. Abra a
   imagem inteira e procure. Nenhum alerta não quer dizer nenhum defeito.

## Pixel art: ler `pixels`

| `state` | Significa | Próximo passo |
|---|---|---|
| `one_grid` | uma grade só, escala inteira | nada a corrigir aqui |
| `mixed_sizes` | áreas com outro tamanho ou fora da grade | olhe as áreas listadas; HUD liso também cai aqui |
| `no_whole_number_grid` | tamanho nativo, escala quebrada, filtro ou não é pixel art | confira a escala da janela e o filtro da textura |

Precisa de captura PNG no tamanho original. Testado em imagens sintéticas; não validado em jogos.
