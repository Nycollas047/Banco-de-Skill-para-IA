# Direção de arte (`--suggest`, analisador `look`)

Experimental. Mede como a imagem está montada, levanta hipóteses de clima e oferece recursos visuais. Não
reconhece objetos, não sabe a intenção do estúdio e não diz qual versão é melhor.

## Como as partes se encaixam

```
imagem(ns) → look (medidas) → traços → clima possível ─┐
           → look_change (A→B em camadas) ─────────────┼→ sugestões → o dev escolhe
--mood, --subject (o que você declara) ────────────────┘
```

| Arquivo | Faz |
|---|---|
| `analyzers/look.py` | medidas e camadas; nenhum julgamento |
| `art_direction.py` | traços, clima e catálogo de sugestões |
| `pipeline/suggest.py` | texto, JSON e `suggestions.md` |
| `visualization/look_maps.py` | `value_study` e `look_layers` |

## Medidas principais

Feitas numa cópia com lado maior de até 512 px. "Stop" é razão log2 de luminância dos pixels, não luz da cena.

| Medida | Significa | Não significa |
|---|---|---|
| `look.key` | brilho típico | exposição certa ou errada |
| `look.black_floor` | quão fechados estão os 5% mais escuros | detalhe perdido |
| `look.light_range_stops` | distância entre áreas claras e escuras | proporção de luzes do jogo |
| `look.tone_split_b` | claros mais quentes (+) ou frios (−) que escuros | cor das lâmpadas |
| `look.contrast_fine/medium/broad` | variação em três tamanhos, dividida pelo brilho médio | qualidade da textura |
| `look.focus_x_pct`, `focus_y_pct` | lugar de maior contraste | onde as pessoas olham |
| `look_change.grade_share_pct` | parte da mudança que uma correção de cor reproduz | que ela serve em outra cena |
| `look_change.grade_saturation` | saturação ajustada junto com as curvas; vai para o LUT | valor do controle usado no jogo |
| `look_change.light_share_pct` | teto da luz suave por área, lida da própria B | o que uma luz colocada à mão alcança |
| `look_change.remaining_share_pct` | o que sobra, com compressão e movimento | "a parte feita por IA" |

As partes vêm da redução da diferença média de cor (CIE76), nesta ordem: cor, depois luz. A cor é ajustada em
metade dos blocos e avaliada na outra metade.

O ajuste de cor é uma curva por canal mais uma saturação. A saturação só entra quando tira 25% ou mais do erro que
as curvas deixam; senão fica em 1, porque câmera deslocada ou luz nova puxam o ajuste para o cinza. Giro de matiz
não é modelado e aparece em "o que sobra".

## Quando A e B não são comparados

- `not_matched`: sempre recusado, mesmo com `--same-camera`.
- `not_pixel_comparable`: só com `--same-camera`, para quando apenas a luz mudou.
- Mudança média abaixo de 2,5 (CIE76): mostrada, mas não gera sugestões. Dois quadros comprimidos da mesma
  versão já diferiam de 1,3 a 1,7.

## Tipos de sugestão

| `basis` | Base |
|---|---|
| `difference` | B mexeu nisso |
| `measured` | fora do que 14 capturas de jogos mostraram, ou o personagem indicado se mistura ao entorno |
| `option` | ideia. A imagem não diz que falta |

Toda sugestão traz motivo, como fazer, comportamento esperado, como conferir e cuidado. Animação é sempre
`option`: um quadro parado não mostra movimento. O custo em FPS não é estimado.

## Com o que foi calibrado

**Três pares reais** (um Short de Dark Souls III com e sem DLSS 5 por mod, H.264, quadros vizinhos à troca,
rótulo excluído; vídeo de terceiros, fora do repositório):

| Cena | Diferença inicial | Com cor | Com cor e luz por área (teto) | Sobra |
|---|---|---|---|---|
| fogueira, de costas | 4,5 | 3,9 | 3,0 | 67% |
| fogueira, de frente | 3,7 | 3,4 | 2,7 | 72% |
| neve | 15,1 | 9,3 | 6,9 | 46% |

- Nos três, o terço escuro quase não mudou de brilho, o terço claro escureceu e a área central de baixo escureceu
  mais que a média. São três cenas de um jogo e de um mod: não descrevem o DLSS 5 em geral.
- **A correção de cor não passa de uma cena para outra.** A da neve piorou as duas da fogueira (4,5→5,2 e
  3,7→4,6).
- **Menor erro não foi a melhor imagem.** Uma transformação quadrática tinha erro um pouco menor (8,1 contra 9,3
  na neve), mas apagava o contraste e escurecia o branco. A curva por distribuição foi escolhida olhando o
  resultado.
- Um quarto par, de outro instante, serviu de armadilha e foi recusado.

**14 capturas de jogos**, sem HUD, lidas por um modelo de IA antes de existir a medição. Os limites foram então
ajustados nas mesmas imagens, e por isso os acertos abaixo são otimistas: brilho 14/14, saturação 14/14,
temperatura 12/14, contraste de luz 11/14, clima em primeiro lugar 10/14.

## Falta

Avaliação por pessoas, outros jogos e estilos, imagens separadas para testar o clima, e um caso em que um dev
aplique as sugestões na engine e meça o resultado.
