# Inspeção da entrada, estrutura, regiões e histórico

```
imagem ──→ integrity  ──→ sinais sobre o ARQUIVO (o que limita as outras medidas)
       └─→ structure  ──→ ruído, complexidade, tipos de borda
       └─→ --propose-regions ──→ você renomeia ──→ --regions ──→ medidas por região
```

## `integrity` (opcional)

| Campo | O que mede | Não significa |
|---|---|---|
| `resampled` | marca periódica de interpolação ou de pixels duplicados | qual upscaler ou filtro foi usado |
| `levels_used_pct` | parcela dos tons usados entre o menor e o maior | que houve posterização intencional |
| `overlay_count` | marcas claras e nítidas perto das bordas, com caixas sugeridas para `--exclude-rect` | que a caixa é mesmo um overlay |
| `hard_step_pct` | parcela das bordas inclinadas com degrau duro | que o anti-aliasing está desligado |

## `structure` (opcional)

Ruído por bloco (mapa `noise_map`), entropia de gradiente (`complexity_map`) e bordas separadas em
contorno, textura e trechos isolados (`edge_types`), além de lacunas em linhas longas. São regras
geométricas: não distinguem intenção artística nem objetos.

## Teste feito

9 fotos de licença livre com defeito inserido:

| Defeito | Detectado | Alarme no original |
|---|---|---|
| ampliado 1,5x | 8/9 | 0/9 |
| ampliado 1,25x | 8/9 | 0/9 |
| pixels duplicados 2x | 9/9 | 0/9 |
| poucos tons | 9/9 | 0/9 |

Uma ampliação suave de 2x não é detectada. JPEG forte gerou 1 alarme falso de redimensionamento em 9.
Em 14 capturas de jogo do autor (telas de vídeo), 10 a 11 foram marcadas como redimensionadas; é
plausível, mas não há como confirmar.

## Regiões e histórico

- `--propose-regions DIR` agrupa cores e grava as maiores áreas conectadas como máscaras. Não reconhece
  objetos; serve de ponto de partida.
- `located_in_candidate` (A/B com `--regions`): procura o conteúdo da região na imagem B por correlação,
  até 12% de deslocamento. Não acompanha rotação nem escala. Conteúdo liso não é localizado.
- `--multiscene-history h.json`: acrescenta os números da rodada (até 200) e mostra a diferença para a
  anterior. Avisa quando o `--style` mudou.
- Metas multicena aceitam `regions.<nome ou entidade>.<métrica>`.
