# Bordas e mapas de cor (VIA 4, etapa 2)

## Como as peças se ligam

```
luma ──► suaviza (sigma 1) ─► gradiente ─► só o topo de cada borda ─► 2 limiares ─► bordas finas
  │                                                                                    │
  │                                                        densidade, direção, largura ┤
  │                                                                                    │
  └─ (A/B) verdict de comparabilidade + deslocamento ─► casa bordas de A e B (±1 px) ──┘
                                                          mantidas / só em A / só em B
```

| Arquivo | Papel |
|---|---|
| `analyzers/edge.py` | algoritmo e números |
| `pipeline/steps.py` (`run_edge`) | liga ao fluxo e ao A/B |
| `visualization/colormaps.py` | número → cor |
| `visualization/maps.py` | PNG com título, escala, faixa, unidade e resolução |

## Uso

A análise de bordas é opcional: peça `edge`. Sem isso a saída continua como antes.

```bash
python3 scripts/analyze_visual_inference.py a.png b.png \
  --analyzers all,edge --auto-align \
  --maps edges,edge_diff,edge_orientation,edge_density,edge_magnitude,luminance --out-dir out
```

| Opção | Padrão | Observação |
|---|---|---|
| `--edge-operator` | `scharr` | ou `sobel` |
| `--edge-thresholds` | `0.03,0.08` | mudança de luma (0 a 1) por pixel, fixa para julgar A e B igual |
| `--colormap` | `viridis` | `plasma`, `inferno`, `magma`, `cividis`, `gray` |

`luminance` não precisa de `edge` e entra em `--maps all`. `--colormap` não muda os mapas antigos.

## Números

| Campo em `edges` | Leitura | Cuidado |
|---|---|---|
| `edge_density_pct` | % de pixels em linha de borda | ruído, textura e texto contam |
| `edge_width_px_median` | maior = borda mais macia | heurística; depende da resolução de análise |
| `axis_aligned_pct` | % perto de horizontal ou vertical | alto em interface e arquitetura |
| `orientation_share_pct` | 8 direções da linha; `0` horizontal, `90` vertical | |
| `gradient_mean`, `gradient_p95`, `morphological_gradient_mean` | força das transições | |
| `density_grid_pct` | densidade por célula de `--grid` | `null` = célula toda excluída |
| `retained_pct` | bordas de A que continuam em B | |
| `added_pct` | bordas de B que A não tinha | |

`retained_pct` e `added_pct` ficam `null` quando o par não é comparável por pixel ou a proporção difere.

## Limites

- Uma borda é uma mudança de luminância, não um contorno de objeto.
- "Só em A" também acontece quando a borda continua lá, mas ficou macia demais para o limiar.
- Movimento de fração de pixel, ruído e compressão alteram bordas finas.
- Detecção de "descontinuidades" não foi implementada.
- Validado só com imagens sintéticas; os limiares não foram calibrados com julgamento humano.

## Custo medido

Só o analisador de bordas, VM Linux de 2 núcleos, mediana de 3 execuções (2026-12-24):

| Imagem | Tempo | Pico de memória extra |
|---|---|---|
| 1280x720 (padrão de análise) | 0,07 s | ~32 MB |
| 1920x1080 | 0,16 s | ~71 MB |
| 3840x2160 (`--analysis-width 0`) | 0,6 a 0,7 s | ~283 MB |

Os PNGs não estão incluídos nesses tempos.
