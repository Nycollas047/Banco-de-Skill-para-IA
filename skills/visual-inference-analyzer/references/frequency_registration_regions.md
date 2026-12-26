# Frequência, alinhamento e regiões (VIA 4, etapa 3)

## Como as peças se ligam

```
A ──────────────┬──────────────────────────────► referência
                │
B ─► --register ─► estima escala, rotação e deslocamento ─► transforma B ─► recorta a área comum
                │            (se não bater, nada é transformado)                    │
                │                                                                   ▼
                └──────────────► verdict de comparabilidade ◄──────────── MAE/SSIM, bordas, espectro, regiões
```

O alinhamento não torna duas imagens comparáveis por decreto: depois de transformar, o par ainda passa
pelo mesmo verdict. As métricas de cada imagem sozinha (nitidez, cor etc.) usam os pixels originais.

| Arquivo | Papel |
|---|---|
| `analyzers/frequency.py` | espectro, bandas, padrões periódicos |
| `analyzers/registration.py` | transformação de similaridade |
| `analyzers/semantic_roi.py` | regiões anotadas |
| `pipeline/pairs.py` | B visto a partir de A (transformação, deslocamento, verdict) |

## Frequência — `--analyzers all,frequency`

| Campo | Leitura |
|---|---|
| `band_share_pct` | % da variação em baixa (< 0,1 ciclo/px), média e alta (≥ 0,25) |
| `rolloff_95_cpp` | frequência que contém 95% da energia |
| `spectral_slope` | quanto a potência cai com a frequência; mais negativo = menos detalhe fino |
| `periodic_candidates` | padrões repetitivos: período em px, direção das listras, % da energia |
| `high_share_grid_pct` | proporção de alta frequência por célula |
| `band_power_ratio` | potência de B ÷ A por banda |

Alta frequência é detalhe, ruído, aliasing, dithering ou compressão: o número não diz qual.
Janelas regulares de um prédio também são um "padrão periódico" verdadeiro.

Mapas: `spectrum`, `radial_spectrum`, `frequency_grid`.

## Alinhamento — `--register similarity`

- Corrige escala (0,70 a 1,40), rotação (±30°) e translação. Não corrige perspectiva, lente nem objetos que se movem.
- Saída em `registration`: `scale` (> 1 = conteúdo maior em B), `rotation_deg` (positivo = horário na tela),
  `shift_xy`, `ncc` (qualidade do casamento, não é probabilidade), `compared_area_pct`, `reason` quando falha.
- Mapa `registration`: quadriculado de A e B alinhado; degraus ou linhas duplas indicam erro.
- Não use junto com `--auto-align` (só translação).

**Atenção ao ler o A/B alinhado**
- `--register homography` acrescenta perspectiva pequena quando justificada ([color_tone_goals.md](color_tone_goals.md)).
- Reamostrar B remove um pouco de detalhe fino. PSNR, SSIM, bordas mantidas e principalmente a razão de
  alta frequência ficam piores do que o conteúdo justifica. Em um teste sintético com zoom de 1,1×, a razão
  de alta frequência deu 0,4 sem perda intencional de detalhe.
- A área comum precisa ter pelo menos 192×144 px; abaixo disso o verdict é `insufficient_data`.

## Regiões — `--regions regioes.json`

```json
{"regions": [
  {"name": "player", "entity": "player", "polygon": [[40,30],[55,30],[55,80],[40,80]]},
  {"name": "ceu",    "rect": [0,0,100,20]},
  {"name": "folha",  "mask": "folha.png"},
  {"name": "hud",    "role": "exclude", "rect": [85,0,15,10]}
]}
```

Coordenadas em % da imagem analisada (depois de `--crop`/`--auto-trim-bars`). Máscara: PNG na mesma pasta
do JSON, branco = região, mesma proporção da imagem. `role: exclude` tira a área de todas as análises que
respeitam `--exclude-rect`. Até 32 regiões. A VIA não reconhece objetos: mede o que você marcou.

| Campo | Leitura |
|---|---|
| `surround.luma_delta`, `surround.color_delta_e76` | diferença para uma faixa ao redor (figura/fundo) |
| `boundary_step_median`, `weak_boundary_pct` | degrau de luma no contorno; "fraco" = abaixo de 0,05 (limiar heurístico) |
| `change_vs_ref` | mudança dentro da região; MAE só quando o par é comparável por pixel |

Com alinhamento, B é medido nas coordenadas de A, só onde há pixels. Sem ele, a mesma posição de tela vale
para as duas imagens: se a câmera se moveu, a região pode cair em outro objeto.

## Custo medido

VM Linux de 2 núcleos, mediana de 3 execuções (2026-12-25), memória = pico extra:

| | 1280x720 | 1920x1080 | 3840x2160 |
|---|---|---|---|
| frequência | 0,05 s / 33 MB | 0,10 s / 75 MB | 0,42 s / 299 MB |
| estimar alinhamento | 0,31 s / 28 MB | 0,50 s / 60 MB | 2,1 s / 235 MB |
| transformar B | 0,26 s / 61 MB | 0,65 s / 103 MB | 2,7 s / 271 MB |
| uma região (1/16 da tela) | 0,10 s / 65 MB | 0,28 s / 146 MB | 1,3 s / 582 MB |

A largura de análise padrão é 1280. Validado só com imagens e transformações sintéticas.
