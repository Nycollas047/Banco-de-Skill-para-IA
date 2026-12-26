# Desempenho medido (etapa 6, 2026-12-26)

```bash
python3 benchmarks/run_benchmarks.py [--groups images,media] [--sizes 720p,4k] [--repeats 3]
```

Uma máquina virtual Linux, 2 núcleos (Intel Xeon), 7,8 GB de RAM. Entradas sintéticas com semente fixa.
Mediana de 3 execuções. Tempo de parede / pico de memória do processo Python (FFmpeg e ffprobe são
processos separados e não entram). Outra máquina e material real dão outros números.

## Imagens — Largura de análise 1280 (padrão)

| Caso | 720p | 1080p | 1440p | 4K |
|---|---|---|---|---|
| padrão (todos) | 0.87 s / 164 MB | 0.94 s / 181 MB | 0.97 s / 189 MB | 1.13 s / 207 MB |
| nitidez | 0.69 s / 161 MB | 0.79 s / 180 MB | 0.76 s / 189 MB | 0.92 s / 206 MB |
| fotometria | 0.19 s / 70 MB | 0.23 s / 107 MB | 0.29 s / 136 MB | 0.43 s / 188 MB |
| espacial | 0.27 s / 101 MB | 0.31 s / 110 MB | 0.36 s / 136 MB | 0.51 s / 188 MB |
| cor | 0.28 s / 78 MB | 0.32 s / 100 MB | 0.38 s / 137 MB | 0.50 s / 188 MB |
| ROI | 0.20 s / 86 MB | 0.24 s / 100 MB | 0.29 s / 136 MB | 0.43 s / 188 MB |
| bordas | 0.27 s / 87 MB | 0.31 s / 100 MB | 0.36 s / 137 MB | 0.50 s / 188 MB |
| frequência | 0.22 s / 88 MB | 0.26 s / 108 MB | 0.32 s / 137 MB | 0.45 s / 189 MB |
| A/B padrão | 1.79 s / 172 MB | 1.80 s / 187 MB | 1.94 s / 197 MB | 2.19 s / 216 MB |
| A/B + bordas, frequência, alinhamento | 3.00 s / 174 MB | 3.11 s / 192 MB | 3.11 s / 200 MB | 3.38 s / 218 MB |
| o mesmo + verificação | 2.35 s / 177 MB | 2.48 s / 191 MB | 2.66 s / 200 MB | 2.89 s / 218 MB |

## Imagens — Resolução nativa (`--analysis-width 0`)

| Caso | 720p | 1080p | 1440p | 4K |
|---|---|---|---|---|
| padrão (todos) | 0.93 s / 164 MB | 1.90 s / 316 MB | 3.09 s / 527 MB | 8.06 s / 1124 MB |
| nitidez | 0.68 s / 161 MB | 1.37 s / 311 MB | 2.43 s / 527 MB | 5.82 s / 1124 MB |
| fotometria | 0.19 s / 71 MB | 0.26 s / 108 MB | 0.34 s / 139 MB | 0.67 s / 235 MB |
| espacial | 0.27 s / 101 MB | 0.45 s / 176 MB | 0.67 s / 279 MB | 1.41 s / 565 MB |
| cor | 0.28 s / 78 MB | 0.40 s / 101 MB | 0.60 s / 140 MB | 1.08 s / 204 MB |
| ROI | 0.20 s / 86 MB | 0.28 s / 140 MB | 0.37 s / 219 MB | 0.68 s / 439 MB |
| bordas | 0.27 s / 87 MB | 0.42 s / 144 MB | 0.61 s / 223 MB | 1.19 s / 470 MB |
| frequência | 0.23 s / 88 MB | 0.31 s / 145 MB | 0.45 s / 238 MB | 0.82 s / 470 MB |
| A/B padrão | 1.76 s / 172 MB | 3.63 s / 331 MB | 6.65 s / 557 MB | 16.07 s / 1188 MB |
| A/B + bordas, frequência, alinhamento | 2.97 s / 174 MB | 6.19 s / 335 MB | 10.84 s / 562 MB | 26.89 s / 1207 MB |
| o mesmo + verificação | 2.23 s / 177 MB | 5.05 s / 334 MB | 9.67 s / 562 MB | 23.41 s / 1199 MB |

## Vídeo, sequências e áudio

| Entrada | Caso | Tempo / memória |
|---|---|---|
| 720px60 | quadros PNG com `--motion` | 9.17 s / 91 MB |
| 1080px60 | quadros PNG com `--motion` | 11.09 s / 102 MB |
| 60s | áudio WAV | 0.39 s / 70 MB |
| 600s | áudio WAV | 2.82 s / 72 MB |
| 60s | dois áudios comparados | 0.70 s / 85 MB |
| 720px120 | vídeo H.264 | 11.86 s / 87 MB |
| 720px120 | vídeo com `--av-sync` | 12.07 s / 87 MB |
| 1080px120 | vídeo H.264 | 11.57 s / 87 MB |
| 1080px120 | vídeo com `--av-sync` | 11.69 s / 87 MB |
| 4Kx120 | vídeo H.264 | 11.51 s / 87 MB |
| 4Kx120 | vídeo com `--av-sync` | 11.54 s / 88 MB |

`720px60` = 60 quadros em 720p; `120` no vídeo = janela de 120 quadros. A análise temporal reduz para
640 px de largura por padrão, por isso 720p, 1080p e 4K custam parecido.

## Comparação com a 3.0.0 (mesma máquina, 1080p)

| Caso | Largura | 3.0.0 | V4 |
|---|---|---|---|
| padrão | 1280 | 0.98 s / 180 MB | 0.94 s / 181 MB |
| padrão | nativa | 1.90 s / 319 MB | 1.90 s / 316 MB |
| A/B padrão | 1280 | 1.74 s / 189 MB | 1.80 s / 187 MB |
| A/B padrão | nativa | 3.66 s / 336 MB | 3.63 s / 331 MB |

Não apareceu regressão nesses casos. É uma única rodada de cada versão, sem medida de variação: diferenças de poucos por cento são ruído. Em 4K nativo a nitidez continua dominando (cerca de 1,1 GB); em máquina que
também está rodando um jogo, use a largura padrão.

## Análises novas (A/B, uma medição cada, mesma máquina Linux de 2 núcleos)

Imagens sintéticas; B é A com desfoque. Tempo total do processo e pico de memória.

| Pedido | 1080p, largura 1280 | 4K nativo |
|---|---|---|
| padrão | 1,1 s / 133 MB | 8,0 s / 639 MB |
| + tone | 1,2 s / 133 MB | 8,5 s / 640 MB |
| + chroma | 1,3 s / 137 MB | 9,6 s / 668 MB |
| + ssim | 1,3 s / 137 MB | 10,1 s / 791 MB |
| `--register homography` | 1,6 s / 138 MB | 11,4 s / 720 MB |

## Custo por analisador (1080p, largura padrão, mediana de 3, mesma máquina)

Acréscimo sobre uma análise só com `color` (0,41 s / 105 MB; par A/B 0,62 s).

| Analisador | Tempo | Memória |
|---|---|---|
| `spatial` | +0,12 s | +7 MB |
| `sharpness` | +0,55 s | +60 MB |
| `photometric`, `roi`, `tone`, `frequency` | até +0,04 s | até +1 MB |
| `edge` | +0,09 s | 0 MB |
| `chroma` | +0,11 s | +2 MB |
| `integrity` | +0,10 s | +20 MB |
| `structure` | +0,32 s | +10 MB |
| `fidelity` (par) | +0,24 s | +27 MB |
| `ssim` (par) | +0,38 s | +28 MB |

Vídeo de 89 quadros 720p (largura 640): 11,2 s / 88 MB antes do teste de rastro, 14,6 s / 104 MB depois
(cerca de 30% mais lento). Áudio de 10 minutos estéreo com pico real: 3,8 s / 76 MB.
