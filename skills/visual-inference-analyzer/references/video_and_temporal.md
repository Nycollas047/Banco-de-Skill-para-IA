# Vídeo e análise temporal (VIA 4, etapa 4)

Experimental. Testado com sequências sintéticas e fotos com objetos colados; não validado com gameplay real nem contra julgamento humano.

## Como as peças se ligam

```
--video arquivo ── ffprobe ──> metadados + timestamps ─┐
                └─ ffmpeg (pipe, um quadro por vez) ───┤
--frames pasta --motion (+ --timestamps csv) ──────────┤
                                                        v
                                   analyzers/motion.py (no máximo 3 quadros em memória)
                                        +-- optical_flow.py  (grade Lucas-Kanade)
                                                        |
                                        JSON "sequence" + 4 mapas PNG
```

## Uso

```bash
via=./scripts/analyze_visual_inference.py
python3 $via --video jogo.mp4 --probe-only                       # só metadados
python3 $via --video jogo.mp4 --video-start 12 --video-max-frames 180 --out-dir saida
python3 $via --frames pasta --motion --timestamps tempos.csv --out-dir saida
python3 $via --video jogo.mp4 --json-out tudo.json               # linhas quadro a quadro
```

| Opção | Padrão | Faixa |
|---|---|---|
| `--video-start` | 0 s | ≥ 0 |
| `--video-max-frames` | 240 | 3 a 3600 (vale também para `--frames --motion`). `coverage`, em `--summary` e `--report`, diz quantos quadros do total foram lidos |
| `--video-width` | 640 | 64 a 1920; nunca amplia |

`--video` precisa de `ffmpeg` e `ffprobe` no sistema. Sem eles, exporte os quadros e use `--frames --motion`.
`--frames` sem `--motion` mantém a saída antiga (modo `temporal`).

Com mais de 60 transições, o terminal mostra os 10 quadros com mais outliers; a tabela completa vai no `--json-out`.

## O que cada medida significa

| Campo | O que é | Não é |
|---|---|---|
| `duplicates` | quadro quase idêntico ao anterior | prova de quadro descartado: cena parada dá o mesmo |
| `unique_content_fps` | quadros com conteúdo novo por segundo da janela | FPS do jogo: depende da captura |
| `motion.flow_median_px` | deslocamento típico entre quadros, na largura de análise | velocidade em unidades da cena |
| `transitions[].camera_*` | ajuste global de translação, escala e rotação | pose de câmera 3D |
| `independent_motion_pct` | pontos rastreados que fogem do ajuste global (> 1 px) | contagem de objetos (paralaxe também conta) |
| `outlier_pct` | pixel fora da vizinhança 3×3 dos DOIS quadros vizinhos, após compensar o movimento | diagnóstico de flicker |
| `static_flicker_pct` | mudança que se desfaz no quadro seguinte, só com câmera parada | medida válida durante movimento |
| `luminance.periodic` | oscilação dominante do brilho médio | frequência em Hz sem timestamps uniformes |
| `luminance.periodic_cell` | idem por célula da `--grid`; só com câmera parada em ≥ 90% | — |
| `timing` | intervalos entre timestamps; `long_gaps` > 1,5 × mediana | tempo de renderização do jogo |

## Mapas (`--out-dir`)

| `--maps` | Mostra |
|---|---|
| `timeline` | % de pixels alterados, % de outliers, brilho médio, marcas de repetição |
| `temporal_outliers` | onde, na tela, os outliers se concentram |
| `flow` | setas da transição com maior movimento |
| `evidence_frames` | quadro de pico, vizinhos e máscara |

## Antes de concluir

| Hipótese | Evidência ainda necessária |
|---|---|
| Flicker de iluminação/shader | ver `evidence_frames`; repetir com câmera parada e captura sem perdas |
| Shimmering de borda | recorte nativo ampliado; `outliers_on_edges_pct` alto só sugere |
| Ghosting | candidato em `ghosting` e `ghost_map`; repetir sem anti-aliasing temporal ou upscaling |
| Stutter | log de frametime (`--fps-csv`); o vídeo mostra a cadência da gravação |
| Compressão como causa | repetir com bitrate maior ou sem perdas |

## Som

`--av-sync` ou `--audio` junto do vídeo: ver [audio_analysis.md](audio_analysis.md).

## Limites

- Só luminância: mudança de cor com o mesmo brilho não aparece.
- Rastejamento de borda de ~1 px cabe na tolerância 3×3 e não é contado.
- Objetos menores que ~32 px não são compensados e podem contar como outliers.
- Cortes, fades e dissoluções são achados por heurística.
- Área alterada menor que ~6×6 px ainda conta como quadro repetido.
- HDR (PQ/HLG): valores codificados, sem tone mapping; não são nits.
- Sem RAFT, sem fluxo denso por pixel (o campo denso é interpolado da grade).

## Custo medido (uma VM Linux na nuvem, `testsrc2` sintético)

| Fonte | Análise | Quadros | Tempo | Pico de memória |
|---|---|---|---|---|
| 720p / 1080p / 4K | 640 px | 240 | ~23–24 s | 89 / 104 / 222 MB |
| 1080p | 1920 px, com mapas | 60 | ~66 s | 437 MB |

Cerca de 0,1 s por quadro em 640 px. Segurança: só arquivos locais; playlists (HLS, concat) são recusadas.

## Cortes, alternância em bordas e gráfico de frame pacing

| Medida | Como é obtida | Limite |
|---|---|---|
| `cuts` | mais de 20% dos pixels mudam, a correlação cai abaixo de 0,5 e menos de 40% dos pontos são rastreados | heurística |
| `edge_alternation_pct` / `flat_alternation_pct` | parcela dos pixels de borda (ou lisos) que muda e volta, com câmera parada | número para investigar; partículas e compressão também alternam |
| `--fps-csv log.csv --maps frame_pacing` | gráfico com mediana, P95, P99 e limiar de stutter | mostra os tempos do log, não o que a tela exibiu |

Quadros ao lado de um corte saem das métricas de instabilidade, e a busca por oscilação periódica
é desligada quando há corte.

## Rastro, fade, dissolução e alternância compensada

| Medida | Como é obtida | Limite |
|---|---|---|
| `ghosting` | onde algo estava 1 quadro antes e saiu 3 quadros depois, o quadro atual é mistura do antigo com o fundo | só compensa translação; o objeto precisa descobrir fundo; borrão de movimento, transparência e partículas dão o mesmo sinal |
| `transitions_effects` | fade: ganho/offset do quadro anterior; dissolução: média dos vizinhos em área grande | heurísticas, 3 transições ou mais |
| `compensated_edge_alternation_pct` / `..._flat_...` | muda e volta, depois de compensar o movimento | **não identifica shimmering**: objeto em movimento, zoom e reamostragem também elevam |
| `timing.histogram_vs_median`, `missing_frames_estimated` | intervalos da gravação relativos à mediana | descreve a gravação, não o jogo |

Teste com 9 fotos e objetos sintéticos colados (não é jogo real):

| Situação | Sequências com candidato de rastro |
|---|---|
| rastro inserido (peso 0,2 / 0,35 / 0,6) | 9/9, 9/9, 8/9 |
| sem rastro | **4/18** (alarme falso) |
| borrão de movimento, sem rastro | 9/9 |

No mesmo material, um candidato de shimmering baseado na alternância disparou em muitas sequências sem
shimmer (7/9 com objeto em movimento), por isso ele não existe na saída.
