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
                                        JSON "sequence" + 5 mapas PNG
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
| `duplicates` | quadro sem bloco compacto nem linha reta de 24 pixels mudados em relação ao anterior | prova de quadro descartado: cena parada dá o mesmo |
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

## Varredura do vídeo inteiro (`--scan`)

Antes de escolher um trecho. Lê o arquivo todo com 240 px de largura e diz **onde olhar**, sem julgar o que há lá.

```
vídeo inteiro ─► --scan ─► trecho de câmera parada ─► --panel / --regions (usa o --video-start sugerido)
```

```bash
python3 scripts/analyze_visual_inference.py --video jogo.mp4 --scan --out-dir varredura
```

| Saída | O que é |
|---|---|
| resumo no terminal | cortes, trechos parados (o mais longo de cada enquadramento), tela escura, imagem parada, pulsos, repetições |
| `*_varredura.svg` | brilho médio no tempo, com as marcas |
| `*_varredura_trechos.png` | um quadro por trecho parado (até 48), com o número do resumo |
| `*_varredura.json` | todos os trechos, instantes e correlações |

- **Mesmo enquadramento** é correlação das bordas (0,55 ou mais): serve para achar o mesmo lugar com outra luz. Confira na folha.
- Menu e tela de texto também são "câmera parada". A folha mostra quais são.
- Movimento de câmera muito lento, defeito pequeno ou piscada de uma região podem passar.
- Lê no máximo 36000 quadros por vez (20 min a 30 fps); continue com `--video-start`.
- Sem `--out-dir` não grava nada. Testado com defeitos postos em instantes conhecidos; não validado por uso.

## Painel lado a lado (`--panel`)

```bash
python3 scripts/analyze_visual_inference.py --video jogo.mp4 --panel all --out-dir painel
python3 scripts/analyze_visual_inference.py --video jogo.mp4 --panel light_flow,binary_entropy --video-start 30 --out-dir painel
```

Para cada mapa saem um vídeo (original à esquerda, mapa à direita), uma folha `*_quadros.png` com quatro
quadros e um `*_painel.json` com o número de cada quadro. O modelo não assiste vídeo: ele lê a folha e os
números; o vídeo é para a pessoa.

| Nome | O que o lado direito mostra | Escala, fixa no clipe inteiro |
|---|---|---|
| `light_flow` | brilho em cores falsas (não é temperatura) | 0 a 255 |
| `binary_entropy` | preto e branco | um corte só (Otsu do histograma de toda a janela) |
| `sharpness` | força local das bordas | 0 a 0,25 de degrau de brilho |
| `keypoints` | pontos de interesse (Harris) | limiares fixos |
| `heatmap` | densidade de detalhe por célula (`--grid`) | as oito faixas da imagem parada, sobre o quadro em cinza |
| `edges` | bordas finas | limiares padrão |
| `clipping` | preto abaixo de 8 em azul, branco a partir de 248 em vermelho | fixa |

A janela segue `--video-start` e `--video-max-frames` (240 por padrão) e `--video-width` (640). Sem som e em
cadência constante: uma travada de vídeo de taxa variável não aparece no tempo do painel. O painel mostra
onde uma medida muda; não diz a causa nem se é defeito.

**Gráfico por região:** `--regions regioes.json` junto de `--panel` desenha as regiões no original e, embaixo, o
brilho médio de cada uma ao longo da janela. Até 6 regiões, no formato de sempre, com `from_s` e `to_s`
(segundos do vídeo) para dizer quando cada uma vale:

```json
{"regions": [{"name": "chao", "rect": [60, 60, 20, 15], "from_s": 102, "to_s": 110}]}
```

As regiões são fixas na tela: a VIA não sabe o que há dentro nem segue um objeto. Ela avisa quando há corte
provável ou quando a imagem se desloca dentro do tempo de uma região. O arquivo sai convertido e marcado como BT.709, para que o
player não precise adivinhar as cores do mapa. Medido numa VM Linux de 2 núcleos, 240 quadros de um
trailer a 640 px, sete mapas: 35 s e 135 MB de pico no maior processo.

## Comparar dois trechos (`--compare-start`, `--compare-video`)

```
trecho 1 (--video-start) ──┐                      ┌──> vídeo 2x2: originais em cima, mapas embaixo
                           ├─ mesma escala e corte ┼──> gráfico das regiões: cheia = 1, tracejada = 2
trecho 2 (--compare-*) ────┘                      └──> JSON: brilho, cor média e vermelho ÷ azul por região
```

```bash
# o mesmo lugar em dois momentos do mesmo vídeo (a varredura sugere o comando quando acha um par)
python3 scripts/analyze_visual_inference.py --video jogo.mp4 --panel light_flow --video-start 104 --compare-start 114 --video-max-frames 70 --regions r.json --out-dir ab
# duas capturas (antes e depois de um ajuste)
python3 scripts/analyze_visual_inference.py --video antes.mp4 --panel light_flow --compare-video depois.mp4 --out-dir ab
```

Os quadros são pareados pelo tempo desde o começo de cada trecho, não pelo que mostram. O mesmo retângulo vale
nos dois lados; `"rect_2": [x, y, largura, altura]` dá outro lugar no trecho 2. `from_s` e `to_s` são recusados.
Proporções de tela diferentes são recusadas e enquadramentos que não parecem iguais são avisados. A diferença
medida não diz por que mudou: luz, hora do jogo, compressão e captura mexem no mesmo número.

## Antes de concluir

| Hipótese | Evidência ainda necessária |
|---|---|
| Flicker de iluminação/shader | ver `evidence_frames`; repetir com câmera parada e captura sem perdas |
| Shimmering de borda | recorte nativo ampliado; `outliers_on_edges_pct` alto só sugere |
| Ghosting | candidato em `ghosting` e `ghost_map`; repetir sem anti-aliasing temporal ou upscaling |
| Stutter | log de frametime (`--fps-csv`); o vídeo mostra a cadência da gravação |
| Compressão como causa | repetir com bitrate maior ou sem perdas |

## Alinhar o vídeo com o log (`--sync-mark`)

```
marca (segundo do vídeo : segundo do log) ──> desvio (e ritmo, com duas marcas) ──> margem de erro
                                                      │ --sync-refine (opcional)
                                                      v
cada quadro longo do log ──> janela no vídeo ──> quadros repetidos ali? ──> supports | contradicts | missing
```

| Regra | Motivo |
|---|---|
| Sem marca não há sincronia | o alinhamento nunca é inventado |
| Duas marcas só medem o ritmo se estiverem longe o bastante; ritmo fora de 0,98–1,02 é recusado | marca errada não vira "deriva" |
| Os engasgos não votam no ajuste fino | senão o alinhamento seria feito com o que depois "confirma" |
| Sequência repetida de `n` quadros exigida: `floor(duração/T − 0,05) − 1`, com `T` = intervalo da gravação | é o mínimo que a gravação tem de mostrar |

`missing` quando: o quadro longo é curto demais para a gravação; a imagem ficou parada muito mais (cena parada,
menu); achar uma sequência assim por acaso tem mais de 20% de chance; a sequência achada é menor que a esperada
(um quadro mal lido faz isso); houve quadros gerados. `holds_without_long_frame` lista o caminho inverso.

Os quadros repetidos são procurados em todo o trecho do log (até 36.000 quadros), pela mesma regra da análise completa;
a medida é `seq:repeat_scan.count`. Referência: 3 minutos em 1080p60 levaram 48 s em duas CPUs.

Medido em simulação (400 jogos sorteados, gravação a 60 FPS, 1% dos quadros lidos errado, **sem log real**):

| Situação | supports | contradicts | missing |
|---|---|---|---|
| engasgo na tela, alinhado | 91,2% | 0,2% | 8,6% |
| engasgo que não apareceu na tela | 0,5% | 96,2% | 3,2% |
| marca errada em 2 s | 6,1% | 90,9% | 3,0% |

Uma confirmação isolada não prova o alinhamento: olhe o conjunto. O ajuste fino foi recusado em 31% de 150
sorteios e, nos usados, o erro ficou sempre dentro da margem declarada.

## Áreas ignoradas (`--exclude-rect`)

`--exclude-rect x,y,w,h` (em %, repetível) vale para `--motion`, `--scan`, `--av-sync` e `--frames`. Use em HUD,
contador de FPS, legenda ou partículas que não são o assunto.

- A área fica congelada como no **primeiro quadro**: nada que mude ali conta como movimento, outlier, clarão ou evento.
- As porcentagens continuam sobre a imagem inteira. A área parada puxa as médias para baixo.
- Os mapas mostram a área parada, não o que o vídeo tinha ali.
- Não vale para `--panel` (use `--regions`) nem para as medidas em nits (`--check-hdr`).
- Não use para esconder um defeito: diga sempre o que ficou de fora.

## Triagem de clarões (`flashes`)

Sai em `--motion` e `--scan`. Segue o critério do [WCAG 2.3.1](https://www.w3.org/WAI/WCAG22/Understanding/three-flashes-or-below-threshold.html):
mais de 3 clarões (ida e volta de luminância relativa) ou de clarões de vermelho saturado em 1 s, numa área grande.
Clarão de vermelho: um dos dois estados tem R/(R+G+B) ≥ 0,8 e a cor muda mais de 0,2 no diagrama CIE 1976 u'v'
(definição de trabalho atual do WCAG). Vermelho vivo que só escurece não conta como clarão de vermelho; se a
luminância variar o bastante, conta como clarão comum. Preto é tratado como neutro: escolha da VIA, a norma não diz.
Aqui "área grande" é 25% de uma janela de 1/3 × 1/3 do quadro, um equivalente aproximado.

| `status` | Significa |
|---|---|
| `exceeds_three_per_second` | avise a pessoa **antes** de mostrar o trecho; `intervals_s` diz onde |
| `within_three_per_second` | esta triagem não achou; não garante que seja seguro |
| `not_measured` | sem tempo por quadro |

É triagem, não certificação nem orientação médica. Não mede tamanho da tela, distância, padrões de listras nem
sensibilidade da pessoa. Cortes rápidos entre cenas claras e escuras também contam, porque a tela pisca de fato.

## Referências da AMD (para consulta)

Consulte quando a dúvida for sobre upscaling temporal, ghosting, desoclusão ou ritmo de entrega de quadros.

| Assunto | Documentação |
|---|---|
| Repositório do SDK (AMD FSR SDK) | [FidelityFX-SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK) |
| Upscaler temporal: histórico, desoclusão, máscaras reativas | [super-resolution-upscaler](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/super-resolution-upscaler/) |
| Geração de quadros e ritmo por média móvel | [frame-interpolation-swap-chain](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/frame-interpolation-swap-chain/) |
| Licença do SDK | [license.md](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/blob/main/docs/license.md) |

- A VIA **não roda, não inclui e não copia** código do SDK. Ela usa só ideias descritas na documentação, com
  implementação própria. A licença é mista (parte permissiva, parte só em binário): leia antes de copiar qualquer coisa.
- Essas páginas descrevem como a técnica da AMD funciona. Elas não provam que o jogo analisado usa FSR, nem a causa
  de um defeito medido no vídeo.
- Os links apontam para a versão atual e podem mudar. Sem rede, diga que não consultou.

## Ritmo de quadros (log de FPS)

`stutter_count` acha picos isolados. O ritmo compara cada quadro com o vizinho, contra a média móvel dos 10 quadros
anteriores, e acha a alternância curto/longo (ex.: 8,3 e 25 ms) que a média e o pico não mostram.

| Campo | O que é |
|---|---|
| `frame_delta_p95_ms`, `frame_delta_p99_ms` | diferença entre quadros vizinhos (percentis 95 e 99) |
| `uneven_pacing_pct` | % dos quadros que diferem do vizinho por mais de 25% do ritmo recente (mínimo 2 ms) |

Os limiares (10 quadros, 25%, 2 ms; alerta `FPS-UNEVEN-PACING` a partir de 10% e p95 de 4 ms) são escolhas da VIA,
testadas em logs sintéticos, sem calibração com pessoas.

## Som

`--av-sync` ou `--audio` junto do vídeo: ver [audio_analysis.md](audio_analysis.md).

## Limites

- Só luminância: mudança de cor com o mesmo brilho não aparece.
- Rastejamento de borda de ~1 px cabe na tolerância 3×3 e não é contado.
- Objetos menores que ~32 px não são compensados e podem contar como outliers.
- Cortes, fades e dissoluções são achados por heurística.
- Quadro repetido, na largura de análise: borda fina que se move menos de 24 px de altura (ou largura) e sem parte compacta ainda conta como repetido. Vídeo muito comprimido (x264 CRF 28 ou pior) faz o inverso: parte dos quadros repetidos conta como novos.
- HDR (PQ/HLG): esta análise usa valores codificados, que não são nits. Para nits, `--check-hdr` ([hdr_video.md](hdr_video.md)).
- Quadros misturados: vídeo acelerado, editado ou convertido de taxa mostra o objeto inteiro em dobro, com peso perto de 0,5. Num
  vídeo de Final Fantasy IX acelerado pelo autor, 86 a 139 de cada 240 quadros deram candidato a rastro por isso. Pergunte a origem
  do vídeo antes de falar em ghosting do jogo.
- Janela parada: se 90% dos quadros se repetem, há um aviso. Escolha outro trecho com `--video-start`.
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
