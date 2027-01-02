# VIA 4.0 — Auditoria inicial (2026-12-24)

Base: VIA 3.0.0, commit 04d3a31 (clone raso da main).

## Executado
- `pytest`: 120 aprovados, 0 reprovados (53 s, uma VM Linux, NumPy 2.5.3, Pillow 13.0.0).

## Não executado
- Benchmarks, teste em máquina sem pacotes extras, capturas HDR e DICOM reais, calibração com pessoas.
- Leitura linha a linha: a auditoria foi estrutural. Continuam sem revisão detalhada spatial, photometric,
  color, hdr, radiology, multiscene, render e diagnostics.

## Estrutura
CLI (`cli.py`) -> preparo da entrada (`core.py`, `input_quality.py`) -> analisadores -> `diagnostics.py`
-> `evidence.py` (relatório) / `render.py` (PNG). Dependências de execução: NumPy e Pillow.

## Mapa de capacidades
| Capacidade V4 | Estado na 3.0.0 | Ação |
|---|---|---|
| Espacial, ROI retangular | existe (`spatial.py`) | ampliar |
| Fotométrica | existe (`photometric.py`) | ampliar mapas |
| Cor, cores únicas, paleta, banding | existe (`color.py`) | falta HSV/Lab e comparação de paletas |
| Fidelidade A/B | existe (`fidelity.py`, `comparability.py`) | manter |
| Registro | só translação | escala, rotação, homografia |
| Bordas | só primitivas (Sobel em `analyzers/__init__.py`) | módulo novo, reaproveitando-as |
| Frequência | FFT só em qualidade de entrada e alinhamento | módulo novo |
| Colormaps | tabelas soltas em `render.py` | centralizar |
| Máscaras e polígonos | só retângulos | novo |
| Temporal | experimental, pasta de quadros | vídeo, optical flow, ghosting, shimmer |
| FPS / frametime | existe (`fps.py`) | ampliar pouco |
| HDR | existe (`hdr.py`) | validar com arquivos reais |
| Media probe (vídeo) | não existe | novo, ffprobe opcional |
| Áudio e sincronização A/V | não existe | novo |
| Registry e planner | não existe (`--analyzers` manual) | novo |
| Evidências | existe (`evidence.py`) | ampliar, não recriar |
| Verificador de conclusões | parcial (comparabilidade, confiabilidade) | módulo novo sobre o que existe |

## Problemas e riscos
1. `run_cli` tem cerca de 620 linhas e orquestra quase tudo. Um registry que selecione de fato os módulos
   exige dividir essa função primeiro. Risco de regressão: gravar saídas de referência (JSON) antes.
2. `diagnostics.py` (1658 linhas) concentra regras de vários analisadores.
3. A especificação sugere arquivos que se sobrepõem a `input_quality.py` e `evidence.py`: reaproveitar.
4. Documentação defasada: o wrapper `analyze_visual_inference.py` ainda se apresenta como v2.0.
5. O pacote de referências tem quadros de terceiros e marcas. O README dele não concede redistribuição:
   não incluir no repositório público. Testes devem usar imagens sintéticas.

## Etapa 1 (fundação): feita

| Item | Estado |
|---|---|
| Contrato de capacidade (`capability-registry-schema.json`) | implementado e testado |
| Registry que seleciona e carrega (`capabilities/registry.py`) | implementado e testado |
| `run_cli` dividido (`pipeline/`) | feito; saídas iguais às da base em 59 cenários (72 PNG) |
| `--list-capabilities`, `--plan` | novos |

Testes: 132 aprovados (120 anteriores e 12 novos), também em um ambiente só com NumPy, Pillow e pytest.
A comparação diferencial prova "igual à base", não "correto":
`python evaluations/compat/compare_with_baseline.py --baseline <pasta da versão anterior>`.

Corrigido: `agents/openai.yaml` anunciava "confiança calibrada"; ela é heurística.

## Etapa 2 (bordas e mapas de cor): feita

| Item | Estado |
|---|---|
| Analisador `edge` (Sobel, Scharr, bordas finas, densidade, direção, largura) | implementado e testado (sintético) |
| Diferença de bordas A/B | implementado e testado (sintético) |
| Colormaps e mapas `luminance`, `edges`, `edge_*` | implementado; conferidos visualmente em uma cena sintética |
| Descontinuidades | não implementado |
| Validação com capturas reais ou julgamento humano | não feita |

Testes: 155 aprovados. Comparação com a 3.0.0 usando `--added-maps luminance`: 72 cenários, 69 iguais e
3 diferentes de propósito:
- `--analyzers all,hdr` agora executa o `hdr` (antes era ignorado);
- nomes inválidos junto de `all` agora dão erro;
- as mensagens de erro de `--analyzers` e `--maps` listam os nomes novos.

`--plan` com `--frames` e imagens agora dá o mesmo erro da execução real.
Detalhes: [edges_and_colormaps.md](../edges_and_colormaps.md).

## Plano proposto (uma entrega revisável por etapa)
1. Fundação: saídas de referência, contrato de capacidade, registry, divisão de `run_cli`.
2. Bordas, diferença de bordas A/B e colormaps.
3. Frequência, máscaras, registro com escala e rotação.
4. Media probe, vídeo por janelas, análise temporal.
5. Áudio e sincronização A/V.
6. Verificador, documentação, benchmarks.

## Etapa 3 (frequência, alinhamento, regiões): feita

| Item | Estado |
|---|---|
| Análise de frequência e comparação A/B | implementado e testado (sintético) |
| Alinhamento de escala, rotação e translação | implementado e testado (transformações sintéticas) |
| Perspectiva/homografia, correspondência por pontos, ECC, OpenCV | não implementado |
| Regiões por polígono, retângulo, máscara; figura/fundo | implementado e testado (sintético) |
| Segmentação automática, objetivos declarados (SceneLang) | não implementado |
| Validação com capturas reais | não feita |

Testes: 190 aprovados. Comparação com a 3.0.0 (`--added-maps luminance`): as mesmas 3 diferenças
intencionais da etapa 2 em 72 cenários; as análises novas são todas opcionais.

Limitações encontradas:
- reamostrar B no alinhamento remove detalhe fino e rebaixa as métricas do par;
- área comum menor que 192×144 px não recebe verdict de comparabilidade.

Detalhes: [frequency_registration_regions.md](../frequency_registration_regions.md).

## Etapa 4 (vídeo e análise temporal): feita, experimental

| Item | Estado |
|---|---|
| Metadados do vídeo e intervalos por timestamp | implementado e testado (arquivos gerados pelo FFmpeg) |
| Leitura por janela, um quadro por vez | implementado e testado |
| Fluxo óptico em grade, movimento de câmera | implementado e testado (deslocamentos conhecidos) |
| Quadros repetidos, outliers temporais, flicker com câmera parada, oscilação de brilho | implementado e testado (sintético) |
| Ghosting, shimmer identificado como tal, detecção de corte, RAFT | não implementado |
| Evidências (`--report`) para sequências | não implementado (etapa 6) |
| Validação com gameplay real | não feita |

Testes: 214 aprovados. Comparação com a 3.0.0 (`--added-maps luminance`): as mesmas 3 diferenças
intencionais em 72 cenários. `--frames` sem `--motion` mantém a saída anterior.

Detalhes e custos: [video_and_temporal.md](../video_and_temporal.md).

## Etapa 5 (áudio e sincronia): feita

| Item | Estado |
|---|---|
| Leitura de WAV nativa; outros formatos via FFmpeg | implementado e testado |
| Níveis, clipping, silêncio, espectro, onsets | implementado e testado (sinais conhecidos) |
| Loudness BS.1770 | implementado; conferido contra `ebur128` do FFmpeg em sinais sintéticos |
| Comparação A/B com atraso e mapa de diferença | implementado e testado |
| Sincronia A/V por eventos | experimental; atrasos conhecidos recuperados em material sintético |
| Correção na etapa 4: `--video-start` com imagem que começa depois do som | corrigido e testado |
| True peak, loudness multicanal, null test, identificação de som | não implementado |
| Evidências (`--report`) para áudio | não implementado (etapa 6) |
| Validação com gravações reais | não feita |

Testes: 251 aprovados (também em ambiente limpo). Comparação com a 3.0.0 (`--added-maps luminance`): as
mesmas 3 diferenças intencionais em 72 cenários. Detalhes: [audio_analysis.md](../audio_analysis.md).

## Etapa 6 (verificador, evidências e desempenho): feita

| Item | Estado |
|---|---|
| Relatório de evidências para vídeo, sequências e áudio (L1–L2) | implementado e testado |
| Verificador com 20 alegações e auditoria dos diagnósticos | implementado e testado (regras; sem calibração humana) |
| `--verify`, `--list-claims`, `--from-report` | implementado e testado |
| Benchmarks de 720p a 4K, sequências, vídeo, áudio e A/B | executados ([performance.md](../performance.md)) |
| Regressão de tempo e memória contra a 3.0.0 em 1080p | não houve nos casos medidos |

Testes: 282 aprovados. Comparação com a 3.0.0 (`--added-maps luminance`): as mesmas 3 diferenças
intencionais em 72 cenários. Detalhes: [evidence_model.md](../evidence_model.md).

## Correções e saída de resposta (`via-4-correcoes`)

### Problemas das duas caçadas

| Problema | Estado |
|---|---|
| Log de frametime ilegível contava como evidência de stutter e FPS | corrigido |
| Log com cadência de vídeo, ou com pouquíssimas amostras, respondia por stutter | bloqueado |
| Início de fluxo não declarado virava 0 ms | fica desconhecido |
| Codec não identificado era tratado como sem perdas | corrigido |
| Amostras não numéricas trocadas em silêncio | contadas e avisadas |
| Alinhamento de áudio A/B escolhia o trecho mais alto | corrigido (correlação do trecho sobreposto) |
| Pareamento de eventos caro em vídeo longo | busca binária, mesmo resultado |
| Pacotes sem duração apareciam como "0 falhas"; sufixo de mapa; causa do tempo esgotado; benchmark e `--verify` descartando em silêncio | corrigidos |
| Pasta de quadros sem timestamps inventaria tempos | suspeita não confirmada |
| Alinhamento não chegaria ao relatório | suspeita não confirmada |
| Relatório de mídia falharia com `--out-dir` | suspeita não confirmada |

Comportamento mantido de propósito, aguardando decisão: `--frames` sem `--motion` recusa `--report`,
`--summary`, `--query`, `--verify` e `--answer`.

Dois casos esperados mudaram em `test_video.py` e `test_audio.py` na etapa 6, quando relatório e
verificador passaram a valer para mídia. Nenhum teste foi removido.

### Saída de resposta

`--answer` e `answer_contract` ([evidence_model.md](../evidence_model.md)). Teste de leitura: dois
leitores (um modelo pequeno, sem acesso ao código) responderam cinco perguntas sobre uma captura de
jogo. Com o `--json` antigo, o leitor afirmou halo de nitidez; com `--answer`, disse que não dá para
afirmar, e deixou de chamar a imagem de desfocada. As outras três respostas já eram cautelosas nos dois.
É **um leitor por formato, uma imagem**: indício, não validação.

### Primeiro contato com capturas reais de jogos

14 capturas fornecidas pelo autor do repositório (não versionadas). Sem par A/B alinhado.

- O alerta de halo (`SHP-HALO`, herdado da 3.0.0) apareceu em 7 delas. Excluindo à mão, com
  `--exclude-rect`, o texto de overlay e o HUD, desapareceu em 4 (numa, a pontuação foi de 59 para 6).
- Nas outras 3 ele permanece; não há referência para dizer se é nitidez real do jogo.
- Os limiares não foram mudados: faltam referências com resposta conhecida. A saída passou a avisar
  que HUD e legendas podem disparar o alerta.

## Cobertura da especificação

"Base" = já existia na 3.0.0 e não foi ampliado.

| Seção | Tema | Situação | O que falta |
|---|---|---|---|
| 5 | Registro de capacidades | feito | custo medido em `performance.md`, não no registro |
| 6.1 | Inspeção da entrada | feito (`integrity`) | ampliação suave de 2x não é detectada |
| 6.2 | Espacial | feito (`structure`) | silhueta por máscara só via regiões |
| 6.3 | Bordas | feito, por regras | separar contorno artístico; 3D não é inferido |
| 6.4 | Frequência | feito | aliasing e compressão não são classificados sozinhos |
| 6.5 | Fotometria | feito (`tone`) | limites por estilo artístico |
| 6.6 | Cor | feito (`chroma`) | mudança de cor entre regiões só em grade fixa |
| 6.7 | Colormaps | feito | |
| 6.8 | Alinhamento | feito, com homografia condicionada | lente; material real |
| 6.9 | Fidelidade | feito (`ssim` por canal, célula e região) | métrica perceptual validada |
| 6.10 | Regiões semânticas | feito com anotação; propostas por cor e localização por correlação | segmentação semântica (modelos não são obrigatórios pela especificação) |
| 6.11 | Temporal | feito, experimental | shimmering não identificado; fluxo denso |
| 6.12 | Frame pacing | feito | |
| 6.13 | Áudio | feito | pico real e loudness sem certificação |
| 6.14 | Sincronia | feito, experimental | material real |
| 6.15 | HDR | estados identificado, indicado, SDR, não verificável | arquivos HDR reais |
| 6.16 | Multicena | feito (metas por região, histórico, aviso de estilo) | |
| 6.17 | Qualidade e compressão | feito (`input_quality` + `integrity`) | grau de certeza é por regra, sem calibração |
| 6.18 | Motor de evidências | feito, com L3–L5 para rastro e clipping | |
| 6.19 | Verificador | feito | catálogo fixo; validade de ROI não é verificada por ele |
| 7 | Visualização | feito | |
| 8 | Como explicar | feito no `SKILL.md` | |
| 9 | Ponte com SceneLang | feito como ponte de objetivos (`--goals`) | polígonos e máscaras entram por `--regions`; não testado com saída real do SceneLang |
| 10 | CLI | feito com opções próprias (`--video`, `--audio`, `--av-sync`) | |
| 11 | Segurança | feito para as entradas novas | revisão independente |
| 12 | Eficiência | feito e medido | complexidade declarada por módulo |
| 13 | Testes | parcial | imagens reais com gabarito, HDR real, calibração humana |
| 14 | Documentação | feito (`video_and_temporal.md` e `audio_analysis.md` cumprem os dois nomes pedidos) | |

**O que continua sem cobrir:** identificação de shimmering, segmentação semântica, HDR com arquivos
reais, teste com saída real do SceneLang, revisão independente e validação com material real com gabarito.

## Rodada de cor, tom, temporal e comparação

| Item | Situação |
|---|---|
| Testes | 354 aprovados |
| Comparação com a 3.0.0 | 72 casos, as mesmas 3 diferenças intencionais |
| Capturas reais | as 14 rodaram sem erro com os analisadores novos; os pares consecutivos são cenas diferentes e o A/B foi recusado |
| Homografia em 3 capturas com perspectiva criada de propósito | PSNR de 21,6→38,2, 24,7→53,6 e 25,0→47,7 dB em relação à semelhança |
| Erro achado pelos testes | "preservação" comparava só a cor média e aprovava um desfoque; passou a usar erro por pixel |
| Testes alterados | `test_capabilities` recebeu os nomes `tone`, `chroma` e `ssim` |

## Não validado

Os testes automáticos usam material sintético. Houve um primeiro contato com 14 capturas de jogos, sem
gabarito; não houve gravações reais, avaliação por pessoas nem revisão independente. Tudo isso está na `main`. A versão passou a 4.0.0 em 2026-12-26, a pedido do autor; a validação
com material real continua pendente. O `schema_version` do relatório segue "3.0".


## Rodada de inspeção e temporal (`via-4-inspecao`)

| Item | Situação |
|---|---|
| Testes | 379 aprovados |
| Comparação com a 3.0.0 | 72 casos, 6 diferenças intencionais (as 3 anteriores; 3 casos JPEG em que o alerta de halo passou a P2) |
| Rastro | candidato testado em fotos com objeto sintético: inserido 26/27, alarme falso 4/18 |
| Shimmering | um candidato por alternância de bordas foi descartado: disparava em movimento comum |
| Testes alterados | listas de `test_capabilities`; `ghosting` no verificador (`not_verifiable` → `blocked`); silêncio digital ganhou `true_peak_dbtp` |
| Não validado | material real com gabarito, revisão independente |

## Correções da issue 1 (leituras erradas e origem comprimida)

| Ponto da issue | Situação |
|---|---|
| Brilho contado como mudança de detalhe | corrigido: `detail_loss` usa a participação de detalhe fino |
| `detail_loss` sem direção e sem bordas novas | corrigido: `direction` e `edge.added_pct` |
| Imagens idênticas descritas como mudadas | corrigido em `color_change` e `lighting_change` |
| Opção de arquivo repetida ignorava a primeira | agora é erro |
| Antes/depois de par não comparável mostrava PSNR e SSIM | omitidos; par não confiável leva rótulo |
| `--answer` sem pretos esmagados; recorte descrito como quadro inteiro | corrigido |
| `banding_region_pct` sumia do relatório | sempre emitido com a análise de cor |
| Alerta que a referência já tem | marcado como tal |
| Banding alto em origem comprimida | `--source-lossy`; severidade limitada a P2 (o alerta continua) |
| Baixa resolução x redução de ruído | **não separadas**; as duas causas são citadas |
| Compressão não detectada em PNG de vídeo | **não melhorou**; use `--source-lossy` |
| Comparar trechos, miniaturas, guia caseiro, frametime A/B, orçamento | **não feitos** |

Compatibilidade com a 3.0.0: 72 casos, 12 diferenças intencionais. As 6 novas vêm de
`color.banding_region_pct` no relatório, do banding rebaixado em JPEG e do rodapé do antes/depois.
Em `test_verifier.py`, duas expectativas passaram de `high_power_ratio` para `high_share_pct`.

## Pedidos da issue 2 (comparar versões de jogo ou shader)

| Pedido | Situação |
|---|---|
| Mesma câmera, outra luz (`--same-camera`) | implementado, testado (sintético) |
| Comparar pastas (`--compare-dirs`) e relatórios (`--diff-reports`) | implementado, testado (sintético) |
| Tempo por passe da GPU (`--gpu-passes`) | implementado; é telemetria declarada |
| Tipo de cena (`--scene`) | implementado; regras sem calibração |
| Áreas automáticas (`--auto-regions`) | parcial: áreas por cor, não reconhece céu, água ou vegetação |
| Halo em folhagem (`--foliage`) | parcial: só rebaixa quando declarado; uma imagem não separa recorte de nitidez |
| Vinheta (`--analyzers vignette`) | implementado, testado (sintético) |
| Valores no `--summary`, checklist de captura, receitas | implementado |
| Itens só do anexo do Gemini | não feitos: `banding_map`, `--zoom-at`, `color_outlier_tail`, `--answer-out`, `summary` no `report.json`, alerta de tela de carregamento |

Testes: 409 aprovados. Comparação com a versão anterior (86643ce), 72 casos: as diferenças vêm só dos
campos novos (`overshoot_in_dense_texture_pct`, `key_measurements`) e do nome `vignette`; sem eles, 0 diferenças.
Nada validado com gabarito real.

## Versão 5.0.0 (2026-12-27): direção de arte e correções do teste com vídeo real

| Item | Situação |
|---|---|
| Leitura de arte e sugestões (`--suggest`, `look`) | implementado, testado (sintético), **experimental** |
| Camadas da mudança A→B e LUT (`--export-lut`) | implementado; conferido em três pares reais de um jogo |
| Clima (mood) | regras; limites ajustados e conferidos nas mesmas 14 capturas, por um modelo de IA |
| Validação por pessoas, ou por outros jogos | não feita |
| `FID-INFLATE` e a promoção de `SHP-HALO` a P0 | corrigido: exige halo claramente maior que o da referência e par compatível |
| Vídeo lido só em parte | `coverage` e aviso em `--summary`, `--answer` e `--report` |
| Tabela de pastas | gravidade alterada, avisos do par e `--same-camera-only` |

Dados e limites: [art_direction.md](../art_direction.md).

Testes: 433 aprovados. Comparação com a versão anterior (1de15fc), 72 casos, com o número da versão fixado: 3
diferenças intencionais (a lista de analisadores e a de mapas nas mensagens de erro, e o fim da promoção a P0
num par que não corresponde).

## Versão 5.1.0 (2026-12-27): guia de cores

`--palette` implementado e testado (sintético), **experimental**, conferido em um teste real de shader com seis cenas.
Sem avaliação por pessoas. Detalhes: [color_guide.md](../color_guide.md).
Testes: 449 aprovados. Comparação com a 5.0.0, versão fixada: 72 casos, 0 diferenças.

## Versão 5.1.1 (2026-12-27): falhas P0 da auditoria externa

| Item | Situação |
|---|---|
| Saída (`--out`, `--json-out`, `--report`, mapas) não sobrescreve arquivo de entrada | implementado, testado |
| Log de FPS com várias fontes, unidades ou valores implausíveis | recusado ou separado por `--fps-process`; implementado, testado com logs sintéticos |

Testes: 482 aprovados. Comparação com a 5.1.0, versão fixada: 72 casos, 0 diferenças.
Falta: um log real de cada programa de captura.

## Versão 5.1.2 (2026-12-27): alarmes falsos de halo (D6, D10)

| Item | Situação |
|---|---|
| Texto na tela e imagem de dois tons não viram `SHP-HALO` P0 (passam a P2) | implementado, testado |
| Aviso de halo em imagem ampliada exige que o halo tenha subido em relação à referência | implementado, testado |

Limite conhecido: galhos finos contra céu liso também caem em P2.
Testes: 498 aprovados. Comparação com a 5.1.1: diferenças só dos dois campos novos; sem eles, 72 casos, 0 diferenças.

## Versão 5.1.3 (2026-12-27): origem das medidas, vídeo cortado e textos (D4, D7, D9, D11)

| Item | Situação |
|---|---|
| Relatório de vídeo, quadros, áudio e log de FPS guarda o SHA-256; `analysis_id` depende dele | implementado, testado |
| Vídeo cortado ou danificado gera aviso e `coverage.file_incomplete` | implementado; testado com MP4 e MKV sintéticos cortados |
| "calibrado" removido do que o leitor vê onde a medida é só uma regra | implementado, testado |
| Títulos sem "V4" no `--help`, `SKILL.md` e `COMO_USAR.txt` | implementado, testado |

Limite conhecido: o aviso de corte depende da mensagem do `ffprobe`. Um arquivo cortado exatamente entre
dois quadros, sem mensagem, continua sem aviso. Para pasta de quadros, o SHA-256 é um resumo dos arquivos
analisados.

## Versão 5.1.4 (2026-12-27): testes automáticos (D8)

| Item | Situação |
|---|---|
| `.github/workflows/via.yml`: grupo rápido sem FFmpeg (Python 3.10 e 3.13), completo com FFmpeg, semanal | implementado; primeira execução no GitHub passou (run 52165539095) |
| `benchmarks/compare_performance.py`: tempo e memória contra o commit anterior, falha acima de 1,25x | implementado; testado com uma lentidão proposital |
| Limite de tempo do teste de desempenho cresce em máquina lenta (nunca diminui) | implementado |
| Sem FFmpeg, um teste do registro falhava | corrigido |

A tolerância de 25% é ponto de partida: revisar depois de dez execuções.

## Versão 5.2.0 (2026-12-27): quadros gerados e tempo nas evidências (D3, D5)

| Item | Situação |
|---|---|
| `FrameType` com quadros gerados: FPS da aplicação e taxa exibida separados; sem intervalo de aplicação, recusa | implementado; testado com logs sintéticos no formato de `PresentMon/CsvOutput.cpp` |
| `time` nas medidas de vídeo, quadros, áudio e log; instantes de engasgos, repetidos, cortes, picos e sons | implementado, testado; relatório passa a ser 3.1 e o 3.0 continua aceito |
| `--video` junto com `--fps-csv` num relatório | implementado, testado; **sem sincronização** (fase 5.3) |

Limites: nenhum log real com geração de quadros foi testado; o PresentMon não marca o DLSS Frame Generation;
o corpus sintético com manifesto, previsto no plano da auditoria para esta fase, não foi feito.

## Versão 5.3.0 (2026-12-27): sincronia e correlação mínima (ECE)

| Item | Situação |
|---|---|
| `--sync-mark` (uma ou duas marcas), margem declarada, recusa de marcas impossíveis | implementado, testado |
| `--sync-refine` por quadros repetidos, sem usar os engasgos; recusa em FPS estável | implementado, testado; experimental |
| Veredito `supports`/`contradicts`/`missing` por quadro longo, chance de coincidência, pausas sem quadro longo | implementado, testado; experimental |
| Capability `log_video_sync`; relatório, verificador e `--answer` | implementado, testado |

Achado durante o desenvolvimento: a primeira versão contradizia 9,5% dos engasgos que estavam na tela
(arredondamento otimista e um quadro mal lido partindo a sequência). Corrigido: 0,2% na mesma simulação.

Limites: só logs e gravações sintéticos; não há leitura automática da marca na tela; o DLSS Frame Generation não
aparece no log; o ritmo de uma marca só não é medido.

## Versão 5.3.1 (2026-12-27): caça aos bugs

Uso simulado de quem desenvolve em SteamOS e grava para o YouTube. Cada item tem teste que falhava antes
(`evaluations/v4/test_bug_hunt.py`).

| Bug | Correção |
|---|---|
| MangoHud com `log_interval` lido como se tivesse todos os quadros (duração, lows, engasgos e sincronia errados) | recusa, com o ajuste a fazer |
| `_summary.csv` do MangoHud virava FPS de "1 quadro" | recusa e aponta o arquivo certo |
| Log cortado na última linha perdia a coluna de tempo | descarta só a última linha |
| `.ts`/`.mpg` com `--video-start`: instante errado em até 34 quadros | busca exata nesses formatos |
| Vídeo com quadros sem instante emparelhava errado sem avisar | não informa tempo e avisa |
| MP4 cortado sem recodificar: mandava buscar quadros que o arquivo esconde | não conta esses quadros |
| Sincronia limitada à janela analisada (240 quadros; no máximo 1 min) | procura repetidos em todo o log |
| Aviso de geração de quadros citava só DLSS | cita também FSR, XeSS, AFMF e lsfg-vk |
| "LUT not written" com motivo falso | mostra o motivo real |
| Par de proporções diferentes: "rode o analisador" que já rodou | diz que as proporções diferem |
| Guia de cores em português com motivo em inglês | traduzido |

Conferidos sem erro: MP4, MOV, MKV, WebM, FLV, AVI, MP4 fragmentado, MKV não finalizado, HEVC, AV1, HDR10, vertical,
celular girado, PNG 16 bits, AVIF, WebP. Formato do MangoHud lido do código dele (commit 432c828); nenhum log real testado.

## Versão 5.4.0 (2026-12-27): estúdio de replay (VES, MVP)

| Item | Situação |
|---|---|
| Escolha dos trechos por regra fixa (marca, log, imagem) | implementado, testado |
| Plano, prévias em português e parada para aprovação (`--replay-dir`) | implementado, testado; experimental |
| Render 1920x1080 só do aprovado (`--replay-render --approve`), sem sobrescrever | implementado, testado; experimental |
| Manifesto: quadros e instantes de origem, transformações, evidências e origem de cada número | implementado, testado |
| Perfis 9:16 e 1:1, comparação lado a lado, API Python | planejado (6.0) |

Critério da fase ("todo número do vídeo volta a uma evidência"): conferido por teste, campo a campo contra o
relatório. Números digitados pela pessoa (metadados e comentário) aparecem rotulados como informados.

Achados durante o desenvolvimento, corrigidos antes da entrega: som se deslocando a cada trecho emendado
(AAC por trecho; agora PCM nos trechos e AAC uma vez); pico do log inteiro escrito em trecho que não o continha.

Limites: só gravações e logs sintéticos; nenhuma gravação real do OBS nem log real do MangoHud; o texto da tela
não foi avaliado por espectadores; HDR recusado; acima de 60 FPS o replay mostra 60.

## Versão 5.5.0 (2026-12-27): cenas e texturas para geradores de imagem (SceneLang)

| Item | Situação |
|---|---|
| Cópia sem alterações do SceneLang `c3ff371` em `scripts/vendor/`, com hashes | implementado, testado |
| `--scenelang`: prompt, guia e pedido de caixas; conferência da imagem; próxima rodada | implementado, testado; experimental |
| `--scene-draft`: paleta e luz de uma imagem de referência | implementado, testado; experimental |
| `--texture` / `--texture-request`: emenda, luz desigual, moldura, manchas, mosaico 3x3 | implementado, testado; experimental |
| Teste com um gerador de imagem de verdade | não feito |
| Mapas normal, roughness ou altura | planejado, sem data |

Achados durante o desenvolvimento, corrigidos antes da entrega: regra de destaque culpando vizinhos pelo fundo
claro; elemento ausente sem falha nem pedido de inclusão; 17 s e 1,4 GB numa conferência 4K (agora 2 s e 345 MB,
com medidas em cópia de 1600 px); dependência do SciPy não declarada.

Achado no SceneLang, não alterado aqui: a concordância transforma "coberto de musgo" em "coberta de musga" para
materiais femininos.

Limites: imagens só sintéticas; caixas são retângulos e quem as marca é o modelo ou a pessoa; os limiares de
emenda são heurísticos; ritmo quebrado sem degrau de cor só se vê no mosaico.

## Branch `via-5.6.0` (2026-12-27): correções da issue 3 (rodada H de um shader)

| Item da issue 3 | Situação |
|---|---|
| 1. `SCN-SUNSET-COOL` reprovava a referência | corrigido: cor discreta com luz quente passa; `--target-dir` compara com o visual desejado |
| 2. "Cenário faltando passa como comparável" | **diagnóstico da issue errado**: era vinheta mudando entre capturas. `FID-BORDER` avisa. Cenário não carregado continua sem detector |
| 3. Pontos pequenos de cor estranha | `COL-STRAY`, com os lugares para olhar; também no `--palette` |
| 4. Forma errada | passo visual obrigatório no fluxo do SKILL.md; VIA não mede forma |
| 5. Porcentagens que se sobrepõem | distância em graus, aviso de sobreposição e "cor principal girada" |
| 6. Piso de ruído | `--noise-dir` |
| 7. Direção das medidas | seção "Como ler" e rótulo da suavidade |
| 8. Trabalho delegado | regra no portão de aprovação |
| 9. Processos em paralelo | `--jobs`, relatório único e idêntico ao de um processo |

Conferido em capturas reais de um jogo (17 pares, 5 repetições) e 6 imagens de referência; os limiares novos saíram
dessas mesmas imagens, então não há validação independente.

Esta linha e a "Versão 5.6.0 (2026-12-28)" abaixo partiram ambas da 5.5.0 com o mesmo número. Foram juntadas na 5.10.0.

## Versão 5.6.0 (2026-12-28): conclusões erradas que levavam a mudar o projeto

| Problema na 5.5.0 | Agora |
|---|---|
| Com `--analyzers all,edge,frequency`, cena mais escura, sombra de contato ou névoa viravam "menos detalhe fino" | direção medida por bloco com a luz cancelada |
| Ruído em um quarto do quadro lia "nenhum" | `local_noise` por bloco e alerta `SHP-NOISE-LOCAL` (P2) |
| Névoa, neve e caverna recebiam `PHO-FLAT` P1 e meta de entropia >= 6,0 | P2 sem estilo realista declarado; a meta numérica saiu |
| Um canal de cor saturado era destaque estourado P1 | P2 quando o brilho não está cortado |
| Degraus pequenos em área escura eram P1 | P1 exige degrau médio de 4 níveis ou área grande |
| Sem ferramenta para contato, profundidade, malha, sombra, raios e custo | `scripts/scene_tools.py` |

`scripts/self_check.py` traz 14 respostas conhecidas. Tudo foi conferido em material sintético; falta calibrar com jogos e pessoas.
O pacote recebido não trazia a pasta `evaluations`: a suíte antiga não foi executada nesta versão.

## Versão 5.6.1 (2026-12-28): primeira calibração com jogo real

Material: vídeo comprimido de Digimon World: Reloaded, 1280x716. A `contact` da 5.6.0 negou 2 de 11 sombras nítidas e não julgou 5,
porque media só o centro sob os pés e as sombras do jogo caem inclinadas. Refeita: procura uma mancha ligada aos pés em qualquer direção.
Nova `ground`: compara um quadro com o fundo reconstruído de um trecho com câmera parada.

## Versão 5.7.0 (2026-12-28): perspectiva

`scripts/perspective.py`: pontos de fuga, horizonte, câmera, grade, caixas e planta, em SVG e PNG. Só NumPy e Pillow.
Em 4 câmeras sintéticas, inclinação com erro de até 0,7 grau e distância focal de até 2%. Testado; não validado com pessoas.
Marcar as arestas depende do agente: a ferramenta ajusta a marca, mas não sabe a que objeto ela pertence.

## Versão 5.8.0 (2026-12-28): os nove problemas do relatório do Carrinho vs IA

| Problema relatado na 5.5.0 | Conferência | Agora |
|---|---|---|
| 1. acentos viram quadrado no PNG | confirmado: a fonte de reserva do Pillow não tem acentos | procura fonte instalada que tenha; sem nenhuma, escreve sem acento |
| 2. compressão suspeita em PNG limpo | confirmado com desenho alinhado a 8 px (nota 729 para limite 1,07) | exige a marca em 28% ou mais das divisas |
| 3. céu decide a paleta | confirmado | aviso de cor dominante e `--ignore-sky` |
| 4. não vê defeito de conteúdo | confirmado: é limite de método | dito em `must_mention` do `--answer` |
| 5. faixa falsa em low-poly | confirmado: eram as faces das árvores | exige escada repetida; degrau de 1 nível nunca é P1 |
| 6. transparência inexistente em `--texture` | confirmado | olha se o alfa esconde algo |
| 7. opções recusadas | confirmado | `--summary` e `--json-out` em `--texture`; `--analyzers` em `--compare-dirs` |
| 8. FPS travado e linhas de 0,0 ms | confirmado | aviso próprio para cada um |
| 9. comparação negada com câmera parada | não reproduzido com água; o texto da regra permitia | diz que o que combina não se moveu; P2 |

A suíte `evaluations` do GitHub foi executada pela primeira vez sobre as mudanças de 5.6.0 a 5.8.0. Achou 5 perdas da 5.6.0 no texto e nas evidências de
`detail_loss`, restauradas.

Perspectiva: tipo de projeção, câmera nivelada, eixos paralelos, anéis, altura em cabeças, busca de retas e trava `weak`. Com a trava, a câmera de 40 graus
antes atribuída à fábrica de Digimon World: Reloaded deixa de valer (margem de 24 a 66).

Novo: `scene_tools.py pixels`. Limites: tudo conferido em imagens sintéticas; as capturas originais do Carrinho vs IA não foram recebidas.

## Versão 5.9.0 (2026-12-28): organização, checklist e capturas reais do Carrinho vs IA

| Item | Situação |
|---|---|
| `scripts/workspace.py`: pasta por projeto e por etapa, um passo por vez, importação de trabalho antigo | implementado, testado |
| "Onde mudou" em `--compare-dirs` | implementado, testado; acha o borrão da etapa 3 |
| Compressão falsa | a correção da 5.8.0 não bastou nas capturas reais; de 4 para 0 em 44 |
| Faixa de 1 nível em área clara | sai do alerta e continua medida; de 41 alertas na 5.5.0 para 6, todos em cena escura |
| `SKILL.md` curto; manual anterior inteiro em `full_manual.md` | feito, texto preservado |
| `references/` com mapa, `estudo/` e `historico/` | feito; links conferidos por teste |
| `perspective.py --find --svg` | implementado, testado |

Limites: os cortes de 1,15 e 1,25 do padrão de 2 pixels vêm de um jogo e uma placa (RX 6500 XT). O limite de 64 níveis para área escura é regra, não medida
com pessoas. O checklist não sabe se um texto é verdadeiro. Falta ver um modelo menos capaz usar o fluxo do começo ao fim.

## Versão 5.10.0 (2026-12-28): junção das duas linhas, HDR em vídeo e calibração com vídeos reais

| Item | Situação |
|---|---|
| Correções da branch `via-5.6.0` (issue 3) | juntadas, com os testes das duas linhas |
| `auditoria-2026-12-24`, `v3-acceptance` e a cópia antiga deste diário | removidas; o texto está em `historico/` |
| `--video --check-hdr`: nits, preto, gama ampla, metadados | implementado, testado; conferido contra zimg em dois vídeos reais |
| Gama ampla em imagem HDR | corrigida: contava ruído de compressão (11,3% para 0,03% num jogo SDR convertido) |
| Imagem HDR nos analisadores de SDR | aviso em `must_mention`; os limites não foram refeitos para HDR |
| Vídeo SDR sobre HDR | resposta em nits bloqueada e aviso sobre rótulos "HDR ON/OFF" |
| Quadro todo preto | um aviso (`IMG-BLACK`) no lugar de 2 a 4 alertas sem sentido |
| Borrão em quadro de vídeo (`--source-lossy`) | no máximo P2 |
| Quadros misturados pelo editor | primeira alternativa de `TMP-GHOST` |

Material: 2 vídeos HDR (LG, Dolby), 2 vídeos SDR sobre HDR, 20 quadros e 7 trechos de Final Fantasy IX. Os limites novos saíram deste mesmo
material. Não há validação independente, nem captura HDR direta de jogo.

---

<!-- Texto do antigo ate_a_v3.md, sem cortes -->

# Histórico até a versão 3

Dois documentos antigos, com o texto original.

---

# Auditoria da VIA 2.1.0 e correções da 2.1.1

Primeira fase da especificação V3. **Auditoria parcial:** foram lidos o alinhamento A/B, a nitidez/desfoque,
o cálculo de FPS e trechos dos diagnósticos. Não foram revisados linha a linha: spatial, photometric,
color (banding), hdr, radiology, multiscene e render.

| Categoria | Resultado |
|---|---|
| Testes | 2.1.0: 95 aprovados. 2.1.1: 99 aprovados (4 novos, que falham na 2.1.0) |
| Testes lentos | 4K sob limite de memória (5,7 s) e várias imagens em sequência (4,8 s) |
| Desempenho | Largura 1280: cerca de 0,5 a 0,6 s e 108 a 135 MB. Nativa: 1080p 1,0 s / 174 MB; 4K 3,8 a 4,0 s / 544 MB |
| Determinismo | Mesma entrada, mesma saída (1 imagem 1080p) |
| Robustez | Imagem uniforme, 1x1, tira 3000x8, 16 bits e alfa processadas; arquivo corrompido gera erro claro |
| Arquitetura | `diagnostics.py` (cerca de 1600 linhas) e `cli.py` (cerca de 1200) concentram o acoplamento |

### Correções depois da revisão automática (mesma versão 5.10.0, 2026-12-28)

- `workspace.py` recusa etapa ou atalho que leve para fora da pasta (`outside_workspace`), antes de gravar.
- `scene_tools.py depth`: NaN e infinito contam como sem profundidade; poucos buracos são ignorados e contados, muitos dão `unknown`.
- `--probe-only` com `--check-hdr` ou `--hdr-samples` agora é recusado (antes o HDR era ignorado sem aviso).

## Corrigido na 2.1.1

| Problema | Antes | Depois |
|---|---|---|
| Alinhamento recusava a mesma cena com luz muito diferente | correlação 0,35 a 0,43 (limite 0,45) | contraste local; aceita com deslocamento correto |
| Alinhamento aceitava imagens diferentes | 2 de 36 pares | 0 de 36 pares |
| Alarme de desfoque em captura sem desfoque | pontuação 15,72, limite 15 | 15 a 22 é inconclusivo |
| "1% low" não via engasgos em exatamente 1% dos quadros | 58,8 FPS | mantido, mais `_mean_worst` = 20 FPS |

## Limitações que continuam

- O alinhamento só corrige translação: não corrige escala, rotação nem perspectiva. Aceitar um par não prova que
  a câmera era a mesma.
- A faixa 15 a 22 vem de 9 capturas de tela, a maioria quadros de vídeo, sem avaliação humana independente.
  Desfoque leve (sigma 0,6) pode cair nela.
- Nitidez depende da resolução de análise: a mesma imagem ampliada 2x marca 65 (severo).
- PNG tirado de vídeo comprimido é tratado como sem perdas; desfoque e banding podem vir da compressão.
- Nitidez exagerada fraca (25%) não é sinalizada na 2.1.0, e isso não foi alterado.
- A confiança continua heurística, não calibrada.

## Próximas fases propostas

1. Qualidade da entrada: detectar compressão e redimensionamento em PNG e reduzir a confiança.
2. Evidence Engine: cada número com método, região, parâmetros e limitações.
3. Calibração com avaliações humanas independentes.
4. Comparação com escala e perspectiva; depois, sequências de quadros.

---

# V3 acceptance criteria (specification section 21) — status on 2026-12-24

**Status: 3.0.0 release candidate.** Criterion 2 is only partly met.

| # | Criterion | Status | Evidence / gap |
|---|---|---|---|
| 1 | Tests run and documented | met | `pytest`: 2.1.0 had 95, 2.1.1 had 99, this version in `evaluations/` |
| 2 | Fundamental metrics mathematically validated | **partial** | known values: MAE, PSNR, SSIM identity, entropy, clipping, contrast, Gini. Harris, halo, blur, banding, noise only have synthetic ladders and regression tests |
| 3 | Input quality assessed | met | `input_quality`; thresholds in-sample; ICC profiles reported, not applied |
| 4 | Inferences separated from measurements | met | report levels L1-L5 |
| 5 | Limitations exposed | met | per input, per measurement, global |
| 6 | Confidence levels justifiable | met as rules | listed reasons; **not** calibrated against people |
| 7 | A/B detects incompatible inputs | met for tested cases | shift, zoom, rotation, different content, aspect; large lighting changes read `not_matched` |
| 8 | Maps have legends and scales | met for scalar maps | diff, light_flow, sharpness, clipping, heatmap |
| 9 | Memory measured | met | `benchmarks/run_benchmarks.py` |
| 10 | Selective processing works | met | `--analyzers`; input quality always runs |
| 11 | JSON documented and consistent | met | `report-schema.md`; previous fields unchanged on 9 screenshots |
| 12 | Benchmarks reproducible | met | seeded input, median of 3 |

## Not done

- Perceptual calibration with independent human ratings (specification section 8).
- Detectors for aliasing, shimmer and ghosting; flicker is experimental.
- Scale/rotation correction (only detected), semantic foreground/background separation.
- Real HDR captures and real DICOM files remain untested.
- Full line-by-line audit of color, HDR, radiology, multiscene and render code.

## Versão 5.10.1 — relato de campo de um agente (2026-12-28)

Reproduzido e corrigido, com testes em `evaluations/v4/test_gemini_report_2026_12_28.py`:

- `cLLI` e `mDCV` (nomes da 3ª edição do PNG) eram ignorados; os nomes antigos continuam aceitos.
- PNG de 16 bits com filtro Average ou Paeth acima de 524.288 px caía para 8 bits. A leitura agora é
  exata em qualquer tamanho, por anti-diagonais em NumPy.
- A amostragem HDR de vídeo pedia um instante depois do último quadro e perdia a amostra. As amostras
  agora seguem o tempo real de cada quadro, também em taxa variável (apontado na revisão do pull request 6).
- `--json-out -` criava um arquivo chamado `-`; agora é recusado.
- `tonal_and_light.entropy_bits` (0-8) e `tone.entropy_bits` (0-6) passam a declarar `entropy_scale`.

Relatado e não alterado: `--suggest --answer` é recusado de propósito; `--json-out` grava as medições e não o
texto de `--answer`, igual em imagem e vídeo (use `--report` e `--from-report`).

Pendente: `--palette` sem filtro por região; aviso de moldura do `--texture` em ladrilho ornamentado; contato
`unknown` em piso muito texturizado; sintaxes diferentes para áreas entre os comandos de `scene_tools.py`.

## Versão 5.11.0 — lista de itens, textura e painel de vídeo (2026-12-28)

- Pasta de trabalho: um item por problema; só fecha com prova posterior à correção ou com a decisão da
  pessoa; com item aberto `next` não diz que acabou e `finish` recusa (`references/workspace.md`).
- `--texture-convert`: cor em potência de 2 com a emenda misturada, altura e normal estimadas pelo brilho,
  rugosidade de partida (`references/scenes_and_textures.md`).
- `--video --panel`: original e mapa lado a lado, escala fixa no clipe, folha de quadros e números por quadro
  (`references/video_and_temporal.md`).

Testado com material sintético e com um trecho de trailer para o painel. Não validado por pessoa, em motor de
jogo, nem com um modelo mais fraco usando a lista de itens.

## Versões 5.12.0 e 5.12.1 (2026-12-28 e 29)

- 5.12.0: os 10 bugs da auditoria da 5.11.0, ritmo de quadros por média móvel, `--exclude-rect` em vídeo.
- 5.12.1: grade de detalhe sobre a imagem em cinza, para a cor da faixa não mudar.

## Versão 5.13.0 — relato de outra IA e uso com vários agentes (2026-12-29)

- Workspace: trava entre comandos simultâneos; o plano não se pula antes da aprovação; prova vazia é recusada e
  o `finish` confere se as provas continuam lá; `protect`/`kept` para recursos que uma otimização não pode perder.
- `--compare-dirs`: segunda execução grava `compare_1` sem apagar a primeira; "onde mudou" respeita recorte e
  áreas ignoradas; alertas de cenas diferentes não aparecem como corrigidos; área que sai do quase preto é dita
  em níveis.
- Ruído, borrão e halo em imagem com lado menor que 256 px ficam com confiança no máximo 0,35.
- `--plan` recusa os modos que ele teria de executar; `nan` nos timestamps é erro de entrada; `--frames` sem
  `--motion` recusa o que ignorava; arquivos gravados com a permissão normal.
- Roteiro para testar jogo no Proton (`references/comparing_versions.md`).

Não testado: a trava no Windows e em pasta de rede; o roteiro num computador com Proton.

## Versão 5.14.0 — pendências das issues 1 a 3 (2026-12-30)

- Avisos: captura de uma cor só (`IMG-FLAT`) e detalhe que sumiu ou apareceu entre duas capturas.
- `--fps-compare` (execuções repetidas), bloco de orçamento com `--noise-dir`.
- `--compare-segments`, `--scan --thumbnails`, `--zoom-at`, `--maps banding`, `--answer-out`.
- `--capture-meta` no `--compare-dirs`, com `shader`, `shader_preset` e `world_seed`; resumo no topo do
  `report.json`; entardecer comparado com a referência.
- Antes de implementar, três itens listados como faltando já existiam (`COL-STRAY`, `--foliage`) e saíram da lista.
- Testes dos cortes simulados: um filtro de mediana 5x5 não levanta alerta, só aparece nas figuras do par.

Testado com material sintético; os dois avisos novos também em 240 quadros de quatro vídeos de jogo (dispararam
só em menus, diálogos e caixas de texto). Limiares não validados com pessoas.

## Sem número de versão — desfoque por faixas (2026-12-30)

- `gaussian_blur_1d` processa 32 linhas por vez. Resultado idêntico bit a bit (864 casos comparados com a versão
  anterior). Desfoque isolado cerca de 40% mais rápido; a análise completa de um par sintético, cerca de 5%
  (20 execuções intercaladas em 720p e 1080p). Medido numa máquina só; não medido com capturas reais.

## Sem número de versão — flash vermelho, execuções e saturação (2027-01-02)

| Problema | Correção |
|---|---|
| Clarão de vermelho usava (R-G-B)x320 > 20, critério antigo | R/(R+G+B) >= 0,8 e distância > 0,2 em u'v'; testes próprios, que não havia |
| `--fps-compare` dizia "fora da faixa" com 2 execuções de um lado | estado `few_runs`; com 3 ou mais, `luck_pct` mostra a chance de sair por sorte |
| O ajuste de cor e o `--export-lut` ignoravam saturação | `look_change.grade_saturation`, aceita só quando reduz bem o erro |

Medido em 14 capturas de jogos com mudanças conhecidas: saturação 1,4, 0,6 e 0,7 recuperadas com erro de até 0,04;
em captura deslocada, com ruído ou com luz nova ficou em 1. Não validado com grade real de jogo nem com pessoas.

## Versão 5.16.0 — paralaxe e câmera em ângulo estranho (2027-01-01)

- `perspective.py --layers`: velocidade de cada camada do fundo, ou o horizonte de um chão em perspectiva visto por câmera que corre de lado. Experimental.
- `camera` ganha `roll_deg`, `field_of_view_deg` e `shot`; círculos que tombam juntos dão `camera_roll_from_circles`.
- Só acrescenta: em 8 cenas com marcas antigas, os campos que já existiam e o desenho saíram idênticos aos da 5.15.0.
- Resposta conhecida: velocidades de camada com erro até 0,02; horizonte de chão até 8% da altura com câmera torta até 15 graus; câmera de -30 a 84 graus
  com erro até 1 grau. Em 30 trechos de trailer e 30 de anime: a primeira versão chamou giro e zoom de "chão"; corrigido (o chão anda ao longo do
  próprio horizonte e nunca para trás).
- Falta: jogo com paralaxe de gabarito conhecido.

## Versão 5.15.0 — câmera sem aresta reta (2027-01-01)

- `perspective.py`: `circles` (ângulo da câmera por um objeto redondo deitado), `walk` (horizonte por quem anda para o fundo) e `--scroll`
  (pintura que desliza ou câmera que anda). Experimental.
- Só acrescenta: em 8 cenas com marcas antigas, resposta e desenho saíram idênticos aos da 5.14.0.
- 45 discos sintéticos com câmera conhecida: erro mediano 0,2 grau, maior 3,2. Usado num trailer de jogo em 360p, sem gabarito.
- Caça aos bugs antes de lançar: passo com tamanho zero, arquivo inexistente e contorno achado pela metade dado como medido.
- Não entrou: o laboratório de movimento (`lab/movimento`), que continua só na branch `lab/via-movimento`.
