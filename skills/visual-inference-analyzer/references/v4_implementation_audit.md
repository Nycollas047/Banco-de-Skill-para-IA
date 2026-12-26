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
Detalhes: [edges_and_colormaps.md](edges_and_colormaps.md).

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

Detalhes: [frequency_registration_regions.md](frequency_registration_regions.md).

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

Detalhes e custos: [video_and_temporal.md](video_and_temporal.md).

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
mesmas 3 diferenças intencionais em 72 cenários. Detalhes: [audio_analysis.md](audio_analysis.md).

