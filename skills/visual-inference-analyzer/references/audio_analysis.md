# Áudio e sincronia (VIA 4, etapa 5)

Medidas de áudio: testadas com sinais de valor conhecido. Sincronia: experimental, só material sintético.

## Como as peças se ligam

```
--audio a.wav (b.wav) ── audio_io (WAV nativo | ffmpeg) ──> analyzers/audio.py ──> níveis, espectro, A/B
                                                                  |
--video jogo.mp4 --av-sync ── analyzers/motion.py ── eventos visuais ──┐
                           └─ faixa do vídeo ou --audio ── onsets ─────┴──> analyzers/av_sync.py
```

## Uso

```bash
via=./scripts/analyze_visual_inference.py
python3 $via --audio musica.wav --out-dir saida
python3 $via --audio referencia.wav --audio candidato.mp3 --out-dir saida    # A/B
python3 $via --audio longo.mp4 --audio-start 60 --audio-max-seconds 30
python3 $via --video jogo.mp4 --av-sync --out-dir saida                      # faixa do próprio vídeo
python3 $via --video jogo.mp4 --audio faixa.wav                              # arquivo separado
```

| Opção | Padrão | Regra |
|---|---|---|
| `--audio` | — | 1 arquivo, ou 2 para comparar (só 1 junto de `--video`) |
| `--audio-start` / `--audio-max-seconds` | 0 / 600 s | máximo 3600; com `--video` a janela segue o vídeo |
| `--colormap` | viridis | vale para o espectrograma |

WAV PCM (8/16/24/32 bits) e float (32/64) são lidos sem dependências. Outros formatos precisam de `ffmpeg`/`ffprobe`.

## Medidas

| Campo | Definição | Cuidado |
|---|---|---|
| `peak_dbfs`, `rms_dbfs`, `crest_db` | por canal, relativo ao fundo de escala | `peak_dbfs` é pico de amostra |
| `true_peak_dbtp` | pico após interpolação 4x (filtro próprio de 48 coeficientes) | estimativa, não é medidor certificado; em ruído sintético ficou a menos de 0,1 dB do FFmpeg |
| `loudness.integrated_lkfs` | ITU-R BS.1770: ponderação K, blocos de 400 ms, gates -70 e -10 LU | mono, estéreo e 3.0, 5.0, 5.1 e 7.1 declarados |
| `clipping` | ≥ 3 amostras seguidas em ≥ 0,999 do fundo de escala | codec com perdas pode esconder ou criar |
| `silence` | nível de 10 ms abaixo de -60 dBFS por ≥ 0,3 s | — |
| `onsets` | subida > 12 dB sobre os 50 ms anteriores, acima de -50 dBFS | ruído contínuo não gera onset |
| `spectrum` | STFT 2048/512, média da janela; bandas, centroide, rolloff 95% | `highest_content_hz` baixo é compatível com compressão, não prova |
| `stereo_correlation` | -1 a 1 | negativo indica risco de cancelamento em mono |

A ponderação K é aplicada no espectro de cada bloco (aproxima o filtro no tempo). Em 6 sinais sintéticos o
resultado diferiu do `ebur128` do FFmpeg em menos de 0,1 LU.

## Comparação A/B

- Sempre: diferença de loudness, RMS, duração, clipping e energia por banda (candidato − referência).
- Só se os envelopes de nível combinarem (correlação ≥ 0,8): atraso, em passos de 10 ms, e mapa `audio_diff`.
- O atraso é escolhido pela correlação do trecho sobreposto (mínimo: metade do envelope mais curto), e não pelo produto bruto, para um trecho alto em outro ponto não vencer pelo volume.
- Não há null test amostra a amostra.

## Sincronia A/V

Evento visual = clareamento súbito (> 8/255 de média) ou grande mudança que não escurece o quadro.
Procura-se o atraso (±1 s) que pareia mais eventos visuais com onsets. **Positivo: o som vem depois.**

| `status` `inconclusive` quando | Motivo |
|---|---|
| menos de 3 eventos de cada lado | pouca evidência |
| menos de 60% dos eventos visuais pareados | sem atraso único |
| outro atraso explica quase tanto | eventos repetitivos |
| onsets muito densos | casariam por acaso |

**Arquivo inteiro.** Os eventos visuais são lidos do arquivo todo (a partir de `--video-start`), não só dos primeiros
240 quadros; `coverage` diz quantos quadros foram lidos.

**Deriva (`status: drift`).** Quando o atraso muda aos poucos, um só número está errado. A VIA ajusta uma reta aos
pares (mínimo 5 eventos em 5 s, até 50 ms por segundo) e dá `offset_first_ms`, `offset_last_ms` e
`drift_ms_per_min`. Informe o começo, o fim e a taxa. A causa (relógios, taxa de amostragem, edição) não sai daqui.

`streams` traz o que o contêiner declara (início e duração das faixas, falhas entre pacotes). O valor pode
incluir o atraso de priming do codec (ex.: AAC, ~21 ms).

Um atraso consistente é relação no tempo, **não** causa, e inclui atrasos intencionais do conteúdo.
Com arquivo separado, assume-se que ele começa junto com o vídeo.

## Mapas

`waveform`, `spectrogram`, `audio_spectrum`, `levels`, `audio_diff` (A/B) e `av_timeline` (com `--video`).

## Fora do escopo

Origem do som, fala/música, reprodução. Loudness multicanal só para 3.0, 5.0, 5.1 e 7.1 declarados.
Relatório de evidências (`--report`) ainda não cobre áudio.

## Custo medido (uma VM Linux na nuvem)

10 min de estéreo 48 kHz (WAV): ~2,8 s e ~80 MB, com ou sem mapas.

## O que fica marcado como desconhecido

| Situação | Como aparece |
|---|---|
| Arquivo não declara o início dos fluxos | `audio_start_minus_video_start_ms: null` (nunca 0) |
| Pacotes sem duração | `gaps_over_5ms: null` e `packets_without_timing` |
| Codec não identificado | tratado como possivelmente com perdas, com aviso |
| Amostras NaN ou infinitas em WAV float | `non_finite_samples`, aviso e confiabilidade reduzida |
