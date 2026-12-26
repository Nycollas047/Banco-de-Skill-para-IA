# VIA 4 — arquitetura

```
cli.py                  lê os argumentos, monta o plano, despacha
  |
  +-- capabilities/registry.py   o que existe, o que cada item exige, o que foi selecionado
  |
  +-- pipeline/video.py          sequências (--video, --frames --motion): um quadro por vez
  |      +-- analyzers/media_probe.py, motion.py, optical_flow.py
  |      +-- visualization/video_maps.py
  |
  +-- pipeline/audio.py          --audio, e o som de um --video
  |      +-- analyzers/audio_io.py, audio.py, av_sync.py
  |      +-- visualization/audio_maps.py
  |
  +-- pipeline/images.py         uma imagem por vez
  |      +-- steps.py            um executor por capacidade (importa o analisador só quando roda)
  |      +-- pairs.py            B visto a partir de A (alinhamento, verdict)
  |      +-- artifacts.py        mapas PNG (só carregado se pedidos)
  |              +-- visualization/  colormaps e mapas com legenda
  |
  +-- analyzers/*                algoritmos
  |
  +-- pipeline/output.py         JSON, relatório, resumo, consulta, verificação ou texto
         +-- evidence.py             relatório de imagens (L1–L5)
         +-- evidence_media.py       relatório de vídeo, sequência e áudio (L1–L2)
         +-- evidence_verifier.py    --verify: há evidência usável para a alegação?
```

## Ordem de execução por imagem
| Estágio | Capacidades |
|---|---|
| `always` | `input_quality` |
| `features` (usam gradientes compartilhados) | `spatial`, `sharpness`, `photometric`, `neutral_sample`, `roi` |
| liberação de memória | gradientes, Laplaciano, máscara de detalhe |
| `post` | `color`, `hdr`, `registration`, `fidelity`, `edge`, `frequency`, `regions` (os quatro opcionais usam o par alinhado e o verdict) |

`multiscene` roda depois de todas as imagens (`batch`). `fps`, `radiograph`, `temporal`, `media_probe`,
`motion`, `audio` e `av_sync` têm entrada própria (`standalone`). `--video` e `--audio` não se misturam com imagens.

## Como adicionar uma capacidade
1. Escrever o algoritmo em `analyzers/`.
2. Registrar em `CAPABILITIES`: entradas, saídas, requisitos, custo, limitações e `runner`.
3. Capacidade por imagem: criar `run_<nome>(ctx)` em `pipeline/steps.py`. A posição no registry é a ordem.
4. Capacidade com novo tipo de entrada: acrescentar o tipo em `INPUT_KINDS`, `plan()`, no schema e no `cli.py`.
5. Testar e rodar a comparação diferencial.

## O que o registry ainda não faz
- Não escolhe ferramentas a partir de uma pergunta em linguagem natural: quem escolhe é o modelo ou o usuário.
- Não estima tempo nem memória; `cost_tier` é relativo.
- `optional_heavy` existe no contrato, mas nenhuma capacidade atual o usa. `media_probe` usa `binary:ffprobe`.

Relatório e verificador: [evidence_model.md](evidence_model.md). Custos medidos: [performance.md](performance.md).
