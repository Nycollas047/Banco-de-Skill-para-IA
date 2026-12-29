**Português** · [English](via.en.md)

# Guia da VIA (Visual Inference Analyzer) 5.12.0

[← Voltar ao catálogo](../README.md)

A VIA dá instrumentos de medição à IA: ela mede a imagem, o vídeo ou o áudio, e a IA interpreta
junto com o que vê. Não usa modelo pesado nem placa de vídeo.

## Como as partes se encaixam

```
seu arquivo ──▶ VIA (medidas e mapas) ──▶ verificação das conclusões ──▶ IA explica ──▶ você decide
                                          (o que pode e o que não pode afirmar)
```

## Usar pela IA (o jeito mais simples)

[Instale a skill](instalacao.md), anexe o arquivo e peça:

- "Analise esta captura do meu jogo."
- "Compare antes e depois: o que mudou?"
- "Este vídeo tem HDR? Quanto brilho ele alcança?"
- "Escreva o prompt desta cena para o gerador de imagem e depois confira o resultado."

A skill manda a IA apresentar problema, mudança, risco e verificação, e esperar sua aprovação antes de alterar o projeto.

## Usar pelo terminal

Requisitos: Python 3.10+, NumPy e Pillow. Rode dentro de `skills/visual-inference-analyzer/`.

```bash
pip install numpy Pillow
python scripts/analyze_visual_inference.py captura.png --summary
python scripts/analyze_visual_inference.py antes.png depois.png --same-camera --answer
python scripts/analyze_visual_inference.py --list-capabilities
```

| Quero | Opção | Precisa também de |
| --- | --- | --- |
| Uma imagem | `imagem.png --summary` | |
| Antes e depois | `antes.png depois.png --same-camera` | mesma câmera |
| Muitas cenas | `--compare-dirs antes/ depois/ --out-dir saida` | mesmos nomes de arquivo |
| Vídeo | `--video clipe.mp4` | FFmpeg |
| HDR em vídeo | `--video clipe.mp4 --check-hdr` | FFmpeg; vídeo PQ ou HLG |
| FPS e travadas | `--fps-csv log.csv` | log do PresentMon, CapFrameX ou MangoHud |
| Áudio | `--audio som.wav` | FFmpeg para alguns formatos |
| Guia de cores | `captura.png referencia.jpg --palette` | |
| Cena para gerador de imagem | `--scenelang cena.yaml --out-dir rodada0` | PyYAML; SciPy para conferir a imagem |
| Mapas lado a lado num vídeo | `--video clipe.mp4 --panel all --out-dir painel` | FFmpeg |
| Textura para mapas (cor, altura, normal, rugosidade) | `--texture-convert parede.png --out-dir mapas` | altura e normal são estimativas |

Trabalho longo, ou com um modelo menor? Use a pasta com checklist, um passo por vez:

```bash
python scripts/workspace.py start analise-via --name "Meu jogo" --style low_poly \
    --goal "melhorar a leitura da cena"
python scripts/workspace.py next analise-via
```

O objetivo (`--goal`) precisa ter pelo menos 15 letras.

Mais detalhes: [COMO_USAR](../skills/visual-inference-analyzer/COMO_USAR.txt) ·
[comparar versões](../skills/visual-inference-analyzer/GUIA_COMPARAR.txt) ·
[índice das referências](../skills/visual-inference-analyzer/references/README.md)

## Como ler o resultado

- **medido**: saiu dos pixels ou do arquivo.
- **provável**: interpretação, precisa de conferência.
- **não deu para medir**: falta dado. Não quer dizer "sem problema".

## Limites

- A confiança mostrada é por regras, não calibrada contra opinião de pessoas.
- HDR: não testado com captura direta de jogo, nem com HLG, Dolby Vision ou HDR10+ reais. Imagens HDR paradas ainda usam limites de SDR, com aviso.
- Cenas para gerador de imagem (SceneLang): experimental, sem teste com gerador real. Erro conhecido no texto em português: "coberta de musga".
- Vídeo, áudio e replay são experimentais. Vídeo acelerado ou editado pode parecer *ghosting*.
- A análise de uma imagem ficou cerca de 20% mais lenta que na 5.5.0, por causa das medidas novas.
- Uma imagem parada não mostra FPS, travada nem cintilação.

## Testes

```bash
cd skills/visual-inference-analyzer
pip install numpy Pillow PyYAML scipy pytest
pytest
```

## Licenças

A VIA é [MIT](../LICENSE). Leva uma cópia da SceneLang (MIT, em `scripts/vendor/`).
Usa, sem redistribuir: NumPy (BSD), Pillow (MIT-CMU), SciPy (BSD) e PyYAML (MIT), as duas últimas opcionais.
Opcional, instalado à parte: FLIP da NVIDIA (`pip install flip-evaluator`, BSD-3).
FFmpeg é um programa à parte, sob LGPL/GPL.
