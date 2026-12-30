**Português** · [English](via.en.md)

# Guia da VIA (Visual Inference Analyzer) 5.14.0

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
| Frame time entre duas versões | `--fps-compare logs_antes/ logs_depois/` | 3 execuções de cada lado |
| Ganho × mudança visual | `--compare-dirs ... --noise-dir antes2/ --fps-compare ...` | a versão antiga capturada duas vezes |
| Cenas dentro de um vídeo | `--video antes.mp4 --compare-video depois.mp4 --compare-segments cenas.json --out-dir saida` | FFmpeg |
| Miniaturas de um vídeo longo | `--video clipe.mp4 --scan --thumbnails --out-dir saida` | FFmpeg |
| Ampliar um ponto ou ver as faixas de cor | `--zoom-at 40,60 --maps banding --out-dir saida` | |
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

## Testar um jogo no Proton (Linux e Steam Deck)

Compare duas condições (por exemplo, duas versões do Proton) na mesma cena, com os mesmos ajustes e a mesma resolução.

1. Crie a pasta dos logs (`mkdir -p ~/mangologs`) e ponha nas opções de inicialização do jogo na Steam, trocando `USER` pelo seu usuário:
   `MANGOHUD_CONFIG="output_folder=/home/USER/mangologs" PROTON_LOG=1 mangohud %command%`
2. Não defina `log_interval`: com intervalo, o log não tem uma linha por quadro e a VIA recusa.
3. No jogo, `Shift_L+F2` liga e desliga o log. Faça o mesmo caminho nas duas vezes.
4. Capture em PNG (nas opções "Em jogo" da Steam, salvar cópia sem compressão). Esconda o HUD com `Shift_R+F12`.
   Use o mesmo nome de arquivo para a mesma cena em cada pasta.
5. Compare:
   ```bash
   python3 scripts/analyze_visual_inference.py --compare-dirs antes/ depois/ --out-dir comparacao/
   python3 scripts/analyze_visual_inference.py --fps-csv log-antes.csv --answer
   python3 scripts/analyze_visual_inference.py --fps-csv log-depois.csv --answer
   ```
6. `PROTON_LOG=1` cria `~/steam-APPID.log`. É o arquivo que os desenvolvedores do Proton leem; a VIA não o lê.

**Para mostrar ao pessoal do Proton:** o rastreador deles (`ValveSoftware/Proton`) tem um tópico por jogo, para
relatar problemas. Procure o número do jogo (AppID) antes de abrir outro, anexe o `steam-APPID.log`, descreva como
reproduzir e junte só as imagens e números que você conferiu no olho. Cite a skill em uma linha, com o link.

A VIA não diz qual camada (Proton, DXVK, VKD3D-Proton, driver ou jogo) causou a diferença. Este roteiro ainda não
foi experimentado num computador com Proton.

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
