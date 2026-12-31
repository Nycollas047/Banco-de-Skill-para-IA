# VIA Movimento: laboratório

**Experimental.** Área de testes dentro da VIA. Não entra no pacote publicado da skill e nada aqui foi validado
contra captura de movimento 3D. O plano e o estado de cada fase estão em [ROADMAP.md](ROADMAP.md).

## Como as partes se encaixam

```
movimento.py (comando)
  ├─ rastreio.py   FFmpeg lê o vídeo → modelo TFLite acha os pontos
  ├─ medidas.py    pontos → eixos, giro, juntas, confiança (só NumPy, testável sozinho)
  └─ saida.py      vídeo de análise + folha de quadros + JSON
```

## Usar

```bash
pip install numpy Pillow ai-edge-litert       # e FFmpeg instalado
python obter_modelos.py                        # baixa os modelos (precisa de npm)
python movimento.py mao   VIDEO --saida saida
python movimento.py corpo VIDEO --saida saida --de 8.2 --ate 12.2 --inicio 340,880,850 --vista costas
python -m pytest -q testes                     # testes sintéticos, sem modelo
```

| Opção | Para quê |
| --- | --- |
| `--de`, `--ate` | trecho em segundos (o limite é a memória: cerca de 2,5 GB de quadros por vez) |
| `--inicio X,Y,LADO` | onde está o alvo no primeiro quadro, em pixels do vídeo original. Sem ela, o programa procura |
| `--mao` | corrige a mão detectada (a detecção foi conferida num único vídeo) |
| `--vista costas\|frente` | corpo: de que lado a câmera vê a pessoa no trecho todo |

## O que sai

| Arquivo | Quem usa |
| --- | --- |
| `*_analise.mp4` | a pessoa assiste e pausa |
| `*_folha.png` | a pessoa e o modelo (8 momentos) |
| `*_dados.json` | o modelo: eixos, juntas, giro, confiança e avisos por quadro |

**Para devolver um erro:** número do quadro e o que está errado. Em conversa nova, anexe a folha e o JSON junto,
porque o modelo lê imagens e dados, não assiste ao vídeo.

## Limites conhecidos

- A profundidade vem de uma câmera só: é sempre estimativa.
- `estimado` quer dizer que nenhum aviso disparou, não que o valor foi conferido.
- Quadros repetidos saem da conta pela diferença média da imagem. Movimento muito pequeno pode ser lido como repetição.
- A câmera ainda **não** é compensada.
- A distorção da lente **não** é corrigida.
- Junta fora do quadro ou que o modelo não vê é marcada como não confiável.
- Pessoa filmada de celular (32 s): o rastreio acompanhou quase tudo; braços e movimentos no chão são o ponto fraco.
- Corpo, num personagem de armadura visto de costas (Dark Souls III, 4 s): o modelo tomou costas por frente em parte
  dos quadros; pulsos e braços não servem; os joelhos esquerdo e direito sobem juntos, o que não se espera numa
  caminhada. Não use esses ângulos.

## Licenças

Ver [LICENCAS.md](LICENCAS.md). Os modelos e os vídeos de teste não ficam no repositório.
