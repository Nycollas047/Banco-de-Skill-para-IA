# Como capturar movimento de um vídeo (guia curto, para pessoa ou modelo)

Faça nesta ordem e pare quando der certo. Não reescreva código: os comandos abaixo bastam.

1. `python capturar.py achar VIDEO --saida S`. Abra `S/achados.png` e escolha com o olho, não só pela nota.
2. `python capturar.py tudo VIDEO --saida S --de A --ate B`. Abra `S/previa.mp4`.
3. Leia os avisos. "X quase não aparecem" quer dizer que X é invenção do modelo: diga isso à pessoa.
4. Personagem com vários movimentos: um `trecho` para cada e uma receita no `mod.py`.

| Situação | Use |
| --- | --- |
| Celular na mão, jogo, cortes, trecho curto | `capturar.py` (modo livre) |
| Câmera parada, pés à vista, andar medido | `varios.py` + `pos_processo.py` com a grade do chão |
| Só rosto | `rosto.py VIDEO --de A --ate B --saida S` |

**Gravar bem:** corpo inteiro no quadro, celular apoiado, 2 s parado no começo, boa luz. Para o rosto, um segundo vídeo de
frente e de perto, sem virar mais de uns 30°.

**Não prometa:** profundidade certa com uma câmera só, dedos no Minecraft, emoção, nem que funciona no jogo antes de
alguém abrir o mod.

Exemplo de receita (pastas são saídas do `trecho`):

```json
{"nome": "meu_mob", "titulo": "Meu mob", "entidades": {
  "mob_palco": {"corpo": "S/captura"},
  "mob_vivo": {"parado": {"corpo": "S/espreita", "vaivem": true},
               "anda":   {"corpo": "S/andar", "ciclo": true},
               "ataque": {"corpo": "S/golpe", "boca": "S/grito", "boca_q": [20, 40]}}}}
```

Os defeitos já conhecidos e as medidas estão no [README.md](README.md).
