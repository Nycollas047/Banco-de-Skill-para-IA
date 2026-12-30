---
name: multi-screen-design
description: >-
  Planeja e confere interfaces de jogos e apps para telas diferentes: portáteis
  (Steam Deck, AYN Thor, ROG Ally, Legion Go, Switch 2), TV, monitores e
  ultrawide, telas redondas, telas duplas e painéis OLED, VA, IPS e mini-LED.
  Use ao definir resolução base, escala, tamanho de texto, áreas seguras,
  posição de HUD, ao perguntar se algo fica legível em um aparelho ou ao
  conferir uma captura de tela para outro aparelho.
---

# Multi Screen Design

Versão 1.1 · medidas conferidas em 2026-12-30

## Como as partes se encaixam

```
data/screens.json ──▶ scripts/screens.py ──▶ references/screens.md (tabela pronta)
  (medidas, regras,      (PPI, escala,
   fontes)                texto, redonda)
captura de tela       ──▶ scripts/preview.py ──▶ como fica na outra tela (usa Pillow)
references/layout.md  ──▶ formatos, TV, redonda, tela dupla, painéis
```

Os números moram só no `screens.json`. Não repita medidas de cabeça: leia a tabela ou rode o script.

## Passos

1. **Quais telas e de que distância?** Se o usuário não disser, pergunte uma vez ou declare a suposição.
2. **Consultar:** `references/screens.md` para tamanho, PPI, proporção e texto mínimo.
3. **Escolher a base e a escala:** `python scripts/screens.py fit --base 1920x1080 --to <id> --text-px 18`.
4. **Conferir texto:** `text` (atende a regra?) e `equivalent` (mesmo tamanho físico em outra tela?).
5. **Formato e painel:** aplicar a seção correspondente de `references/layout.md`.
6. **Verificar na prática:** captura na resolução nativa de cada alvo, de preferência no aparelho. Conta não substitui teste.

## Conferir uma captura

1. Meça em pixels a altura da menor letra ou número de cada grupo do HUD. Ícone com letra dentro e marcador de minimapa também contam: costumam ser os primeiros a sumir.
2. `python scripts/screens.py audit --base LARGURAxALTURA --px 10 17 31 --to <id>`: diz como cada altura chega ao alvo e, em `draw_at_least_in_base`, o tamanho mínimo para desenhar na origem.
3. `python scripts/preview.py captura.png --to <id> --out saida.png` e olhe o resultado; use `--crop` e `--zoom` nos cantos do HUD.
4. Diga os limites: a simulação só reescala a imagem (o jogo pode redesenhar o HUD no aparelho), e vídeo comprimido borra as bordas, então a medida é aproximada.

A skill não lê o texto da captura: a medida é sua.

## Regras ao responder

- Separe três coisas: **regra com fonte** (quem exige), **cálculo** (o que o script deu) e **conselho de design** (opinião técnica).
- Cada regra de texto mede a letra de um jeito. Não misture "menor caractere" (Valve) com "corpo da letra" (XAG).
- Tela sem regra oficial: diga isso, e use a equivalência de tamanho como referência, não como exigência.
- Valor marcado `terceiros` ou `exemplo`: avise antes que alguém decida algo caro com ele.
- Aparelho fora da lista: procure a página oficial, não invente. Depois acrescente (abaixo).

## Comandos

```
python scripts/screens.py list
python scripts/screens.py show steam-deck-oled
python scripts/screens.py text --screen ayn-thor-top --px 16
python scripts/screens.py equivalent --px 12 --from steam-deck-oled --to ayn-thor-top
python scripts/screens.py equivalent --px 12 --from steam-deck-oled --to tv-1080p-55 --by angle
python scripts/screens.py fit --base 320x180 --to steam-deck-oled
python scripts/screens.py round wear-small --line-top 16 --line-height 14
python scripts/screens.py audit --base 1920x1080 --px 10 17 31 --to steam-deck-lcd
python scripts/preview.py captura.png --to steam-deck-lcd --out deck.png
```

`--by size` iguala milímetros. `--by angle` iguala o tamanho aparente, levando em conta a distância.

## Ampliar

1. Acrescente a tela em `data/screens.json` com `confidence` (`fabricante`, `terceiros` ou `exemplo`) e o link.
2. `python scripts/screens.py validate`
3. `python scripts/screens.py table > references/screens.md`
4. `python -m unittest discover -s tests`
