# Multi Screen Design

Ajuda a desenvolver para portáteis, TV, monitores, ultrawide, telas redondas e painéis diferentes, com as medidas já documentadas.

- [Tabela de telas](references/screens.md): resolução, proporção, PPI, área visível e texto mínimo.
- [Formatos e painéis](references/layout.md): escala, TV, redonda, tela dupla, OLED/VA/IPS/mini-LED.
- [Instruções para a IA](SKILL.md).

Exemplo: 12 px no Steam Deck OLED têm 1,49 mm. Para o mesmo tamanho físico na tela de cima do AYN Thor são cerca de 22 px.

```
python scripts/screens.py equivalent --px 12 --from steam-deck-oled --to ayn-thor-top
python scripts/screens.py audit --base 1920x1080 --px 10 17 31 --to steam-deck-lcd
python scripts/preview.py captura.png --to steam-deck-lcd --out deck.png
python -m unittest discover -s tests
```

## Limites

- Não testada em aparelhos reais: são medidas publicadas e contas.
- Não lê o texto de uma captura: a altura em pixels é medida por quem usa. O `preview.py` só reescala a imagem.
- Parte das medidas vem de imprensa (`terceiros`); monitores e TVs são exemplos de classe.
- Não há regra oficial de texto para AYN Thor nem Switch 2 entre as fontes consultadas.
- A página do XAG 101 consultada está arquivada no Microsoft Learn; a versão nova fica em docs.xbox.com.
- Aparelhos e diretrizes mudam: confira a data no topo da tabela.
