# Formatos, distância, forma e painel

Legenda: **[fonte]** = regra publicada; **[conselho]** = prática de design, sem norma por trás.

## Proporção: o que fazer quando a tela não bate com a base

| Estratégia | O que acontece | Quando usar | Nomes comuns |
| --- | --- | --- | --- |
| Ajustar (fit) | Tudo visível, com faixas | Cena fixa, arte que não pode cortar | `keep` |
| Preencher (fill) | Sem faixas, corta as bordas | Fundo e vídeo decorativos | `cover` |
| Expandir | Mesma escala, mostra mais no eixo que sobra | Jogos e apps; o melhor padrão | `expand`, Hor+ |
| Inteira | Multiplica por 2, 3, 4… | Pixel art, sem borrar | integer scaling |

[conselho] Ancore o HUD nos cantos e no centro, nunca em coordenadas fixas.

| Alvo (base 1920×1080) | Tela lógica ao expandir | Cuidado |
| --- | --- | --- |
| 16:10 (Deck, Legion Go 2) | 1920×1200 | Sobra altura: não estique o fundo |
| 21:9 (3440×1440) | 2580×1080 | HUD nos cantos fica longe do olho: ofereça "HUD em 16:9" |
| 32:9 (5120×1440) | 3840×1080 | Menus centrados; revise campo de visão e distorção |
| 31:27 (Thor, de baixo) | 1920×1672 | Faça um layout próprio, não encolha o de cima |

Onde configurar (confira na documentação da versão que usa): Godot, *stretch mode* e *aspect*; Unity, *Canvas Scaler*; web, unidades relativas, `clamp()` e `env(safe-area-inset-*)`.

## TV

| Plataforma | Margem segura | Em 1920×1080 |
| --- | --- | --- |
| Android TV | 5%: 48 dp nas laterais, 27 dp em cima e embaixo (base 960×540) [fonte](https://developer.android.com/design/ui/tv/guides/styles/layouts) | 96 px × 54 px |
| Apple tvOS | 80 pt nas laterais, 60 pt em cima e embaixo [fonte](https://developer.apple.com/design/human-interface-guidelines/layout) | 80 × 60 pt |

- A página de layout do Android TV também cita 58 dp × 28 dp em outro trecho. Use 48 × 27 como mínimo e conte com mais folga.
- Fundo vai até a borda; só o que precisa ser lido respeita a margem [fonte](https://developer.android.com/training/tv/playback/compose/layouts).
- [conselho] Controle remoto e gamepad: foco visível e navegação em quatro direções, sem depender de toque.

## Telas redondas

- [fonte] Wear OS: desenhe primeiro para 192 dp, use 225 dp como ponto de quebra e margens em porcentagem ([tamanhos](https://developer.android.com/training/wearables/design/screen-shapes), [layouts](https://developer.android.com/design/ui/wear/guides/foundations/canonical-adaptive-layouts)).
- Cálculo: o maior quadrado dentro do círculo tem lado `0,707 × diâmetro`; sobra 14,6% de cada lado.
- Cálculo: a largura útil muda com a altura. Uma linha perto do topo é bem mais curta que uma no meio (`round --line-top`).
- [conselho] Título curto no topo, conteúdo principal no meio, ação embaixo.

## Tela dupla (AYN Thor)

[conselho]
- Cima: o jogo. Baixo: mapa, inventário, guia, toque.
- As telas têm tamanho, proporção, densidade e taxa (120 e 60 Hz) diferentes: cada uma tem seu layout e seu tamanho de texto.
- Nada essencial só na de baixo: o jogo precisa funcionar em tela única.

## Painéis

| Painel | Comportamento [fonte] | O que fazer [conselho] |
| --- | --- | --- |
| OLED | Preto real; risco de marca permanente com elementos parados ([RTINGS](https://www.rtings.com/monitor/learn/ips-vs-oled)) | HUD que some, opacidade ajustável, sem blocos claros fixos |
| VA | Contraste alto; rastro escuro em movimento ([RTINGS](https://www.rtings.com/monitor/learn/led-vs-oled)) | Cuidado com detalhe fino quase preto em movimento |
| IPS | Sem marca permanente; preto menos profundo que OLED ([RTINGS](https://www.rtings.com/monitor/learn/ips-vs-oled)) | Não dependa de diferenças muito sutis no escuro |
| Mini-LED | Sem marca permanente; halo em volta do claro sobre escuro ([RTINGS](https://www.rtings.com/monitor/learn/mini-led-vs-oled)) | Teste legendas e texto claro em fundo preto |

Painéis do mesmo tipo variam bastante: a tabela indica o que testar, não o resultado.

## Contraste e toque

- [fonte] Texto: contraste mínimo de 4,5:1; texto grande, 3:1 ([WCAG 2.2](https://www.w3.org/TR/WCAG22/)).
- [fonte] Alvo de ponteiro: 24×24 px CSS, com exceções ([WCAG 2.2](https://www.w3.org/WAI/WCAG22/Understanding/target-size-minimum.html)).

## Distância

As distâncias da tabela são suposições de uso, menos a de 30 cm do Steam Deck, que é a da Valve. Troque com `--distance-cm`.
