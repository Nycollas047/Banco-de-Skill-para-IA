# Telas documentadas

Gerado por `scripts/screens.py table` a partir de `data/screens.json`. Conferido em 2026-12-30.
Não edite à mão: mude o JSON e gere de novo.

| id | Tela | Resolução | Proporção | Pol. | PPI | Área visível (mm) | Painel | Hz | Texto mín./rec. (px) | Fonte |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `steam-deck-lcd` | Steam Deck LCD | 1280×800 | 16:10 | 7 | 216 | 151×94 | LCD IPS | 60 | 9/12 | fabricante |
| `steam-deck-oled` | Steam Deck OLED | 1280×800 | 16:10 | 7.4 | 204 | 159×100 | OLED (HDR) | 90 | 9/12 | fabricante |
| `switch-2` | Nintendo Switch 2 (modo portátil) | 1920×1080 | 16:9 | 7.9 | 279 | 175×98 | LCD (HDR10) | 120 | sem regra | fabricante |
| `ayn-thor-top` | AYN Thor, tela de cima | 1920×1080 | 16:9 | 6 | 367 | 133×75 | AMOLED | 120 | sem regra | fabricante |
| `ayn-thor-bottom` | AYN Thor, tela de baixo | 1240×1080 | 31:27 | 3.92 | 419 | 75×65 | AMOLED | 60 | sem regra | terceiros |
| `rog-xbox-ally-x` | ROG Xbox Ally X | 1920×1080 | 16:9 | 7 | 315 | 155×87 | LCD IPS | 120 | 14/18 | terceiros |
| `legion-go-2` | Lenovo Legion Go 2 | 1920×1200 | 16:10 | 8.8 | 257 | 190×118 | OLED | 144 | 16/20* | terceiros |
| `tv-1080p-55` | TV 1080p de 55 pol. | 1920×1080 | 16:9 | 55 | 40 | 1218×685 | varia | – | 26/– | exemplo |
| `tv-4k-55` | TV 4K de 55 pol. | 3840×2160 | 16:9 | 55 | 80 | 1218×685 | varia | – | 52/– | exemplo |
| `monitor-24-fhd` | Monitor 24 pol. Full HD | 1920×1080 | 16:9 | 24 | 92 | 531×299 | varia | – | 18/– | exemplo |
| `monitor-27-qhd` | Monitor 27 pol. QHD | 2560×1440 | 16:9 | 27 | 109 | 598×336 | varia | – | 24/–* | exemplo |
| `ultrawide-29` | Ultrawide 29 pol. | 2560×1080 | 64:27 (2.37:1) | 29 | 96 | 679×286 | varia | – | 18/– | exemplo |
| `ultrawide-34` | Ultrawide 34 pol. | 3440×1440 | 43:18 (2.39:1) | 34 | 110 | 797×333 | varia | – | 24/–* | exemplo |
| `superwide-49` | Super ultrawide 49 pol. (32:9) | 5120×1440 | 32:9 | 49 | 109 | 1198×337 | varia | – | 24/–* | exemplo |

`*` = calculado por proporção da altura; a regra não cita essa resolução.

**Fonte:** `fabricante` = página oficial; `terceiros` = imprensa ou loja, confira antes de decidir algo caro; `exemplo` = classe de tela genérica, não um produto.

## Observações e links

- `steam-deck-lcd`: Tipo IPS vem da Wikipedia. [1](https://steamdeck.com/) [2](https://en.wikipedia.org/wiki/Steam_Deck)
- `steam-deck-oled`: [1](https://steamdeck.com/tech)
- `switch-2`: Não encontrei regra pública da Nintendo para tamanho de texto. [1](https://www.nintendo.com/us/gaming-systems/switch-2/tech-specs/)
- `ayn-thor-top`: Fabricante confirma 6 pol., AMOLED e Full HD; 120 Hz vem de terceiros. Não encontrei regra oficial de texto para portátil Android. A regra de celular do XAG, se aplicada aqui, pediria 67 px; ela foi pensada para celular, então não a tratei como exigência. [1](https://www.ayntec.com/products/ayn-thor) [2](https://retrohandhelds.gg/ayn-thor-setup-guide/)
- `ayn-thor-bottom`: Fabricante confirma 3,92 pol. AMOLED; 1240x1080 vem de terceiros. Um site lista 335 PPI, o que não fecha com 1240x1080 em 3,92 pol. (dá 419): confira no aparelho. Pela regra de celular do XAG seriam 76 px (mesma ressalva da tela de cima). [1](https://www.ayntec.com/products/ayn-thor) [2](https://retrohandhelds.gg/ayn-thor-setup-guide/)
- `rog-xbox-ally-x`: [1](https://www.tomshardware.com/video-games/xbox/asus-partners-with-microsoft-launch-first-xbox-gaming-handhelds-the-rog-xbox-ally-and-ally-x)
- `legion-go-2`: [1](https://www.windowscentral.com/hardware/handheld-gaming-pc/lenovo-legion-go-2-specs-officially-revealed)

## Regras de texto usadas

| id | Regra | O que é medido | Fonte |
| --- | --- | --- | --- |
| `valve-deck` | Valve, Steam Deck Verified | menor caractere na tela | [link](https://partner.steamgames.com/doc/steamdeck/compat) |
| `xbox-handheld` | Xbox, programa de compatibilidade com portáteis | altura da fonte | [link](https://learn.microsoft.com/en-us/gaming/gdk/docs/gdk-dev/pc-dev/handheld/handheld-guidelines-and-testcases) |
| `xag-console` | Xbox XAG 101, console | corpo da letra (descendente ao ascendente) | [link](https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/101) |
| `xag-pc` | Xbox XAG 101, PC e VR | corpo da letra (descendente ao ascendente) | [link](https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/101) |
| `xag-mobile` | Xbox XAG 101, celular e streaming | corpo da letra | [link](https://learn.microsoft.com/en-us/gaming/accessibility/xbox-accessibility-guidelines/101) |

## Telas redondas (unidade lógica)

| id | Tela | Diâmetro | Observação |
| --- | --- | --- | --- |
| `wear-small` | Relógio Wear OS pequeno | 192 dp | Desenhe primeiro para este. [fonte](https://developer.android.com/training/wearables/design/screen-shapes) |
| `wear-large` | Relógio Wear OS grande (ponto de quebra) | 225 dp | A partir daqui pode mostrar mais conteúdo. [fonte](https://developer.android.com/design/ui/wear/guides/foundations/canonical-adaptive-layouts) |
