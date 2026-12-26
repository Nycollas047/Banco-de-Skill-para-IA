# Cor, tom, SSIM e objetivos de cena

Todos opcionais. Valores vêm de pixels sRGB codificados: não são luz da cena nem da tela.

## Como as peças se ligam

```
imagem ──┬─ tone   → percentis, contraste local, clipping, histogramas ─┐
         ├─ chroma → matiz, saturação, Lab, paleta ─────────────────────┼─ A/B: distribuições
         │                                                             │   (bloqueado se o par não casa)
par A/B ─┴─ alinhamento ─┬─ diferença de cor por pixel (chroma) ───────┘
                         └─ ssim → canal, célula, região, mapa
--regions ──→ medidas por região ──→ --goals (aprovado, reprovado, não verificável)
```

| Pedido | Entrega | Mapas (`--maps`, com `--out-dir`) |
|---|---|---|
| `--analyzers all,tone` | contraste global e local, sombras, meios-tons, altas luzes, clipping, A/B | `tone_histogram`, `local_contrast` |
| `--analyzers all,chroma` | matiz, saturação, Lab, paleta, distâncias A/B, ΔE por pixel | `palette`, `hue`, `saturation`, `color_diff` |
| `--analyzers all,ssim` | SSIM de luma e por canal, por célula e por região | `ssim_map` |
| `--register homography` | semelhança e, se justificado, perspectiva pequena | `registration` |
| `--regions r.json --goals g.json` | cada objetivo conferido na região | |

## Como ler

| Número | Não significa |
|---|---|
| Faixa tonal estreita | iluminação ruim: low-key, neblina e estilo produzem o mesmo |
| Saturação alta em área escura | cor viva: ruído em preto também satura |
| Distância entre paletas | erro dos mesmos pixels: ignora posição |
| ΔE76 | limite de visibilidade validado aqui |
| SSIM próximo de 1 | ausência de mudança pequena e localizada |

HUD, legendas e compressão entram nas distribuições. Use `--exclude-rect`.

## Homografia

Parte do resultado da semelhança, rastreia pontos, ajusta por RANSAC e só aceita se pelo menos
60% dos pontos concordam, os cantos se movem 1 px ou mais e a correlação melhora. A recusa e o
motivo ficam em `registration.homography`. Uma homografia só descreve uma cena plana ou uma câmera
que apenas gira; em cena 3D com deslocamento de câmera há paralaxe.

## Objetivos de cena (ponte opcional com SceneLang)

JSON sem dependência nova; YAML somente se o PyYAML estiver instalado.

```json
{"provenance": {"backend": "...", "compiler_version": "...", "hash": "..."},
 "entities": [{"entity": "player", "goals": {
   "silhouette_contrast": {"metric": "local_luminance_difference", "minimum": 0.12},
   "preservation": {"maximum_mae_0_255": 2.0}}}]}
```

`entity` casa com `entity` ou `name` de uma região. Métricas: `local_luminance_difference`,
`local_color_difference`, `saturation_mean`, `luma_mean`, `contrast_p95_p05`; mudança A/B com
`maximum_mae_0_255` (pixels) ou `maximum_change_e76` (só a cor média: um desfoque passa).

| Status | Quando |
|---|---|
| `measured_pass` / `measured_fail` | há limite numérico e medição |
| `not_verifiable` | sem limite, sem região, sem referência comparável ou métrica sem instrumento |

Arquivo válido é só objetivo **declarado**. `provenance` é copiado como foi informado, sem conferência.
A região é uma anotação: a VIA não verifica se ela contém a entidade.
