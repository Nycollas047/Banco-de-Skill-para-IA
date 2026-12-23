# Avaliação: estilos variados, saneamento de HUD e crítica técnica (v1.1 / v1.2)

> [!NOTE]
> **Registro histórico não reproduzível (baselines v1.1–v1.2):** As capturas externas de jogos (`007: First Light`, `Stardew Valley`, `Hi-Fi RUSH`, `Elden Ring`, `Digimon World 1`, `Mineirinho Ultra Adventures 2`) e o trio A/B não estão incluídos no repositório, e o cenário T7 (fotos reais) é apenas um roteiro qualitativo sem execução registrada. Este arquivo é mantido como referência histórica; a validação reproduzível de todos os 7 estilos artísticos, separação ruído vs. detalhe, saneamento e regressão da v2.0.0 está implementada na suíte sintética `pytest` em `evaluations/{unit,integration,regression,performance,stress}/`.

**Método:** execuções reais de `scripts/analyze_visual_inference.py` (v1.1) + inspeção de *heatmap*, *keypoints* e zoom 3× em capturas reais de 5 estilos distintos, além de cenários de referência para jogos fracos e fotos reais.

## T1 — Saneamento de HUD/YouTube (`007: First Light`, 3D Medium + FSR 3.1)

**Entrada:** captura YouTube `1484x827` JPEG contendo MangoHud no topo e player/legenda embaixo.

**Comportamento esperado:** sem recorte, overlays inflam pontos e *oversharpening*; com `--crop 10,0,13,0`, medir a cena 3D real (`1484x636`), reportar risco `Baixo` de *oversharpening* e apontar a cadeia de degradação (`FSR Quality → YouTube → JPEG`).

**Comportamento observado:**
- Sem recorte: `1.765` pontos, *oversharpening* `Alto (58.33)` — contaminado pela UI.
- Com `--crop 10,0,13,0`: `1484x636`, `754` pontos, `Ultra/Alto 17.60%`, zonas esparsas `41.67%`, *oversharpening* `Baixo (24.22)`, `contrast 0.749`, `crushed blacks 0.61%`, `blown highlights 0.61%`.

**Resultado:** **PASS** — `--crop` eliminou falso positivo de HUD/YouTube.

## T2 — Pixel art 2D (`Stardew Valley`, `1581x825` JPEG)

**Comportamento esperado:** registrar altíssima densidade (`0%` zonas esparsas) e identificar no zoom 3× que o `HF/grad` elevado (`0.909`) vem da grade de pixel art + artefatos JPEG/escala não-inteira, **não** de filtro de *oversharpening*.

**Comportamento observado:** `Ultra/Alto 86.91%`, zonas esparsas `0.00%`, `2.999` pontos; zoom 3× diferenciou degraus intencionais da pixel art de *ringing* JPEG e *non-integer scaling*.

**Resultado:** **PASS** — falso positivo estilístico corrigido pela triangulação no zoom 3×.

## T3 — Cel-Shading / HQ (`Hi-Fi RUSH`, `1473x829` JPEG)

**Comportamento esperado:** disparar `Edge note` para `HF/grad >= 0.85` com baixo clipping (`0.57%`), reconhecer os `25.69%` de zonas esparsas no chão como **espaço negativo intencional de jogabilidade** e confirmar no zoom 3× que os traços pretos são *ink outlines* estilizados (+ leve *ringing* JPEG).

**Comportamento observado:** `Ultra/Alto 55.12%`, zonas esparsas `25.69%`, `1.903` pontos, `Edge note` ativada automaticamente; zoom 3× na guitarra confirmou *ink outlines* + sombra hachurada + *halftone* nos telões.

**Resultado:** **PASS** — estilo NPR e espaço negativo interpretados corretamente.

## T4 — Arte pictórica vs. ruído retrô 240p (`Elden Ring` vs. `Digimon World 1` PS1)

**Comportamento esperado:**
- Em *Elden Ring* (`--crop` limpo): baixo *oversharpening* (`8.3`, `clip 0.0%`), `20.14%` esparsa, `785` pontos; composição diagonal pictórica.
- Em *Digimon World 1* (`--crop 0,0,10,0 --auto-trim-bars --grid 12x9`): remover barras pretas 4:3, disparar `Edge note` (`HF/grad 0.94`) e **não** tratar o gramado ruidoso/dithering 240p (`>800` pontos) como superior em detalhe real ao *Elden Ring*.

**Comportamento observado:** barras 4:3 removidas, `Edge note` acionada e zoom 3× revelou *dithering* 15-bit do PS1 + modelos 3D sem filtro bilinear.

**Resultado:** **PASS** — ruído/dithering separado de detalhe real.

## T5 — Crítica sem rodeios em jogo fraco + fluxo luminoso e entropia (`Mineirinho Ultra Adventures 2`, v1.2)

**Entrada:** captura `1214x739` JPEG de *Mineirinho Ultra Adventures 2*, executada com `--extra-maps` na v1.2.

**Comportamento esperado:** aplicar a regra *anti-flattery*, detectar colapso de densidade (`Ultra/Alto 0%`, `>70%` zonas esparsas), saturação artificial excessiva, iluminação presa nos tons médios (`light_flow`) e listar defeitos concretos (*UV stretching*, água chapada, *texel density* quebrada, choque de estilos, sombra deslocada) priorizados em `P0 / P1 / P2`.

**Comportamento observado:**
- `Ultra/Alto 0.00%` | `Baixos 70.86%` | zonas esparsas `74.31%` | apenas `100` pontos de interesse.
- Entropia `5.92 bits` (vs. `7.68 bits` em *Elden Ring*), fluxo luminoso preso em médios (`S:8.3% M:91.6% H:0.1%`), saturação excessiva (`0.695`, flag `very_high_saturation`), contraste `0.455`.
- Mapa `light_flow` expôs imediatamente a água ciano mais brilhante que o próprio personagem.

**Resultado:** **PASS** — diagnóstico técnico direto e plano `P0 / P1 / P2` validados.

## T6 — A/B Diff pixel a pixel (`PSNR / MAE / changed%`, v1.2)

**Entrada:** trio de teste A/B (`ref_720p.png`, `down_360p.png`, `down_360p_oversharpen.png`) com `--extra-maps`.

**Comportamento observado:**
- `down_360p.png`: `PSNR 29.45 dB | MAE 4.45 | changed(>5%) 7.5%` (perda suave de detalhe fino).
- `down_360p_oversharpen.png`: `PSNR 19.11 dB | MAE 19.65 | changed(>5%) 50.54%` + alerta de inflação por *oversharpening* + mapa visual `diff_map` evidenciando halos em mais da metade do quadro.

**Resultado:** **PASS** — diff quantitativo e mapa visual diferenciam claramente downscale limpo de filtro destrutivo.

## T7 — Fotos reais (referência v1.2)

**Cenário esperado:** avaliar foco óptico, *motion blur* indesejado vs. intencional, ruído ISO vs. *denoise* "aquarela/plástico", altas luzes estouradas (`blown_highlights`), sombras esmagadas (`crushed_blacks`), entropia/contraste tonal e excesso de nitidez artificial de câmera de celular, priorizando ajustes em `P0 / P1 / P2`.
