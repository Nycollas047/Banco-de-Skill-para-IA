# Avaliação: comparação A/B de resolução e armadilha do sharpness (Modo B)

> [!NOTE]
> **Registro histórico não reproduzível (baseline v1.0):** As imagens externas originais (`ref_720p.png`, `down_360p.png`, `down_360p_oversharpen.png`) e os parâmetros exatos de `UnsharpMask` não acompanham o repositório; este arquivo é preservado como referência histórica da v1.0. Além disso, a v2.0.0 substituiu o detector legado de oversharpening por verificação direcional normal à borda, adicionou guarda de paridade geométrica e PSNR monotônico em `float64`. Para validação reproduzível da v2.0.0, execute `pytest` em `evaluations/{unit,integration,regression,performance,stress}/`.

**Método:** experimento controlado executado com `scripts/analyze_visual_inference.py` (v1.0) comparando três versões da mesma cena (`1280x720` referência, `640x360` downscale com 4× menos pixels e `640x360` ampliado com `UnsharpMask` agressivo) + inspeção visual do `heatmap`, `keypoints` e `zoom_check` 3×.

## T1 — Referência vs. resolução reduzida (4× menos pixels)

**Entradas:** `ref_720p.png` (`1280x720`) vs. `down_360p.png` (`640x360`).

**Comportamento esperado:** reportar ambas as resoluções nativas; medir queda real nos pontos de interesse (inferência relativa < 100%) e leve queda em `Ultra/Alto`, mantendo risco de *oversharpening* baixo em ambas.

**Comportamento observado:**
- `ref_720p.png` [REFERENCE]: `1280x720`, `4.408` pontos (`100.00%`), `Ultra/Alto 76.49%`, Oversharpening `Baixo` (score `21.25`).
- `down_360p.png`: `640x360`, `2.845` pontos (`64.54%`, delta `-35.46%`), `Ultra/Alto 72.28%`, Oversharpening `Baixo` (score `3.24`).

**Resultado:** **PASS** — perda objetiva de pontos de interesse e resolução registrada com clareza.

## T2 — Paradoxo do *oversharpening* (métrica inflada + alerta + zoom)

**Entrada:** `down_360p_oversharpen.png` (origem `640x360` reescalada para `1280x720` com nitidez exagerada não adaptativa).

**Comportamento esperado:** detectar que a imagem artificialmente afiada ultrapassa a referência em `Ultra/Alto` e pontos de interesse, mas disparar o risco `Alto` de *oversharpening* e o alerta automático `oversharpening_inflation_warning`, direcionando para inspeção visual no `zoom_check` 3× (onde os halos/ringing ficam evidentes).

**Comportamento observado:**
- `down_360p_oversharpen.png`: `9.324` pontos (`211.52%`, delta `+111.52%`), `Ultra/Alto 96.75%`.
- Oversharpening: **`Alto`** (score `63.48`, overshoot `9.33%`, clip `3.6%`).
- Alerta disparado: `WARNING: Higher detail/point score appears inflated by oversharpening — inspect zoom crop!`
- Inspeção do recorte `zoom_check.png` (3× *nearest-neighbor*) confirmou halos brancos/pretos severos ao redor de contornos e folhagens.

**Resultado:** **PASS** — a skill reproduziu e diagnosticou corretamente a armadilha central do estudo sem confundir nitidez artificial com detalhe real.
