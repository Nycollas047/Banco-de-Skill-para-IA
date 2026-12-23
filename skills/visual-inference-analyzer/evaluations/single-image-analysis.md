# Avaliação: análise de imagem única e coesão espacial (Modo A)

> [!NOTE]
> **Registro histórico não reproduzível (baseline v1.0):** Os quadros externos originais citados abaixo (`scene_gate_dense.png`, `scene_gestalt_sparse.png`) não acompanham o repositório, portanto os números deste arquivo são preservados apenas como referência histórica da v1.0. Para validação automatizada e 100% reproduzível da v2.0.0 (com geradores sintéticos determinísticos), execute a suíte `pytest` em `evaluations/{unit,integration,regression,performance,stress}/`.

**Método:** execução real do script `scripts/analyze_visual_inference.py` (v1.0, PIL + NumPy) sobre quadros extraídos em 720p do vídeo-estudo.

## T1 — Cena densa de jogo (alta coesão espacial)

**Entrada:** quadro `scene_gate_dense.png` (`1280x720`, cena arquitetônica rica em textura/geometria).

**Comportamento esperado:** reportar resolução nativa exata (`1280x720`), alta proporção de detalhes nas faixas `Ultra/Alto` e `Medianos`, baixa proporção de células esparsas (`Ultra Baixo + Pouco Visível`) e contagem coerente de pontos de interesse.

**Comportamento observado:**
- Resolução nativa: `1280x720` (0,92 MP, PNG)
- Detalhes ponderados: `Ultra/Alto 61.89% | Medianos 35.78% | Baixos 2.33%`
- Células esparsas (`Ultra Baixo + Pouco Visível`): `2.77%`
- Pontos de interesse: `1.701`

**Resultado:** **PASS** — alta densidade e coesão espacial quantificadas sem omitir a resolução real.

## T2 — Diagrama minimalista / cena esparsa (baixa densidade espacial)

**Entrada:** quadro `scene_gestalt_sparse.png` (`1280x720`, linhas finas sobre fundo branco amplo).

**Comportamento esperado:** detectar altíssima fração de células esparsas (`Ultra Baixo + Pouco Visível`), poucos pontos de interesse e emitir nota alertando que fundo plano de alto contraste (diagrama/UI) pode inflar métricas de borda, exigindo inspeção visual.

**Comportamento observado:**
- Detalhes ponderados: `Ultra/Alto 13.37% | Medianos 31.52% | Baixos 55.11%`
- Células esparsas: `88.20%`
- Pontos de interesse: `174`
- Nota automática de fundo plano de diagrama/UI ativada para inspeção visual.

**Resultado:** **PASS** — contraste entre cena densa (`2.77%` esparsa) e cena esparsa (`88.20%` esparsa) capturado com clareza.
