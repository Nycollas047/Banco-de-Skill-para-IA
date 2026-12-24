# Auditoria da VIA 2.1.0 e correções da 2.1.1

Primeira fase da especificação V3. **Auditoria parcial:** foram lidos o alinhamento A/B, a nitidez/desfoque,
o cálculo de FPS e trechos dos diagnósticos. Não foram revisados linha a linha: spatial, photometric,
color (banding), hdr, radiology, multiscene e render.

| Categoria | Resultado |
|---|---|
| Testes | 2.1.0: 95 aprovados. 2.1.1: 99 aprovados (4 novos, que falham na 2.1.0) |
| Testes lentos | 4K sob limite de memória (5,7 s) e várias imagens em sequência (4,8 s) |
| Desempenho | Largura 1280: cerca de 0,5 a 0,6 s e 108 a 135 MB. Nativa: 1080p 1,0 s / 174 MB; 4K 3,8 a 4,0 s / 544 MB |
| Determinismo | Mesma entrada, mesma saída (1 imagem 1080p) |
| Robustez | Imagem uniforme, 1x1, tira 3000x8, 16 bits e alfa processadas; arquivo corrompido gera erro claro |
| Arquitetura | `diagnostics.py` (cerca de 1600 linhas) e `cli.py` (cerca de 1200) concentram o acoplamento |

## Corrigido na 2.1.1

| Problema | Antes | Depois |
|---|---|---|
| Alinhamento recusava a mesma cena com luz muito diferente | correlação 0,35 a 0,43 (limite 0,45) | contraste local; aceita com deslocamento correto |
| Alinhamento aceitava imagens diferentes | 2 de 36 pares | 0 de 36 pares |
| Alarme de desfoque em captura sem desfoque | pontuação 15,72, limite 15 | 15 a 22 é inconclusivo |
| "1% low" não via engasgos em exatamente 1% dos quadros | 58,8 FPS | mantido, mais `_mean_worst` = 20 FPS |

## Limitações que continuam

- O alinhamento só corrige translação: não corrige escala, rotação nem perspectiva. Aceitar um par não prova que
  a câmera era a mesma.
- A faixa 15 a 22 vem de 9 capturas de tela, a maioria quadros de vídeo, sem avaliação humana independente.
  Desfoque leve (sigma 0,6) pode cair nela.
- Nitidez depende da resolução de análise: a mesma imagem ampliada 2x marca 65 (severo).
- PNG tirado de vídeo comprimido é tratado como sem perdas; desfoque e banding podem vir da compressão.
- Nitidez exagerada fraca (25%) não é sinalizada na 2.1.0, e isso não foi alterado.
- A confiança continua heurística, não calibrada.

## Próximas fases propostas

1. Qualidade da entrada: detectar compressão e redimensionamento em PNG e reduzir a confiança.
2. Evidence Engine: cada número com método, região, parâmetros e limitações.
3. Calibração com avaliações humanas independentes.
4. Comparação com escala e perspectiva; depois, sequências de quadros.
