# HDR em vídeo: o que se mede e o que não se conclui

```bash
python3 scripts/analyze_visual_inference.py --video CLIPE --check-hdr --answer
python3 scripts/analyze_visual_inference.py --video CLIPE --check-hdr --hdr-samples 120   # acha picos mais curtos, demora mais
```

As amostras se espalham pela duração sem passar do último quadro. Um clipe com menos quadros que amostras é lido
quadro a quadro, pelo tempo real de cada quadro, também em taxa variável.

## Como as partes se encaixam

```
arquivo ─> etiquetas (curva, primárias, matriz, metadados) ─> é PQ ou HLG?
                                                             ├─ não: para aqui, sem nits
                                                             └─ sim: quadros espalhados pelo vídeo inteiro, na
                                                                profundidade original ─> R'G'B' ─> nits ─> medidas
```

O resto da análise de vídeo (movimento, repetição, rastro) continua em 8 bits e em valores codificados. As duas partes não se misturam.

## Medidas

| Campo | O que é | O que não é |
|---|---|---|
| `solid_peak_nits` | brilho do 0,1% mais claro do quadro mais claro | o que a tela mostra |
| `peak_nits` | o pixel mais claro de todos | confiável em vídeo comprimido: um único pixel pode saltar |
| `brightest_frame_average_nits` | média do quadro mais claro, como o MaxFALL | - |
| `over_203_pct`, `over_1000_pct` | área acima do branco SDR (203 nits) e de 1000 nits | nota de qualidade |
| `black_pct` | área abaixo de 0,05 nit | o preto da sua tela |
| `outside_srgb_pct` | cores que uma tela sRGB não mostra | abaixo de 0,2% pode ser só compressão |
| `little_headroom` | o brilho fica abaixo do dobro do branco SDR | prova de HDR falso: cena escura ou calma dá o mesmo |
| `declared` | metadados do arquivo (MaxCLL, tela de masterização, Dolby Vision, HDR10+) | verificação de que são verdadeiros |

## Armadilhas

1. **Vídeo SDR sobre HDR.** Comparativo "HDR ligado / desligado" do YouTube costuma ser SDR. A diferença entre as metades vem da filmagem ou da conversão. Não prova nada sobre HDR.
2. **Título não é etiqueta.** Um vídeo chamado "Dolby Vision" pode conter só PQ. Veja `declared`.
3. **Quadro salvo em JPEG perde a etiqueta** e fica lavado. Use a captura HDR original ou PNG de 16 bits com a etiqueta.
4. **Imagem HDR nos outros analisadores.** Preto, contraste, cor, faixas e halo usam limites feitos para SDR. Não compare com captura SDR.
5. **HLG não tem nits fixos.** Os valores são para a tela nominal de 1000 nits.

## Como foi conferido (28/12/2026)

| Conferência | Resultado |
|---|---|
| Barras sintéticas com nits conhecidos | erro de até 1% |
| Dois vídeos HDR reais, contra a biblioteca zimg | diferença abaixo de 0,1% no pico e na média; até 3% no 99,9% de um quadro quase preto |
| Vídeo que declara MaxCLL 839 e MaxFALL 39 | 887 e 38,6 com 120 quadros; 707 e 34,9 com os 24 padrão |
| Três trechos SDR convertidos para HDR e comprimidos | até 0,12% "fora do sRGB" (o certo é 0) e pico de até 331 (o certo é 203) |

**Não validado:** HLG real, Dolby Vision, HDR10+, captura HDR direta de um jogo e qualquer tela. Os limites saíram destes mesmos vídeos.
