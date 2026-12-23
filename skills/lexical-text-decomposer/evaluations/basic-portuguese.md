# Avaliação: português básico e palavras repetidas

**Método:** execução manual do protocolo linguístico v1.1 com os textos abaixo. Sem dicionário externo. “Passou” significa que a saída observada preservou a fonte, incluiu cada ocorrência na ordem e reportou contagens coerentes.

## T1 — Frase básica

**Entrada**

```text
A inteligência artificial transforma a maneira como aprendemos.
```

**Comportamento esperado:** reproduzir a frase sem alteração; produzir oito linhas lexicais, incluindo as duas ocorrências do artigo; separar glossas lexicais da função contextual; registrar a ambiguidade morfológica de `aprendemos`; contar formas distintas sem diferenciar maiúsculas de minúsculas.

**Comportamento observado:** fonte reproduzida exatamente. As linhas foram numeradas `A`, `inteligência`, `artificial`, `transforma`, `a`, `maneira`, `como`, `aprendemos`. Classes e glossas foram atribuídas por ocorrência. A análise marcou `como` como elemento relativo de modo, com variação terminológica entre gramáticas, e `aprendemos` como presente ou pretérito perfeito do indicativo, primeira pessoa do plural.

**Resultado:** **PASS** — 8 ocorrências, 7 formas distintas, 1 grupo de pontuação (`.`), 0 definições lexicais incertas; fonte completa.

## T2 — Repetições

**Entrada**

```text
Ela viu a ave, e ela viu o ninho.
```

**Comportamento esperado:** manter as nove ocorrências em ordem; não colapsar `Ela/ela` nem as ocorrências repetidas de `viu`; contar formas distintas sem diferença de caixa.

**Comportamento observado:** sequência listada: `1 Ela; 2 viu; 3 a; 4 ave; 5 e; 6 ela; 7 viu; 8 o; 9 ninho`. `Ela` e `ela` foram contadas como a mesma forma distinta, enquanto suas duas posições permaneceram separadas. A vírgula e o ponto foram registrados como dois grupos.

**Resultado:** **PASS** — 9 ocorrências, 7 formas distintas (`ela`, `viu`, `a`, `ave`, `e`, `o`, `ninho`), 2 grupos de pontuação, 0 definições incertas; fonte completa.
