# Avaliação: inglês, japonês, texto longo e code-switching

**Método:** execução manual do protocolo linguístico (v1.1–v1.2). As glossas são sínteses do modelo, sem consulta a dicionário externo.

## T1 — Inglês com sentidos ambíguos

**Entrada**

```text
They can fish near the bank.
```

**Comportamento esperado:** analisar em inglês; classificar cada ocorrência em contexto; registrar sentidos relevantes de `can`, `fish` e `bank` sem substituir a definição lexical por uma única interpretação contextual.

**Comportamento observado:** sequência completa `They; can; fish; near; the; bank`; `can` foi classificado como auxiliar modal, `fish` como verbo na forma base e `bank` como substantivo. A análise contextual anotou leituras lexicais alternativas de `bank` e uma leitura menos provável de `can fish`, sem afirmar que a frase as resolve. O ponto final foi mantido à parte.

**Resultado:** **PASS** — 6 ocorrências, 6 formas distintas, 1 grupo de pontuação; fonte completa.

## T2 — Japonês sem espaços

**Entrada**

```text
猫が魚を食べる。
```

**Comportamento esperado:** segmentar de acordo com unidades lexicais japonesas, manter a ordem e classificar partículas segundo a gramática japonesa.

**Comportamento observado:** segmentação `猫 | が | 魚 | を | 食べる`; classes e glossas model-based identificaram dois substantivos, duas partículas (marcador de sujeito e objeto) e um verbo. O texto original permaneceu sem alterações; `。` foi separado como pontuação. A convenção de segmentação foi informada.

**Resultado:** **PASS** — 5 ocorrências, 5 formas distintas, 1 grupo de pontuação, 0 definições lexicais incertas; texto completo.

## T3 — Parágrafo extenso e numeração contínua

**Entrada**

```text
Quando o texto aumenta, cada ocorrência continua importante. Palavras repetidas permanecem na ordem original e recebem entradas separadas. Uma mesma forma pode ter sentidos ou classes diferentes. A análise deve explicar essas diferenças, preservar as ambiguidades e informar quais partes foram processadas.
```

**Comportamento esperado:** emitir uma linha lexical para cada uma das 42 ocorrências, numerar sem saltos, manter a repetição de `e` e não alegar definições externas verificadas.

**Comportamento observado:** definições foram identificadas como sínteses model-based. A tabela completa abaixo manteve os tokens na ordem da fonte:

| Pos. | Palavra | Significado lexical | Classe gramatical |
| ---: | --- | --- | --- |
| 1 | Quando | No momento ou período em que | Conjunção subordinativa temporal |
| 2 | o | Marca um referente definido | Artigo definido, masculino singular |
| 3 | texto | Conjunto de palavras que forma uma mensagem escrita ou falada | Substantivo, masculino singular |
| 4 | aumenta | Torna-se maior ou mais extenso | Verbo |
| 5 | cada | Todos os elementos considerados individualmente | Determinante distributivo |
| 6 | ocorrência | Ato ou instância de acontecer | Substantivo, feminino singular |
| 7 | continua | Permanece ou prossegue | Verbo |
| 8 | importante | De valor ou relevância | Adjetivo |
| 9 | Palavras | Unidades de uma língua com forma e função lexical ou gramatical | Substantivo, feminino plural |
| 10 | repetidas | Que ocorrem mais de uma vez | Adjetivo/particípio, feminino plural |
| 11 | permanecem | Continuam a estar ou existir | Verbo |
| 12 | na | Contração equivalente a “em a” | Preposição + artigo definido |
| 13 | ordem | Disposição ou sequência de elementos | Substantivo, feminino singular |
| 14 | original | Que pertence à origem ou não foi copiado | Adjetivo |
| 15 | e | Liga elementos coordenados | Conjunção coordenativa aditiva |
| 16 | recebem | Obtêm ou passam a ter | Verbo |
| 17 | entradas | Itens registrados numa lista ou conjunto | Substantivo, feminino plural |
| 18 | separadas | Colocadas ou mantidas à parte | Adjetivo/particípio, feminino plural |
| 19 | Uma | Um elemento não especificado | Artigo indefinido, feminino singular |
| 20 | mesma | Idêntica, sem diferença relevante | Determinante/adjetivo, feminino singular |
| 21 | forma | Configuração ou modo de apresentação | Substantivo, feminino singular |
| 22 | pode | Ter capacidade ou possibilidade | Verbo auxiliar modal |
| 23 | ter | Possuir ou apresentar | Verbo no infinitivo |
| 24 | sentidos | Significados ou interpretações | Substantivo, masculino plural |
| 25 | ou | Introduz uma alternativa | Conjunção coordenativa alternativa |
| 26 | classes | Grupos de elementos com características comuns | Substantivo, feminino plural |
| 27 | diferentes | Que não são iguais | Adjetivo, plural |
| 28 | A | Marca um referente definido | Artigo definido, feminino singular |
| 29 | análise | Exame ou estudo detalhado | Substantivo, feminino singular |
| 30 | deve | Expressa obrigação ou expectativa | Verbo auxiliar modal |
| 31 | explicar | Tornar algo compreensível | Verbo no infinitivo |
| 32 | essas | Indica entidades próximas no discurso | Determinante demonstrativo, feminino plural |
| 33 | diferenças | Características que distinguem coisas | Substantivo, feminino plural |
| 34 | preservar | Manter sem alteração ou perda | Verbo no infinitivo |
| 35 | as | Marca referentes definidos | Artigo definido, feminino plural |
| 36 | ambiguidades | Possibilidades de mais de uma interpretação | Substantivo, feminino plural |
| 37 | e | Liga elementos coordenados | Conjunção coordenativa aditiva |
| 38 | informar | Dar conhecimento de algo | Verbo no infinitivo |
| 39 | quais | Pergunta ou identifica quais elementos | Determinante interrogativo, plural |
| 40 | partes | Porções ou elementos de um todo | Substantivo, feminino plural |
| 41 | foram | Auxilia a formar a voz passiva | Verbo auxiliar, pretérito perfeito, 3.ª pessoa plural |
| 42 | processadas | Submetidas a uma operação ou tratamento | Particípio, feminino plural |

A análise contextual registrou “foram processadas” como construção passiva; os seis grupos de pontuação em ordem foram registrados como `,`, `.`, `.`, `.`, `,`, `.` (duas vírgulas — após “aumenta” e após “diferenças” — e quatro pontos finais).

**Resultado:** **PASS** — 42 ocorrências, 41 formas distintas, 6 grupos de pontuação, 0 definições lexicais incertas; parágrafo completo. *(Nota de revisão v1.2: corrigida a contagem de grupos de pontuação registrada anteriormente como 4 para 6, alinhada à fonte.)*

## T4 — Code-switching e pontuação contígua

**Entrada**

```text
O deploy falhou de novo?!
```

**Comportamento esperado:** preservar a mistura de português e empréstimo técnico em inglês (`deploy`) usando coluna de idioma; manter `de` e `novo` como ocorrências separadas na tabela e registrar a locução adverbial na análise contextual; contar `?!` como um único grupo contíguo de pontuação.

**Comportamento observado:** sequência completa `1 O [pt]; 2 deploy [en/empréstimo técnico]; 3 falhou [pt]; 4 de [pt]; 5 novo [pt]`. A análise contextual indicou “de novo” como locução adverbial equivalente a “novamente” e classificou `deploy` como substantivo usado como empréstimo do inglês em contexto de software. `?!` foi registrado como um único grupo contíguo de pontuação.

**Resultado:** **PASS** — 5 ocorrências, 5 formas distintas, 1 grupo de pontuação (`?!`), 0 definições lexicais incertas; fonte completa.
