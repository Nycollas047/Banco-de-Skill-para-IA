# Avaliação: polissemia e ambiguidade gramatical

**Método:** execução manual do protocolo linguístico v1.1. As definições são sínteses do modelo, não verbetes externos. A avaliação distingue incerteza sobre a leitura contextual de incerteza sobre a definição lexical.

## T1 — Palavra polissêmica

**Entrada**

```text
O banco fica perto do banco.
```

**Comportamento esperado:** dar sentidos convencionais relevantes de `banco` sem atribuir arbitrariamente um sentido diferente a cada ocorrência; preservar ambas; observar que a frase não resolve se se trata de instituição financeira ou assento. Tratar `do` como uma forma contraída no inventário, explicando sua composição quando útil.

**Comportamento observado:** as posições 2 e 6 receberam glossas lexicais com os sentidos de instituição financeira e assento indicados como alternativas. A análise contextual registrou que a frase não decide entre eles. `do` permaneceu uma ocorrência escrita, com análise interna `de + o` na morfologia.

**Resultado:** **PASS** — 6 ocorrências, 5 formas distintas, 1 grupo de pontuação, 0 definições lexicais incertas; polissemia mantida sem inventar desambiguação.

## T2 — Ambiguidade morfológica e sintática

**Entrada**

```text
Vimos o homem com o telescópio.
```

**Comportamento esperado:** manter seis ocorrências; identificar as leituras verbais possíveis de `vimos`; distinguir a definição lexical de `com` das duas ligações sintáticas possíveis do sintagma `com o telescópio`.

**Comportamento observado:** sequência: `1 Vimos; 2 o; 3 homem; 4 com; 5 o; 6 telescópio`. `Vimos` foi identificado como forma de `ver`, primeira pessoa do plural, presente do indicativo ou pretérito perfeito. A análise contextual registrou tanto “vimos usando o telescópio” quanto “o homem que estava com o telescópio”. Nenhuma leitura foi declarada certa sem contexto adicional.

**Resultado:** **PASS** — 6 ocorrências, 5 formas distintas, 1 grupo de pontuação, 0 definições lexicais incertas; ambiguidades morfológica e de ligação sintática explícitas.
