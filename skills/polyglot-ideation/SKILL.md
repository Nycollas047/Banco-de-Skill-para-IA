---
name: polyglot-ideation
description: >-
  Raciocina um problema em vários idiomas, junta as ideias de cada um, funde as
  repetidas e escolhe quais aplicar no projeto. Multilingual ideation: generate
  ideas in several languages, merge, select and apply. Use quando o usuário
  pedir ideias, alternativas ou caminhos para um projeto, quiser pensar em
  outros idiomas, ou quando as sugestões estiverem repetitivas.
---

# Polyglot Ideation

Versão 1.0

## Como as partes se encaixam

```
problema + critérios ──▶ rodadas por idioma ──▶ registro de ideias ──▶ seleção ──▶ aplicar e testar
                         (gerar sem julgar)     (fundir repetidas)     (notas)     (no projeto)
                                                       │
                                                 scripts/ideas.py (ordena e mede o que cada rodada trouxe)
```

## Passos

1. **Problema e critérios, antes de gerar.** Uma frase sobre o problema, as restrições e 2 a 4 critérios com peso. Critério escolhido depois das ideias vira justificativa.
2. **Escolher 2 a 4 idiomas além do usuário,** cada um com um motivo ligado ao assunto (onde há muita produção sobre o tema, onde o usuário vai publicar). Prefira idiomas em que você é forte.
3. **Rodadas.** A primeira no idioma do usuário (base). Depois uma por idioma: escreva o problema nele e gere de 3 a 6 ideias nele, sem reler as rodadas anteriores e sem julgar. Guarde o termo original quando ele disser algo que a tradução perde.
4. **Fundir.** Mesmo mecanismo é a mesma ideia, ainda que com outras palavras: marque `duplicate_of`.
5. **Conferir.** Faça contas, fatos e viabilidade no seu idioma mais forte. Ideia que depende de um fato não conferido fica marcada como hipótese.
6. **Escolher.** Dê notas de 1 a 5 por critério. Escolha poucas; diga por que as outras ficaram de fora.
7. **Aplicar.** Para cada escolhida: o que muda no projeto, o primeiro passo e como saber se funcionou.

## Regras

- **O idioma é uma lente para variar as ideias, não a opinião de um povo.** Não escreva "os japoneses fazem assim" sem uma fonte que diga isso.
- **Um modelo só não são várias pessoas.** As rodadas não são independentes de verdade. Com o OK do usuário, rodadas em agentes separados isolam melhor.
- **Mais rodadas dão mais ideias em qualquer idioma.** Para saber se o idioma ajudou, use a rodada de controle (abaixo).
- Responda no idioma do usuário; o termo original vai entre parênteses.

## Resposta

Curta: as 3 ideias escolhidas, cada uma com rodada de origem e primeiro passo. A tabela completa só se o usuário pedir.

## Registro e medição

Use o registro quando forem muitas ideias ou quando o usuário quiser saber se valeu a pena. Modelo em `evaluations/example-shader.json`.

```
python scripts/ideas.py validate registro.json
python scripts/ideas.py report registro.json --top 3
```

**Rodada de controle:** repita a rodada no idioma do usuário (`role: "control"`), pedindo ideias novas. Se os outros idiomas não trouxerem mais ideias exclusivas e bem avaliadas que o controle, o ganho veio de insistir, não do idioma. Diga isso.

## O que a pesquisa indica

- Pedir respostas em vários idiomas aumentou a variedade em comparação com outras técnicas ([Wang et al., EMNLP 2025](https://arxiv.org/abs/2505.15229)). O estudo mediu diversidade de respostas, não qualidade de ideias de projeto.
- Obrigar o modelo a raciocinar num idioma fora da preferência dele pode derrubar a precisão, sobretudo em idiomas com poucos dados ([estudo](https://arxiv.org/html/2505.17407v1)). Por isso o passo 5.
