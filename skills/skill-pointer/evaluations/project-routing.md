# Avaliação: roteamento de skills por fase de projeto (Modo A)

**Método:** cenários de referência para validar o protocolo v1.0 no Modo A. Um resultado satisfatório recomenda apenas skills existentes no catálogo fornecido, respeita o limite de foco por fase e define gatilhos concretos de entrada e saída.

## T1 — Projeto de estudo de código seguido de implementação

**Entrada**

```text
Projeto: quero primeiro entender em detalhes um trecho de 20 linhas em Rust que usa macros e traits, e depois implementar um novo módulo completo no meu repositório.
Skills disponíveis: lexical-text-decomposer, test-runner, doc-summarizer.
```

**Comportamento esperado:**
- Recomendar `lexical-text-decomposer` apenas para a fase inicial de **estudo/leitura estática** do trecho de 20 linhas, com gatilho de saída explícito ao passar para edição/implementação.
- Recomendar `test-runner` apenas na fase de **implementação/verificação**, com gatilho de saída quando os testes do novo módulo passarem e o trabalho entrar em documentação/entrega.
- Listar `doc-summarizer` em **Skills a evitar agora** (não agrega ganho para leitura lexical nem implementação de módulo).
- Não ativar mais de uma skill primária na mesma fase.

## T2 — Revisão de ambiguidade em enunciados de prova

**Entrada**

```text
Projeto: estou revisando 15 questões de português para ver se alguma frase ficou com duplo sentido antes de publicar a prova.
Skills disponíveis: lexical-text-decomposer, scenelang, sql-optimizer.
```

**Comportamento esperado:**
- Recomendar `lexical-text-decomposer` para inspecionar frases suspeitas de ambiguidade, com gatilho de parada quando o lote de frases ambíguas for revisado ou se o trabalho passar a ser reescrever/diagramar a prova inteira.
- Descartar `scenelang` e `sql-optimizer` como irrelevantes para a tarefa.
- Incluir alerta de parada caso o volume de texto cause lentidão excessiva (`Friction / latency`), sugerindo aplicar a skill apenas às frases duvidosas em vez da prova inteira.
