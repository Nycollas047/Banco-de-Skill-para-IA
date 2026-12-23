# Metodologia

## Preserve

Modo padrão. Mantenha comportamento observável, conteúdo, fidelidade visual/sonora e compatibilidade. Se não houver ganho demonstrável ou a medição for inconclusiva, descreva a hipótese em vez de declarar vitória. Uma alteração com regressão funcional não passa, ainda que seja mais rápida.

## Balanced

Use apenas quando a pessoa definir limites de diferença aceitável (por exemplo, tolerância numérica, latência ou qualidade visual). Registre o limite antes de comparar. Não deduza autorização para reduzir fidelidade a partir da palavra “otimizar”.

## Constrained Hardware

Registre hardware, orçamento e margem para sistema operacional, drivers e outros processos. Reduza pressão e movimentação de dados primeiro. Mantenha recursos e elementos essenciais da experiência. Se a meta exigir tradeoff de qualidade, solicite uma decisão específica.

## Uma hipótese por mudança

1. Identifique o caminho quente e o trabalho que ele realmente faz.
2. Formule uma causa verificável, como “a mesma busca é repetida para cada item”.
3. Escolha uma mudança que preserve entradas, saídas e efeitos observáveis.
4. Teste a semântica antes de comparar custo.
5. Repita a mesma carga e ambiente para baseline e candidato.
6. Examine mediana, dispersão, casos de cauda e cada orçamento separadamente.
7. Aceite, rejeite ou marque inconclusivo com base nas evidências.

Prefira eliminar trabalho redundante e melhorar algoritmo, layout e movimentação de dados antes de micro-otimizações. Paralelismo, SIMD e caches podem aumentar memória, sincronização ou potência; meça a troca.
