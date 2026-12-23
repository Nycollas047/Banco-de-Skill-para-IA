# Análise de memória

Avalie RAM e VRAM separadamente. Registre baseline, pico, estabilidade temporal e orçamento com folga para o SO, drivers e processos concorrentes.

Procure alocações por frame/iteração, cópias, buffers superdimensionados, duplicação de assets, retenção após uso, fragmentação, leaks, paginação e transferências entre CPU/GPU. Diferencie pico transitório de crescimento persistente. Use heap profiler ou ferramentas da engine quando disponíveis; o RSS amostrado pelo helper é apenas uma aproximação do conjunto de processos visível e pode perder picos curtos.

Não maximize memória livre por princípio. Cache, pool e pré-alocação podem reduzir CPU e transferências ao custo de RAM. Compare custo da memória retida com o trabalho e a energia que ela evita, e mantenha um limite explícito. Reduzir alocação não prova ausência de leak nem menor energia.

Para VRAM, use ferramentas da plataforma/engine e informe o escopo: dispositivo total, processo, recurso ou render target. Sem telemetria disponível, marque VRAM como indisponível; não copie o valor de RAM nem estime a partir do tamanho dos assets.
