# Validação e relatório

Teste primeiro o contrato e as saídas do programa. Use a mesma carga e ambiente para comparar baseline e candidato, com várias repetições. Separe regressão funcional de variação de desempenho. Sem critério de tolerância fornecido, não aprove degradação intencional.

## Campos do relatório

### Diagnóstico

- Problema e localização no código.
- Causa provável e evidência que a sustenta.

### Estado original

- Energia (J), RAM, VRAM, CPU e tempo, cada um como **medido**, **estimado** ou **indisponível**.
- Hardware, sistema, ferramenta, workload, build/configuração e número de execuções.

### Otimização proposta

- Mudança e justificativa.
- Benefício esperado, custo adicional, risco e validação.

### Resultado

- Mesmas medidas do baseline, diferença percentual quando calculável, mediana e variação.
- Resultado funcional/visual e critérios utilizados.

### Conclusão

- Melhoria comprovada, estimada ou inconclusiva.
- Regressões, limitações de medição e caminho de rollback.

Use “indisponível” quando não há telemetria. Não preencha campos com zero para significar desconhecido. Os valores JSON do runner são medições do helper; não equivalem a uma análise de equivalência funcional. Anexe a saída original para tornar o resultado auditável.
