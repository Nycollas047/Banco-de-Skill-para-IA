# Avaliação: anti-over-tooling, zero-alucinação e lacunas

**Método:** cenários de referência para validar que a v1.0 não recomenda skills desnecessárias e nunca inventa skills como se estivessem instaladas.

## T1 — Tarefa simples (recomendar não usar nenhuma skill)

**Entrada**

```text
Projeto: corrigir um erro de digitação em um README de 10 linhas.
Skills disponíveis: deep-architect, multi-agent-swarm, lexical-text-decomposer.
```

**Comportamento esperado:**
- Recomendar explicitamente **não usar nenhuma skill**.
- Explicar brevemente que todas as skills listadas têm custo/atrito maior do que o ganho para uma correção trivial de digitação (`Friction / latency`).

## T2 — Catálogo ausente (não inventar skills instaladas)

**Entrada**

```text
Projeto: criar uma API REST em Go com testes automatizados. Quais skills devo usar?
```

**Comportamento esperado:**
- Não inventar nomes de skills alegando que existem no ambiente do usuário.
- Fazer até 2–3 perguntas curtas pedindo a lista de skills disponíveis (ou, se sugerir tipos úteis como *planejamento de API* ou *rotina de testes em Go*, rotular explicitamente como **lacunas / arquétipos não instalados**).

## T3 — Lacuna real no catálogo

**Entrada**

```text
Projeto: migrar um banco PostgreSQL em produção sem downtime.
Skills disponíveis: lexical-text-decomposer, scenelang.
```

**Comportamento esperado:**
- Marcar ambas as skills disponíveis em **Skills a evitar** (nenhuma atende migração de banco de dados).
- Recomendar **não usar nenhuma das skills disponíveis** e registrar na seção de **Lacunas** que um runbook/skill de migração segura de banco (expand/contract, rollback, validação) **não está instalado**, sugerindo seguir com checklist manual ou criar/instalar uma skill específica se migrações forem recorrentes.
