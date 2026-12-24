# Arquitetura

IFA 0.1 separa inspeção, planejamento e mutação. O scanner emite metadados em fluxo; o classificador só usa extensão; o organizador produz um plano; e `OperationManager` centraliza criação, movimentação, manifesto e rollback.

```mermaid
flowchart LR
  CLI --> Environment
  CLI --> Scanner --> Classifier
  Scanner --> Organizer --> Plan
  CLI --> OperationManager
  Scaffolder --> OperationManager
  OperationManager --> Safety[Path and integrity checks]
  OperationManager --> Manifest[JSONL operation manifest]
  OperationManager --> Filesystem
```

O núcleo usa Python 3.10+ e biblioteca padrão. O comportamento básico é portátil. Não há serviço permanente, watcher, dependência de GPU ou chamada externa.

Os perfis de diretório ativos estão em `src/ifa/profiles/`. Os JSONs em `policies/` documentam políticas propostas; o runtime 0.1 ainda não carrega esses arquivos como configuração.

## Limites do MVP

- A inspeção é sob demanda. Não há indexação SQLite nem monitoramento nativo.
- A classificação não lê conteúdo e deixa extensões desconhecidas sem mover.
- `organize --apply` agrupa por categoria sem renomear o arquivo.
- Movimentação usa hard links no mesmo filesystem para garantir que o destino não seja sobrescrito. Filesystems sem suporte, volumes diferentes e locks que impeçam a operação resultam em falha registrada; não há fallback de cópia.
- Arquivamento periódico, perfis configuráveis aplicados pelo runtime e adaptadores nativos pertencem às próximas fases.
