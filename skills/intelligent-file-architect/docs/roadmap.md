# Roadmap

## 0.1 implementado

- Detecção básica de ambiente e limites de nome quando a plataforma expõe essa informação.
- Scanner recursivo de metadados em lotes de entradas, sem seguir links simbólicos.
- Classificação por extensão, plano de organização e aplicação opcional.
- Operações centralizadas, manifesto, colisão sem sobrescrita e rollback validado por hash.
- Templates versionados iniciais para Python e Rust.
- Testes isolados para invariantes principais.

## 0.2 proposto

- Arquivamento civil/fiscal/letivo com políticas explícitas de atividade, pendências e permanência.
- Índice SQLite opcional, incremental e limitado a metadados.
- Perfis personal/corporate/education/church/software/custom carregados de políticas validadas.
- Recuperação assistida de operações interrompidas e relatório de auditoria.

## 1.0 proposto

- Adaptadores nativos de monitoramento opcional em Windows, Linux e macOS.
- Catálogo ampliado e versionado de scaffolds.
- Medições de desempenho em ambientes de referência, sem metas universais arbitrárias.
- Auditoria de segurança e matriz de compatibilidade real em cada plataforma suportada.

Os itens futuros não são anunciados como implementados pelo CLI atual.
