# Relatório de testes — IFA 0.1

Execução local em 2026-12-24, Linux x86_64, Python 3.15.3.

- `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider`: **29 passaram**.
- Inclui varredura de 100 mil arquivos, colisões, caracteres acentuados, links simbólicos, operações com manifesto, rollback após alteração/substituição e recuperação de movimentação interrompida.
- `quick_validate.py intelligent-file-architect`: skill válida.
- CLI `python -m ifa --help`: comandos disponíveis carregados.
- Build de wheel sem dependências de runtime: concluído.

Os testes executados aqui validam o núcleo no Linux. Windows e macOS ainda precisam de execução nativa antes de declarar compatibilidade verificada. Cobertura de watchers, indexação SQLite e arquivamento anual não se aplica ao MVP, pois esses módulos ainda não existem.
