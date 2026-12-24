# Relatório de desempenho — IFA 0.1

## Varredura local

Benchmark de 100.000 arquivos vazios `.txt`, criado em diretório temporário, sem abrir conteúdo:

| Medida | Resultado |
| --- | ---: |
| Arquivos encontrados | 100.000 |
| Tempo de varredura | 9,551 s |
| Pico de alocações Python rastreadas | 451.215 bytes |
| Pico de RSS do processo | 18.898.944 bytes |

Ambiente: Linux x86_64, Python 3.15.3, filesystem temporário local. O `tracemalloc` ficou ativo durante a varredura e afeta o tempo. O RSS inclui o processo inteiro e não é uma medição isolada do scanner. Os números descrevem esta execução, não uma meta universal nem uma comparação entre plataformas.

Reproduza a medição com:

```sh
PYTHONPATH=src python tests/performance/benchmark_scan.py
```

O benchmark não mede hash, movimentação, indexação SQLite, monitoramento, contenção de disco ou arquivos em volumes remotos. Nenhum arquivo real do usuário é usado.
