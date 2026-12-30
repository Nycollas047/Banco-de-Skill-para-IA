# Intelligent File Architect (IFA)

IFA é uma skill e um pacote Python multiplataforma para organizar arquivos com planejamento visível, movimentações sem sobrescrita, manifesto e rollback. A versão 0.1 é deliberadamente metadata-first e funciona sob demanda, sem serviço permanente.

## Requisitos

- Python 3.10 ou mais recente.
- Biblioteca padrão para o runtime. `pytest` é opcional para desenvolvimento.
- O filesystem precisa permitir hard links para executar movimentos e scaffolds; caso contrário a operação falha sem substituir o destino.

## Instalação local

```sh
python -m pip install -e .
```

## Uso

```sh
ifa environment ./MinhaPasta
ifa scan ./MinhaPasta
ifa plan ./MinhaPasta
ifa organize ./MinhaPasta                 # apenas mostra o plano
ifa organize ./MinhaPasta --apply         # aplica movimentos seguros
ifa rename ./MinhaPasta                   # plano de normalização de nomes
ifa rename ./MinhaPasta --apply           # normaliza sem inventar descrição/data
ifa structure ./MinhaPasta --profile personal
ifa structure ./MinhaPasta --profile personal --apply
ifa structure ./MinhaPasta --profile custom --from-json ./pastas.json --apply
ifa rollback ./MinhaPasta op-<id>
ifa undo ./MinhaPasta                     # desfaz a última execução inteira
ifa undo ./MinhaPasta --skip-failed       # deixa o que não volta e passa adiante
ifa organize ./MinhaPasta --recursive     # também tira arquivos das subpastas (cuidado)
ifa plan ./MinhaPasta --map ../mapa.json  # pasta escolhida arquivo por arquivo ("." mantém)
ifa organize ./MinhaPasta --map ../mapa.json --apply
ifa recover ./MinhaPasta                  # reconcilia operações interrompidas
ifa scaffold python ./NovoProjeto --name "Novo Projeto"
ifa scaffold rust ./outro-projeto --name "outro-projeto"
```

O plano agrupa arquivos conhecidos em pastas como `Documents`, `Images`, `Code` e `Archives`. Arquivos desconhecidos, links, arquivos ocultos (por padrão), conflitos e arquivos dentro de diretórios protegidos são preservados. O comando `rename` oferece uma etapa separada de limpeza conservadora de nomes. Os JSONs em `policies/` são exemplos de política para evolução; a configuração efetiva da 0.1 está descrita em `docs/security.md` e nos perfis empacotados.

Numa pasta de projeto de código (`.git`, `package.json`, `pyproject.toml`, `SKILL.md` e semelhantes), `organize` e `rename` não mudam nada, e subpastas que são projetos ficam como estão. `--allow-project` libera, por sua conta e risco. A detecção usa essa lista de marcadores; um projeto sem nenhum deles não é reconhecido.

Cada raiz organizada recebe `.ifa/operations.jsonl`. O rollback requer o ID de operação e confirma SHA-256 e identidade do arquivo antes de alterar qualquer caminho. O rollback de um arquivo criado pelo scaffolder remove apenas aquele arquivo se ele continuar byte a byte igual e com a mesma identidade do que foi criado.

## Skill do Codex

`SKILL.md` contém o fluxo de trabalho da skill. As regras de segurança estão em [docs/security.md](docs/security.md), a arquitetura e limites em [docs/architecture.md](docs/architecture.md), e a evolução prevista em [docs/roadmap.md](docs/roadmap.md).

Resultados da suíte e do benchmark local: [docs/test-report.md](docs/test-report.md) e [docs/performance-report.md](docs/performance-report.md).

## Desenvolvimento

```sh
python -m pip install -e '.[test]'
python -m pytest
```

Todos os testes criam árvores temporárias. Não aponte testes para pastas pessoais reais.
