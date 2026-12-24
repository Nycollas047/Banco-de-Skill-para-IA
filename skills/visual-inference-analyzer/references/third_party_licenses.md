# Licenças de terceiros

Lidas dos metadados dos pacotes instalados em um ambiente limpo (2026-12-24). A skill não redistribui
nenhum deles: o usuário os instala pelo próprio gerenciador de pacotes.

| Pacote | Versão testada | Licença declarada | Uso |
|---|---|---|---|
| NumPy | 2.5.3 e 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | obrigatório |
| Pillow | 13.0.0 | MIT-CMU | obrigatório |
| pytest | 9.1.1 e 9.2.0 | MIT | só testes |

`pyproject.toml` não fixa versões. Dependências transitivas do pytest não foram listadas (não vão para a
execução). Toda dependência nova deve entrar aqui antes de ser usada.
