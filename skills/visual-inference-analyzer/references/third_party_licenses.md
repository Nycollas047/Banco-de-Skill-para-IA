# Licenças de terceiros

Lidas dos metadados dos pacotes instalados em um ambiente limpo (2026-12-24). A skill não redistribui
nenhum deles: o usuário os instala pelo próprio gerenciador de pacotes. A única exceção são as tabelas de cor abaixo.

| Pacote | Versão testada | Licença declarada | Uso |
|---|---|---|---|
| NumPy | 2.5.3 e 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | obrigatório |
| Pillow | 13.0.0 | MIT-CMU | obrigatório |
| pytest | 9.1.1 e 9.2.0 | MIT | só testes |

PyYAML (MIT, declarado pelo projeto; não testado nesta versão) só é importado se `--goals` receber um
arquivo `.yaml`; não é requisito.

`pyproject.toml` não fixa versões. Dependências transitivas do pytest não foram listadas (não vão para a
execução). Toda dependência nova deve entrar aqui antes de ser usada.

## Programas externos opcionais

| Programa | Versão testada | Licença | Uso |
|---|---|---|---|
| FFmpeg (`ffmpeg`, `ffprobe`) | 6.1.1 | LGPL 2.1+ ou GPL, conforme a compilação (a testada usa `--enable-gpl`) | `--video`; `--audio` fora de WAV; `--replay-render` (usa o `libx264`, GPL, da instalação; a VIA não distribui o binário) |

É chamado como processo separado; a skill não o inclui nem o redistribui.
Usado também por `--audio` para formatos que não sejam WAV PCM/float.

## Métodos e constantes de referência

| O quê | Origem | Observação |
|---|---|---|
| Medida de loudness | recomendação ITU-R BS.1770 | implementação própria em NumPy |
| Constantes para recalcular a ponderação K em outras taxas | as publicadas no libebur128 (MIT) | só os números; nenhum código copiado |

## Dados redistribuídos

| Arquivo | Origem | Licença |
|---|---|---|
| `scripts/via/visualization/_lut_data.py` | tabelas viridis, plasma, inferno, magma e cividis geradas do matplotlib 3.11.2 | [matplotlib](licenses/matplotlib-LICENSE.txt) |

Só os valores RGB são copiados; o matplotlib não é dependência. `gray`, `diverging` e `orientation` são próprios.

O espaço de cor OKLab (Björn Ottosson, publicado em domínio público e também sob MIT) é usado em
`analyzers/harmony.py`: implementação própria em NumPy com as constantes publicadas.
