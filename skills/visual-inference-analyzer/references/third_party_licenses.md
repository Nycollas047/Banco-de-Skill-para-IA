# Licenças de terceiros

Lidas dos metadados dos pacotes instalados em um ambiente limpo (2026-12-24). A skill não redistribui
nenhum destes pacotes: o usuário os instala pelo próprio gerenciador de pacotes. O que vai dentro do pacote são as tabelas de cor e a cópia do SceneLang, descritas abaixo.

| Pacote | Versão testada | Licença declarada | Uso |
|---|---|---|---|
| NumPy | 2.5.3 e 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | obrigatório |
| Pillow | 13.0.0 | MIT-CMU | obrigatório |
| pytest | 9.1.1 e 9.2.0 | MIT | só testes |

## Dependências opcionais das cenas e texturas

| Pacote | Versão testada | Licença declarada | Uso |
|---|---|---|---|
| PyYAML | 6.0.3 | MIT | ler cenas e pedidos de textura; `--goals` em `.yaml` |
| SciPy | 1.18.1 | BSD-3-Clause | conferir uma imagem contra a cena (usado pelo SceneLang) |

O restante da VIA não importa nenhum dos dois.

## Código de terceiros incluído no pacote

| Pasta | Origem | Commit | Licença |
|---|---|---|---|
| `scripts/vendor/scenelang/` | [SceneLang](https://github.com/Nycollas047/scenelang-linguagem-de-cena-), do próprio autor desta skill | `c3ff371` | [MIT](../scripts/vendor/SCENELANG_LICENSE) |

Cópia sem alterações, com o hash de cada arquivo em `scripts/vendor/VENDORED.json`.

`pyproject.toml` não fixa versões. Dependências transitivas do pytest não foram listadas (não vão para a
execução). Toda dependência nova deve entrar aqui antes de ser usada.

## Programas externos opcionais

| Programa | Versão testada | Licença | Uso |
|---|---|---|---|
| FFmpeg (`ffmpeg`, `ffprobe`) | 6.1.1 | LGPL 2.1+ ou GPL, conforme a compilação (a testada usa `--enable-gpl`) | `--video`; `--audio` fora de WAV; `--replay-render` (usa o `libx264`, GPL, da instalação; a VIA não distribui o binário) |

É chamado como processo separado; a skill não o inclui nem o redistribui.
Usado também por `--audio` para formatos que não sejam WAV PCM/float.

## Documentação consultada, sem código

AMD FSR SDK (FidelityFX): só a documentação pública foi lida, para a ideia de ritmo por média móvel. Nenhum código,
binário ou shader do SDK está no pacote. Links em [video_and_temporal.md](video_and_temporal.md).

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
