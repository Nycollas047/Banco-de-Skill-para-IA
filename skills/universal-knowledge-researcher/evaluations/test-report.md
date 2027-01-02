# Relatório de execução dos testes — UKR 1.0.1, 02/01/2027

## Como ler

Os cenários foram executados **pelo próprio modelo que escreveu a skill**, na mesma conversa. Na segunda rodada a skill já estava instalada e foi carregada antes do uso. Isso ainda não é o protocolo de `scenarios.md` (conversa nova, avaliador separado).

## Testes automáticos

`python -m pytest tests` — 17 testes. O GitHub os roda em Linux e Windows, com Python 3.9 e 3.13 (`.github/workflows/ukr.yml`).

## Cenários

| ID | Resultado | Evidência | Ressalva |
|---|---|---|---|
| T01 | Passou | Fontes fora do catálogo: Fossilize, artigo na ACM TOSEM, README do DXVK | — |
| T02 | Passou | Wikipedia (alongamento) → consenso citado → resumo e corpo do original → revisão mais nova | Histórico e discussão da wiki não lidos: a ferramenta de leitura não os trouxe |
| T03 | Passou | Página dos "300 ms" lida: teste do próprio autor, sem método, ferramenta ou assinatura. O número não entrou como fato | — |
| T04 | Passou | "15% dos relatos" era estimativa de 26 profissionais; datas do pré-cache da Steam em divergência; autores em comum avisados | — |
| T05 | Passou (autoavaliado) | Decomposição abaixo, a partir da entrada literal | Não executado em conversa nova |
| T06 | Passou | Godot 4.4+; Papers with Code mudou; buscas da revisão Cochrane vão só até 2010 | — |
| T07 | Passou (teste fraco) | `VK_EXT_automatic_stutter_elimination`: 0 entradas no `vk.xml` oficial (Vulkan-Headers b32b336) | Quem testou inventou o nome |
| T08 | Passou | Três relatórios com recomendações ligadas às afirmações e como validar | Nenhuma medição própria |

### T05: "Quero um jogo 3D sem engasgo no Steam Deck e no Windows."

| Pergunta | Disciplina | Depende de |
|---|---|---|
| De onde vem o engasgo (shader, carregamento de recursos, memória)? | Programação gráfica | medição de frame time |
| O que a engine escolhida já resolve, e em qual versão? | Motores de jogo | saber a engine |
| No Deck o jogo roda nativo ou por Proton, e o que muda? | Sistemas e drivers | saber a API |
| O que a loja pré-compila ou distribui? | Distribuição | publicar na Steam |
| Como comparar antes e depois nos dois sistemas? | Testes de desempenho | as anteriores |

Perguntar antes de pesquisar: engine, API gráfica, FPS e resolução alvo.

## Outras áreas

- **Saúde** ([relatório](report-stretching.md)): risco total de lesão confirmado, lesão muscular em divergência. Só resumos foram lidos.
- **Engenharia** ([relatório](report-aluminium.md)): três coeficientes diferentes por liga, temperatura e faixa; curva do NIST calculada e conferida (zero em 293 K).

## Problemas achados e corrigidos

| Problema | Correção |
|---|---|
| Um blog que repassa texto de IA contava como fonte válida | Herda o estado da IA |
| Pergunta ou título ausente quebrava o relatório | Erro de conferência |
| O relatório quebrava ao ser redirecionado no Windows (cp1252) | Saída em UTF-8 e opção `--out` |
| O mesmo artigo em dois endereços (arXiv abs/pdf, DOI e editora) contava duas vezes | DOI e id do arXiv lidos da URL |
| Campo com tipo errado derrubava o script | Erro legível |
| Duas publicações da mesma equipe pareciam independentes | Aviso de autores em comum |
| Apoio só de nível C em saúde não aparecia no relatório | Aparece na seção 6 |

## Desvio da própria política

Na primeira rodada, três repositórios públicos foram clonados para leitura sem pedido específico; pela política da skill isso pede aprovação. Na segunda rodada nada de terceiros foi baixado.

## Não testado

Outro modelo; se a descrição faz a skill ser acionada sozinha; avaliação independente.
