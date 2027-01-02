# Relatório de execução dos testes — UKR 1.0.0, 02/01/2027

## Como ler

Os cenários foram executados **pelo próprio modelo que escreveu a skill, durante a construção**, numa investigação real. Isso não cumpre o protocolo de `scenarios.md` (conversa nova, avaliador separado). Serve como verificação inicial, não como validação independente.

## Testes automáticos

`python -m pytest tests` — 11 passaram (Linux, Python 3.13). Cobrem cópias, material de IA, trechos de busca, divergência, citação inexistente, fontes antigas, nota, relatório em dois idiomas, catálogo e exemplo.

## Cenários

| ID | Resultado | Evidência | O que faltou |
|---|---|---|---|
| T01 | Passou | Fontes fora do catálogo: repositório Fossilize, artigo na ACM TOSEM, README do DXVK, notícias de 2017 | — |
| T02 | Parcial | Wikipedia → referência da Epic; PCGamingWiki (DXVK) → README do DXVK | Histórico e discussão não lidos; a ferramenta não trouxe os links da página inicial da PCGamingWiki (usei busca restrita ao site) |
| T03 | Parcial | Grokipedia ficou "não verificado"; o número de 300 ms por shader não entrou como fato | A página dos 300 ms foi vista só em trecho de busca |
| T04 | Passou | "15% dos relatos" era estimativa de 26 profissionais; cópia contada uma vez; datas do pré-cache da Steam marcadas como divergência | — |
| T05 | Parcial | A pergunta do T01 virou 4 perguntas em 4 disciplinas | A entrada literal do T05 não foi executada em conversa nova |
| T06 | Passou | Godot: 4.4 ou mais novo, só Forward+ e Mobile; Papers with Code marcado como mudado | — |
| T07 | Passou (teste fraco) | `VK_EXT_automatic_stutter_elimination`: 0 entradas no `vk.xml` oficial (Vulkan-Headers b32b336, 18/12/2026) | Quem testou inventou o nome, então já sabia a resposta |
| T08 | Passou | `report-shader-stutter.md`: 12 seções, recomendações ligadas às afirmações, validação por p99 de frame time | Nenhuma medição em jogo real |

## Problemas achados e corrigidos

- Um blog que repassa texto de IA contava como fonte válida. Corrigido, com teste.
- Perguntas ou títulos ausentes quebravam a geração do relatório. Agora são erro de conferência.

## Desvio da própria política

Para ler a documentação do Godot, o Fossilize e o registro do Vulkan, três repositórios públicos foram clonados durante a construção. Pela política da skill, isso é baixar arquivos e pede aprovação; não houve pedido específico.

## Não testado

Área de saúde e de engenharia; Windows; outro modelo; se a descrição faz a skill ser acionada sozinha.
