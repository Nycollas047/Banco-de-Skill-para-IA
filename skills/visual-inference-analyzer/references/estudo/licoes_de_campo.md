# Lições de campo

Erros reais, da VIA e de agentes que a usaram, e o que mudou por causa deles. Leia antes de confiar numa leitura parecida.

## Carrinho vs IA (low-poly, WebGL, 44 capturas de 5 etapas, agente Gemini, dezembro de 2026)

O que deu certo: o agente mediu que o farol alto mudava só 0,08% da tela, corrigiu, e a etapa seguinte mediu 3,76%. O jogo melhorou muito.

| O que escapou | Por que | O que mudou |
|---|---|---|
| Na etapa 3, a malha do terreno caiu de 360 para 200 divisões e surgiu um borrão escuro no gramado ao longo da pista. O relatório disse "contraste idêntico" | a média da tela quase não mudou | `--compare-dirs` lista **onde mudou**: ali, "escureceu 23%, baixo à direita" |
| Na etapa 4, 6 das 11 cenas de referência não foram capturadas de novo, entre elas chuva, neve e neblina | nada cobrava | `workspace.py` compara com a lista da etapa 00 |
| Na neve, o gramado continua verde vivo | a VIA não sabe o que é neve | regra 1 do SKILL.md: olhar a imagem inteira |
| Cinco pastas soltas, capturas em três lugares, duas comparações com nomes parecidos | cada etapa inventou sua estrutura | `workspace.py` |

O borrão tem causa **provável**: a cor do terreno é gravada por vértice, e com vértices mais afastados a cor do asfalto vaza para a grama.

| Leitura errada da VIA | Causa | Correção |
|---|---|---|
| "Compressão" em 4 PNG sem perda | passo a cada 2 pixels, provavelmente do sombreamento em grupos de 2x2 da GPU, que também cai na fase de 8 | com esse padrão, só uma grade forte conta (5.9.0) |
| Faixas em 41 das 44 capturas, 36 como graves | faces planas e degraus de 1 nível em área clara | escada repetida e alinhada (5.8.0); 1 nível só alerta em área escura (5.9.0) |

## Digimon World: Reloaded (vídeo comprimido)

| Erro | Correção |
|---|---|
| `contact` negou 2 de 11 sombras nítidas | procura a mancha em qualquer direção (5.6.1) |
| câmera da fábrica anunciada como 40 graus; tirando uma marca, vai de 24 a 66 | estado `weak` e proibição de citar (5.8.0) |

## Regras que saíram daqui

1. Teste em captura real cedo: cenas montadas não têm os padrões de uma GPU de verdade.
2. Um número igual não prova uma imagem igual.
3. O que não foi capturado não foi conferido.
4. Quando a ferramenta errar, escreva aqui, com a causa e a versão que corrigiu.
