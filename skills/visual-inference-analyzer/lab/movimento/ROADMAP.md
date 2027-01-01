# Roadmap

Objetivo: extrair movimento de vídeo para animar e dar comportamento a bonecos 3D de jogos e projetos animados.

| Etapa | Situação |
| --- | --- |
| Achar trechos e capturar corpo e rosto | feito, experimental |
| Clipe único, limpeza e poses editáveis | feito, experimental |
| Agente revisor | feito, experimental: acha erro (4 de 4 plantados, em 3 rodadas), mas dosa mal a correção |
| Banco com descrição | feito: 8 clipes, 4 gestos e 4 receitas próprios; crescer com o uso |
| Ações ao mesmo tempo, colisão, pé preso, medidas | feito, experimental |
| Câmera inclinada do jogo | feito para ver e aconselhar; captura de cima testada só a 18,7° |
| Árvore de decisão com mistura | feito; falta conferir no jogo |
| Minecraft Bedrock / Horizon | feito; cada versão precisa ser aberta no jogo |

## Próximas

0. Agente: responder **onde a mão está** e o código achar os ângulos (cinemática inversa), em vez de somar graus.

1. Conferir no jogo: passagens, passo que segue a velocidade, morte e a velocidade real de cada mob.
2. Camadas pela árvore: gesto disparado por estado do jogo (hoje a receita já traz o instante do gesto).
3. Câmera de cima: testar captura entre 30° e 60° e com perspectiva de câmera próxima.
3. Mais clipes no banco: pular, girar no lugar, subir, sentar, susto.
4. Exportar para outros motores (BVH ou glTF a partir do clipe).
5. Mãos (a esfera já mede a direção da palma), pés e coluna dobrável no rig.
6. Entrar no pacote da VIA: só com testes aprovados e OK do Nyck.
