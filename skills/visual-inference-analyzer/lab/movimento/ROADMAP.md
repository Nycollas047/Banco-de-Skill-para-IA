# Roadmap

Objetivo: extrair movimento de vídeo para animar e dar comportamento a bonecos 3D de jogos e projetos animados.

| Etapa | Situação |
| --- | --- |
| Achar trechos e capturar corpo e rosto | feito, experimental |
| Clipe único, limpeza e poses editáveis | feito, experimental |
| Agente revisor | feito, experimental: acha erro (4 de 4 plantados, em 3 rodadas), mas dosa mal a correção |
| Banco com descrição | feito: 8 clipes próprios; crescer com o uso |
| Árvore de decisão com mistura | feito; falta conferir no jogo |
| Minecraft Bedrock / Horizon | feito; cada versão precisa ser aberta no jogo |

## Próximas

0. Agente: responder **onde a mão está** e o código achar os ângulos (cinemática inversa), em vez de somar graus.

1. Conferir no jogo: passagens, passo que segue a velocidade, morte e a velocidade real de cada mob.
2. Camadas: tronco de um clipe com pernas de outro (atacar andando).
3. Mais clipes no banco: pular, girar no lugar, subir, sentar, susto.
4. Exportar para outros motores (BVH ou glTF a partir do clipe).
5. Mãos (a esfera já mede a direção da palma), pés e coluna dobrável no rig.
6. Entrar no pacote da VIA: só com testes aprovados e OK do Nyck.
