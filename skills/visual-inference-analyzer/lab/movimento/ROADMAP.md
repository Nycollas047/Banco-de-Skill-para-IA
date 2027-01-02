# Roadmap

Aberto a contribuições: [CONTRIBUIR.md](CONTRIBUIR.md).

Objetivo: extrair movimento de vídeo para animar e dar comportamento a bonecos 3D de jogos e projetos animados.

| Etapa | Situação |
| --- | --- |
| Achar trechos e capturar corpo e rosto | feito, experimental |
| Clipe único, limpeza e poses editáveis | feito, experimental |
| Agente revisor | feito, experimental: acha erro (4 de 4 plantados, em 3 rodadas), mas dosa mal a correção |
| Banco com descrição | feito: 8 clipes, 4 gestos e 4 receitas próprios; crescer com o uso |
| Rosto: expressão, manequim lado a lado, mistura com o corpo | feito, experimental; 1 pessoa real com boa luz, falta vídeo com neutro |
| Personagem de blocos (corpo e rosto) | feito, experimental: 4 vídeos gerados por IA, um só personagem |
| Ações ao mesmo tempo, colisão, pé preso, medidas | feito, experimental |
| Câmera inclinada do jogo | feito para ver e aconselhar; captura de cima testada só a 18,7° |
| Árvore de decisão com mistura | feito; falta conferir no jogo |
| Minecraft Bedrock / Horizon | feito; cada versão precisa ser aberta no jogo |

## O que melhorar, em ordem (caça aos bugs de 01/01/2027)

| Prioridade | O que | Por quê |
| --- | --- | --- |
| P0 | descobrir o que o mod 1.6 fez no Minecraft | deu errado em 01/01 e o jogo teve de ser reinstalado; causa não apurada. Faça cópia dos mundos antes de testar qualquer mod |
| P0 | ver um modelo menos capaz usar o kit | o Gemini não conseguiu com o mod pronto; `pedir` foi feito para isso e ainda não foi visto com ele |
| P0 | gravações reais com gabarito (movimento medido por outro programa, ou captura pronta com licença livre) | os erros em graus de hoje vêm de personagem 3D filmado por câmera simulada; em gente de verdade não há número. **Parada por falta de quem ajude a gravar** |
| P1 | juntar duas câmeras, de frente e de lado, do mesmo movimento | cada vista é cega para metade dos ângulos; junta, uma cobre a outra |
| P1 | rastrear blocos mais depressa (meio segundo por quadro hoje) | 10 s de vídeo levam 2 minutos |
| P1 | `blocos` com outro personagem, cores e textura | tudo foi feito com um zumbi só |
| P2 | o agente dizer onde a mão está e o código achar os ângulos | ele acha o erro, mas dosa mal a correção |
| P2 | corte entre planos parecidos, na varredura da VIA normal | dois cortes de um AMV passam; mudar o limite pede teste em mais vídeos |

## Próximas

- Personagem 3D (`corpo3d`): abrir também no Unity e no Unreal (Godot feito); medir tornozelo e ombro em vez de completar; testar `--tombo` num vídeo real com câmera torta.
- Paralaxe (`perspective.py --layers`, na VIA normal): testar num jogo 2D com camadas conhecidas.

- Rosto: trocar `expressao.py` pelo modelo de 52 expressões do Google quando o Nyck trouxer o arquivo (o formato do clipe não muda).
- Depois das mãos: fazer o sistema depender menos da capacidade do modelo que o usa.

0. Agente: responder **onde a mão está** e o código achar os ângulos (cinemática inversa), em vez de somar graus.

1. Conferir no jogo: o rosto novo (segunda geometria), a porta, passagens, passo que segue a velocidade, morte e a velocidade real de cada mob.
2. Camadas pela árvore: gesto disparado por estado do jogo (hoje a receita já traz o instante do gesto).
3. Câmera de cima: câmera do Reloaded medida (22° a 43°, por mapa); falta testar captura entre 30° e 60° e com câmera próxima.
3. Mais clipes no banco: pular, girar no lugar, subir, sentar, susto.
4. Exportar para outros motores (BVH ou glTF a partir do clipe).
5. Mãos e dedos no clipe: feito, experimental. Depois: pés, coluna dobrável e um boneco com dedos para onde o jogo aceitar.
6. Entrar no pacote da VIA: só com testes aprovados e números em gente de verdade.
