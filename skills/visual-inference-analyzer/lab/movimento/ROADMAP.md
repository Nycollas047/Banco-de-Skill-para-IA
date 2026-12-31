# VIA Movimento: roadmap de testes

Atualizado em 31/12/2026.

**Objetivo:** medir movimento em vídeo e gerar um descritor genérico, independente de rig ou engine.
**Pergunta da pesquisa:** o que o modelo acrescenta além dos números que o código já mede?

**Prioridade alta: roupa e acessórios.** Escondem juntas e o erro se espalha para tudo que vem depois.

## Como o fluxo se encaixa

```
vídeo → correções (tempo, repetidos, cortes, câmera) → rastreio com confiança → corpo genérico
      → ângulos, velocidade, contatos → leitura do modelo → descritor → Minecraft → comparar
```

## Fases

Estados: **feito**, **feito em parte**, **não começou**.

| Fase | O que testar | Estado | O que se sabe |
| --- | --- | --- | --- |
| 0. Piloto | mão, 7,3 s | feito | 220 quadros rastreados; o autor conferiu a esfera contra a mão |
| 0b. Ambiente de pose | modelo de corpo em CPU | feito | roda; custos abaixo |
| 1. Viabilidade do corpo | clipe de pessoa e personagem de jogo | feito em parte | pessoa (32 s, celular): acompanha de pé, correndo, andando e no chão, conferido a olho. Dark Souls III: reprovado para ângulos |
| 1b. Mão filmada | mesmo gesto, câmera parada e em movimento | não começou | |
| 1c. Roupa | mesmo movimento com roupa justa e larga | não começou | |
| 2. Correções | tempo, repetidos, cortes, câmera | feito em parte | repetidos e tempo real tratados; câmera e cortes não |
| 3. Corpo genérico | limites de juntas | não começou | |
| 3a. Saída visual | vídeo, folha, dados, esfera | feito em parte | mão aprovada a olho; corpo ainda não |
| 4. Métricas | ângulos, velocidade, contatos | feito em parte | ângulos e giro existem, sem gabarito; contatos não |
| 5. Leitura | o modelo lê as curvas, com e sem a esfera | não começou | |
| 6. Ciclo Minecraft | reproduzir, gravar, extrair de novo | não começou | antes: listar o que o rig descarta |
| 7. Estilo e jogo | exagero, resposta ao botão, física | não começou | |
| 8. Integração na VIA | entrar no pacote | não começou | testes aprovados e OK do autor; o pacote está em 200 de 200 arquivos |

**Áudio (depois):** reaproveitar a medição de áudio e o `av_sync` da VIA; trilhas separadas; "indeterminado" permitido.

## Antes de dizer que uma fase passou

Trocar cada critério por número: erro em relação ao tamanho do corpo, janela em quadros e confiança mínima.
As tolerâncias partem do ruído medido num trecho parado.

## Testes de oclusão artificial (planejados, fase 1)

Partem de um clipe **limpo**, para haver com o que comparar. Ainda não estão implementados.

| Teste | Como | Mede |
| --- | --- | --- |
| O-1 | retângulo opaco sobre pulso ou cotovelo por 15 a 20 quadros | a junta vira baixa confiança? quanto o erro se espalha? |
| O-2 | máscara irregular sobre quadris e joelhos | o mesmo, nas pernas |
| O-3 | 30% de quadros repetidos e 1 corte inseridos | os repetidos saem da conta e a curva volta à original? |

Contar tanto as oclusões que passaram sem aviso quanto os bloqueios indevidos. O retângulo não imita capa em
movimento, então o teste com roupa de verdade (1c) continua necessário.

## Resultados de 31/12/2026

Conferidos a olho em quadros de amostra. Não há gabarito, então nenhum deles é medida de precisão.

| Vídeo | O que se viu |
| --- | --- |
| Pessoa, 974 quadros, 32 s, lente ultra-angular, arquivo 478×850 | esqueleto acompanha quase o vídeo todo; 3 quadros sem detecção; na corrida os joelhos alternam |
| mesmo vídeo, começo | pés fora do quadro: joelhos marcados como não confiáveis |
| mesmo vídeo, braços | cotovelos quase sempre marcados como não confiáveis |
| mesmo vídeo, trecho com a câmera andando | os números misturam câmera e corpo |
| mesmo vídeo, rolando no chão | partes erradas, inclusive em quadros marcados como `estimado` |
| Dark Souls III, 4 s de costas | frente e costas trocadas em parte dos quadros; braços não servem |

### Várias pessoas, esporte, primeira pessoa e animação

`varios.py`, um trecho de cada vídeo. "Com alguém" é a fração de quadros com pelo menos um esqueleto aceito;
não quer dizer que ele esteja certo, nem que todas as pessoas foram achadas.

| Trecho | Com alguém | Com `estimado` | O que se viu |
| --- | --- | --- | --- |
| Parkour sobre mesa, 20 s | 75% | 40% | acompanha o salto com o tronco deitado; até 4 pessoas juntas; close do rosto fica sem esqueleto |
| Cruzamento com multidão, 16 s | 39% | 13% | de dezenas de pessoas, no máximo 3 juntas; na vista aérea, nenhuma; altura abaixo de ~110 px quase sempre falha |
| AMV de anime, 20 s | 24% | 8% | pega alguns momentos de corpo inteiro; há esqueletos grosseiramente errados |
| Parkour em primeira pessoa, 10 s | 10% | 1% | tudo o que foi aceito era a sombra de quem grava |

Modo `mao` na primeira pessoa (7 s): nenhum quadro `estimado`, 366 de 420 sem detecção, e um falso positivo numa
câmera de segurança.

Custo desses trechos: de 80 a 230 s cada, com pico de até 3,2 GB (720p a 60 quadros/s).

Custo em 2 núcleos de CPU: 32 s de vídeo levaram cerca de 90 s, com pico de 2,7 GB de memória. Falta processar em
janelas para baixar a memória.

## Um estilo de vídeo de cada vez

Ordem atual: **parkour** primeiro; os outros estilos esperam.

### Parkour, detector trocado (mesmo trecho de 20 s, 600 quadros)

| Medida | MediaPipe | YOLOX-Tiny |
| --- | --- | --- |
| Quadros com algum esqueleto | 75% | 94% |
| Quadros com `estimado` | 41% | 41% |
| Cortes percebidos | 0 | 8 |

Antes, o mesmo número passava de uma pessoa para outra entre tomadas no mesmo lugar; a regra de corte por pico
resolveu neste trecho. A confiança não melhorou: `estimado` exige quadril, joelhos e tornozelos à vista, e no
salto quase sempre uma perna se esconde.

### Parkour, modelo de pontos comparado às cegas

24 quadros de um clipe de 20 s, julgados por um agente que não sabia qual modelo desenhou cada esqueleto. Seis
membros foram tirados do lugar de propósito; ele marcou 5 como errados e 1 como "não dá para ver".

| Membros julgados (sem os plantados) | `full` | `heavy` |
| --- | --- | --- |
| certos | 49 | 61 |
| errados | 40 | 7 |
| não dá para ver | 6 | 23 |
| errados entre os que o programa dava como vistos | 8 de 50 | 1 de 44 |

A maior parte da diferença vem de uma única tomada com o rosto perto da câmera (9 quadros): `full` 32 erros,
`heavy` 4. Nos outros 15 quadros (corpo e salto): `full` 8 erros, `heavy` 3.

Limites da medida: um clipe, metade dos quadros escolhida onde os modelos mais discordam (não é taxa de erro do
vídeo), um só julgador, que é um modelo, e nada sobre profundidade. **O autor ainda não conferiu as folhas.**
Custo por esqueleto em 2 núcleos: 25 ms `full`, 107 ms `heavy`. `varios.py` passa a usar `heavy`; `movimento.py`
continua com `full`.

No clipe inteiro, com `heavy`: quadros com algum esqueleto de 94% para 98%; com `estimado`, de 41% para **33%**,
porque ele assume menos que viu uma perna. A chave e o julgamento do agente estão em `gabaritos/parkour_398-418/`.

### Enquadramento: close e meio corpo

A tomada com o rosto perto da câmera era a que mais errava: a caixa só tem cabeça e ombros, e o modelo de pontos
encaixava um corpo inteiro pequeno em cima do rosto. Agora, quando a caixa encosta na borda de baixo, o recorte vem
do detector de rosto e tronco (que calcula o corpo para além do quadro), e um esqueleto que não chega ao fim da
caixa é recusado. Cada pessoa leva um plano: `close`, `meio corpo`, `corpo inteiro` ou `longe`. O que está fora do
quadro não é desenhado.

No trecho de 20 s, conferido a olho em quadros de amostra: a tomada em close passou a ter cabeça e ombros no lugar.
Quadros com algum esqueleto: de 586 para 600 (não diz que estão certos). Fora do close, só 5 quadros mudaram.
Não testado: close de costas ou com o rosto escondido (o detector não acha; vale a regra antiga de recusa), corte
pelos lados ou por cima, e outros vídeos. A comparação às cegas não foi refeita depois desta mudança.

## Próximos passos

1. Regravar um trecho curto com a câmera parada e o corpo inteiro no quadro, pés incluídos, de frente e de lado.
2. Definir os números de aprovação e fazer O-1 a O-3 nesse trecho.
3. Compensar a câmera e processar em janelas. Em primeira pessoa, o movimento da câmera é o próprio sinal.
4. Parkour: confiança por membro em vez de por pessoa; escolher um salto e tirar as curvas dele.
5. Mãos: usar o detector de palma no lugar da busca em grade.
