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
| 1c. Roupa | mesmo movimento com roupa justa e larga | não começou | perna coberta já é marcada (etapa 5); a comparação justa × larga precisa de vídeo novo |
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

### Chão e horizonte (etapa 1, trecho 403,5–406,6 s)

Grade em perspectiva, horizonte e altura de quadril e pés nas duas tomadas do salto na mesa (`chao.py`, marcas em `tomadas/parkour_mesa.json`).

| Conferência | Resultado |
|---|---|
| acompanhar o chão quadro a quadro | 0 passos perdidos, erro mediano 0,11–0,13 px |
| distância pelo tronco × distância pelo pé no piso (quadros 169 e 173) | 6,1 × 5,9 m e 5,8 × 5,6 m |
| pé mais baixo quando está no chão | entre −0,04 e 0,00 m |
| horizonte: só pelas retas × com duas alturas conhecidas | 54,8% × 51,2% da altura (foi usado o segundo) |

Supostos, não medidos: pessoa de 1,70 m, mesa de 0,72 m, lente de 0,81 larguras, câmera nivelada, piso plano.
A altura no ar vale pela distância estimada pelo tamanho do tronco; não há conferência independente dela.
A grade é desenhada por cima da mesa e dos bancos (não há oclusão). Outras tomadas do vídeo precisam de marcas próprias.

### Manequim com malha humana (31/12)

Escolha: malha base do MPFB (só os dados CC0), deformada em `malha.py`. TopoFit, Auto Character Retopo e openclare
refazem a malha de um modelo 3D que já existe, e aqui só há pontos de vídeo; TopoPot e RetopoFlow são correção manual.
Conferido: poses sintéticas (cotovelo, ombro, quadril, joelho, tronco) e quadros do parkour, a olho. Não conferido:
outras roupas, outras pessoas e vídeos, poses extremas. Falta o usuário escolher qual manequim fica como padrão.

## Confiança por membro (etapa 2, primeira versão)

Cada braço e perna recebe `estimado`, `baixa_confianca` (com motivo: pulo, comprimento, modelos discordam, troca de
lados) ou `nao_sei` (encoberto, fora do quadro). Os pontos crus não mudam.

No parkour 398-418 (3088 membro-quadro): 49% estimado, 7% baixa confiança, 44% não sei; 39% servem para velocidade.
Contra os 68 membros já julgados por um agente (não pelo usuário): 6 dos 7 errados foram marcados (5 como não sei,
1 como baixa confiança) e 1 passou; 21 dos 61 certos também foram marcados (17 não sei, 4 baixa). A marcação é
cautelosa: cerca de um terço dos acertos fica de fora. Amostra pequena, um vídeo; os limites não foram validados em outro.
As trocas de perna da mulher andando (q586-593) foram conferidas a olho.

## Contato (etapa 3, primeira versão)

Pé ou mão: `apoiado` (parado e com superfície: mesa marcada ou chão calibrado), `parado` (superfície não
identificada; é só candidato a apoio), `solto` ou `nao_sei`. "Parado" é medido contra o que está logo abaixo da
ponta (fluxo óptico fora do corpo), em trechos de 4 quadros ou mais.

Contra uma anotação do assistente, a olho, feita antes do detector (`gabaritos/parkour_398-418/contato.json`):
mãos apoiadas achadas em 19 de 19 quadros, alarme falso em 5 de 17; pés em 6 de 8, alarme falso em 3 de 10. Os
8 falsos saíram como `parado`, nenhum como `apoiado` (mão ou pé quase imóvel no ar). O contorno da mesa foi
subido 1,5% depois de ver os nós dos dedos caírem acima dele, então os nomes "mesa" não são teste independente.
Um vídeo só; sem conferência do usuário.

## Revisor (`revisor.py`, instruções em `revisor/INSTRUCOES.md`)

Um agente sem contexto julgou 24 quadros do parkour 398-418 (`gabaritos/parkour_398-418/revisor_*.json`), sem ver o
que o programa marcou. Pegou 6 de 6 erros plantados e concordou com a anotação de apoio do assistente em 36 de 36
casos comparáveis (22 de mãos, 14 de pés, por quadro). Contra o programa, ponta a ponta:

- `apoiado`: 9 de 9 confirmados; `solto`: 35 de 35 confirmados.
- `parado`: 12 apoios reais e 17 alarmes falsos. O anel amarelo sozinho não vale como apoio.
- Membros `estimado`: 63 certos, 1 errado. `baixa_confianca`: 2 errados, 5 certos.

Depois dessa rodada as folhas mudaram (limpo e com linhas no mesmo tamanho, sombras clareadas, lupas fixas em cinco
momentos, regra para junta no lugar errado). A versão nova ainda não foi usada por um revisor.

## Câmera e lente (etapa 4, parcial)

`camera.py` separa trechos parada, mexendo e rápida pelo deslocamento do fundo. No vídeo do usuário (S24+,
ultra-angular, 32 s): parada em 0-4,6 s, 16,7-25 s e 26,1-32,5 s; a passagem rápida para a sala em 11,2-12,4 s.
`lente.py`: em 4 bordas retas com resíduo de até 0,5 px (quadros 30 e 630), a flecha ficou entre 0,2 e 1,2 px. A
distorção que curva retas não pede correção neste vídeo. O esticamento de perspectiva nas bordas continua e não foi
medido. Vídeo em pé passa a ter as vistas ao lado. 

## Grade obrigatória e câmera inclinada (31/12)

Sem `--chao` o programa não roda. Na sala do vídeo do usuário: 6 juntas do piso → lente equivalente a 32 mm (não é a
ultra-angular; pode ter sido gravado em 1x), câmera 18,7° para baixo, a 1,46 m, ladrilho de 0,47 m (com 1,70 m de
altura suposta). A grade cai sobre as juntas. De 12,4 a 32,5 s há grade; de 0 a 12,4 s (porta) está declarado sem
grade: piso quase todo escondido e pés fora do quadro.

Dois erros achados no teste e corrigidos: com a câmera inclinada a profundidade muda da cabeça aos pés (o corpo agora
é um plano vertical a uma distância horizontal); agachado ou sentado o tronco encurta na tela e a distância passa a
vir do pé no piso. Deitado não há altura de quadril nem de centro de massa.

## Curvas de um salto (etapa 6, primeira versão)

Nos dois pulos do usuário (17,6 e 19,3 s): voo de 0,33 e 0,37 s; `g` medido 11,6 e 11,2 m/s² (18% e 14% acima de
9,81). A margem é larga: num pulo de uns 10 cm, 1 cm de erro já muda o `g` em cerca de 10%. A conferência testa a
ordem de grandeza da escala, não a precisão. No salto na mesa (apoio das mãos) deu 15,9 e o programa recusou.
Os trechos no ar foram achados pelo programa e conferidos a olho em tiras de quadros.

## Multidão (etapa 8a, primeira versão, 31/12)

Vídeo de Shibuya (480p, terceiros), três trechos curtos calibrados pelas pessoas, um deles também pelas listras.

| Trecho | Duração | Seguidas | Câmera estimada | Olhando quadro a quadro |
|---|---|---|---|---|
| de costas (7,9–9,55 s) | 1,6 s | 13 | 2,2 m | duplicatas, caixas que pulam, um esqueleto estourado |
| faixa larga (9,75–10,45 s) | 0,7 s | 7 | 2,1 m | principais estáveis; uma troca de número |
| de perfil (12,95–13,8 s) | 0,85 s | 7 | 2,4 m | principais estáveis |

Na faixa larga, o horizonte pelas pessoas e o ponto de fuga das listras concordaram (giro de 0,1°). A altura do quadril
ficou entre 0,71 e 1,01 m na mediana de cada pessoa. O pé em 0 m é por construção (`pe_no_chao`), não é medida.
Falta: tirar trilhas duplicadas e esqueletos estourados, e o usuário avaliar.

## Auditoria dos vídeos entregues e motor físico (31/12)

- Corrigido: manequim virado para a câmera (78 quadros-pessoa na caminhada, 118 na luta), corte falso ao ligar o DLSS,
  quadros repetidos na leitura de câmera. Testes: 98 passam.
- Em aberto, por gravidade: cavaleiro não detectado na luta; troca de identidade entre as duas figuras; profundidade
  ruidosa na vista de lado; velocidade e contato calculados sobre quadros repetidos (124 de 327 na caminhada).
- Motor físico (simulador): **não** por enquanto. Camada leve de plausibilidade (comprimento de osso, joelho,
  velocidade) é a candidata, só marcando suspeitas, sem alterar o dado observado. Aguarda o OK do usuário.

## Coerência da marcha e cavaleiro na luta (31/12)

Feito: pernas trocadas desfeitas, filtro de pulos de profundidade, "alvo" declarado e `coerencia.py` (experimental).
Aberto: pernas do cavaleiro na luta (não usar como movimento), viés das pernas para a frente, quadros visíveis sem
esqueleto, silhueta de "perna coberta" aparecendo no cavaleiro (falta conferir se é alarme falso).

## Calibragem pela VIA (regra permanente, 31/12)

Toda rodada confere os pontos pelos pixels (`testemunha.py`). Mudança de rastreio só conta como melhora se também
não piorar essa conferência, além de olhar o vídeo. Teste da mão: ver README. Aberto: corpo em vídeo de jogo.

## Primeira pessoa (etapa 8b, 31/12, primeira versão)

Feito num trecho: câmera, mãos (modelo + pixels), tênis marcados e corpo **inferido** com erro medido (ver README,
"Primeira pessoa"). Falta: detectar mãos e pés sem marcação manual; estimar a inclinação da câmera pela imagem;
usar o antebraço visível para o cotovelo; ombros quando o corpo está inclinado; testar em outros trechos.

## Manequim padrão (31/12, pedido do Nyck)

Feito (`esqueleto.py`): esqueleto de tamanho fixo, perfis realista/anime/cartoon sobre a mesma malha, deformação
híbrida e BVH. É a base do descritor genérico (etapa 7). Falta: abrir o BVH num programa de animação, dedos,
posição no espaço (pulo), e o anime.

## Anime (etapa 8c, 31/12)

Primeira versão: `conferir_marcas.py` e `tomadas/anime_amv.json` (números no README). Falta: avaliação do Nyck, inclinação
da câmera, mais trechos e o caso do corte que a varredura não vê.

## Ida e volta na garagem (31/12, vídeo do usuário)

Feito: sinal do "acordo tela × 3D" corrigido para a vista de frente; conferência dos pés contra a grade do piso
(92 de 92 no pé da frente, erro mediano 8 cm); altura dos pés e vista de lado na distância de cada ponto;
desenho em palito com vistas (`palito3d`). Aberto: o 3D do modelo dobra o joelho de quem vem de frente. Falta: um trecho andando de lado (joelho) e conferir a malha nas
viradas, que a VIA já marca.

## Pós-processamento (31/12, experimental)

Feito: `pos_processo.py` (clipe inteiro, BVH antes/depois), andar sintético e vídeo da garagem. Aberto: dobra do
joelho no balanço achatada em vista de frente (testar com vídeo de lado), rotação da cabeça, abrir o BVH num
programa de animação, câmera em movimento.

## Minecraft (etapa 7, primeira versão, 01/01)

Feito: `minecraft.py` exporta para Bedrock e Horizon, com prévia refeita a partir do pacote. Aberto: abrir no jogo,
gravar a tela e extrair de novo para comparar (o ciclo previsto na fase 6).

Lições do vídeo do zumbi para a captura, em ordem:

1. Feito: contato dos pés pelos pixels do sapato. Falta conferir contra anotação à mão e decidir se vira padrão na garagem.
2. Feito: aviso em destaque quando VIA, coerência ou contato não medem nada.
3. Feito: assimetria dos joelhos (era ponto marcado fora do lugar).
4. Achar sozinho o trecho de atuação (hoje o fim do trecho foi decidido a olho).
5. Zumbi como segundo perfil de estudo: assimetria, balanço do tronco e mão pendurada no descritor.

## Comando único, modo livre e rosto (01/01)

Feito: `capturar.py` (achar, trecho, tudo), `rosto.py`, `mod.py`, `previa_mod.py`. Aberto: abrir no jogo; levar o olhar do
vídeo para o mod; rosto de perfil; sobrancelhas no boneco; duas pessoas no mesmo plano (pega a maior).

## Próximas etapas

```
detectar → corpo → chão → confiança → contato → curvas → Minecraft → VIA
```

Feito, em teste: várias pessoas e cortes, modelo de pontos comparado às cegas, manequim em volumes, close e meio corpo, chão no salto na mesa.

1. **Chão e horizonte**: grade e altura de pés e quadril. Primeira versão feita; falta o usuário avaliar.
2. **Confiança por braço e perna**: troca de lados e pulos estranhos. Primeira versão feita (`confianca.py`);
   falta o usuário avaliar.
3. **Contato**: pé ou mão apoiado no chão ou na mesa. Primeira versão feita (`contato.py`); falta o usuário avaliar.
4. **Câmera e tomadas**: demais cenas e lente. Trechos de câmera, lente, vídeo em pé e chão com câmera inclinada feitos.
5. **Roupa e acessórios** (prioridade alta). Primeira versão feita (`roupa.py`): perna coberta e trilha do tecido.
   Aberto: braço sob manto, escudo e arma, cabelo, roupa justa × larga; falta o usuário avaliar.
6. **Curvas de um salto**: ângulos, velocidade, preparação, voo e queda. Primeira versão feita (`curvas.py`); falta o usuário avaliar.
7. **Descritor genérico → Minecraft → comparar.**
8. **Outros estilos**: multidão (primeira versão feita), primeira pessoa, anime.
9. **Entrar na VIA**: só com testes aprovados e o OK do usuário.

**Depois da etapa 8** (pedido do usuário): caça aos bugs, calibragem e problemas de observação usando a própria VIA,
incluindo como o membro se encaixa no corpo quando o sistema não o detecta. Já anotado para essa rodada:

- troca de brilho (DLSS ligando) é contada como corte e parte a pessoa em duas trilhas;
- câmera que gira em volta da luta aparece como "parada";
- na luta, a identidade passa do chefe para o cavaleiro;
- frente e costas trocam em parte dos quadros; braços somem atrás de ombreira e escudo;
- a cabeça é corrigida em profundidade em quase todo quadro visto de costas;
- pé mostra 0,00 m no alto do salto; pessoa deitada flutua na vista de lado.

Material que ajuda (gravado pelo usuário): trecho curto, câmera parada, pés no quadro, de frente e de lado (etapas 3 e 6);
o mesmo movimento com roupa justa e larga (etapa 5). Pendências antigas que seguem valendo: definir os números de
aprovação e fazer O-1 a O-3; nas mãos, usar o detector de palma no lugar da busca em grade.
