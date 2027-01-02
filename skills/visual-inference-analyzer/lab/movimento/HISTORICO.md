# Histórico da VIA Movimento

Tudo o que foi medido, tentado e corrigido até 01/01/2027. Nomes de arquivos de estudos antigos estão agora em `legado/`.
Comandos que aparecem aqui podem ter mudado: o jeito atual é o [COMO-USAR.md](COMO-USAR.md).

## Mãos, pedido em palavras e o mod que deu errado (01/01/2027)

- **Mod 1.6 no jogo do Nyck: deu errado.** As animações estavam lá, mas ele teve de desinstalar o jogo. Causa não apurada.
- **O Gemini não conseguiu** criar, editar, orientar nem montar a árvore a partir do mod. Motivo provável, visto no arquivo: animação de 930 KB numa
  linha só, uma chave por quadro, sem clipe editável, sem menu e sem guia. Agora: `pedir`, `mudar`, `kit`, e a animação sai só com as chaves que fazem
  falta, um canal por linha.
- **Mãos:** na mão do manequim, 111 de 120 leituras deram a pose certa entre 5 (aberta, punho, apontar, garra, dois dedos), girada até 35°. No vídeo da mão do Nyck
  (220 quadros) a dobra de cada dedo, a virada e a pinça batem a olho. O modelo de pontos lê mão reta com dedos 10 a 25% fechados; desconta-se 12%.
- Depois (ideia do Nyck): as duas mãos saíram da malha humana do MakeHuman (CC0), com osso em cada dedo. No mesmo teste, 118 de 120. Saem em `.glb`
  com ossos e animação; o arquivo relido fica a menos de 2 mm da nossa malha. Não foi aberto em programa de animação.
- Erro corrigido: sem vídeo, a mão direita era desenhada espelhada, com o polegar do lado errado. Agora há teste.
- Meia dobra é lida pior que dedo todo aberto ou fechado. Polegar quase fechado lê fechado. Mão de costas vale menos.
- Bug antigo: clipe de corpo com rosto medido saía com o nome "rosto_expr_…". Corrigido, com teste.

## Caça aos bugs e conector (01/01/2027)

Entradas ruins em todos os comandos e leitura do código. Corrigido, cada um com teste:

- Rastreio que falhava por completo (0% de acordo) virava clipe no banco. Abaixo de 25% no corpo e 50% no rosto, agora recusa e mostra a folha.
- Em vídeo acima de 1280 pixels a `--caixa` ficava no lugar errado, porque o quadro é reduzido na leitura.
- `--nome` com barra gravava fora da pasta do banco.
- Regravar um clipe apagava o anterior. Agora ele fica guardado e `voltar` o devolve.
- Ciclo tirado de um trecho menor que uma passada, neutro fora do trecho, vídeo ou clipe inexistente e pedido incompleto davam erro do Python.
- Receita feita com clipes de vídeo passava por "feita à mão" no conector.

Na VIA normal: passo com tamanho zero ou sem número, arquivo inexistente, e contorno achado só pela metade dado como "medido" (24° num disco visto a 38°).

Conector: `ponte.py`. A VIA normal não conhece este laboratório, e há teste que garante isso.

## Personagem de blocos (01/01/2027)

Quatro vídeos gerados por IA (Gemini) do mesmo zumbi: de frente atuando, andando de lado, rosto de perto, quebrando porta.
Os detectores de gente não acharam ninguém em nenhum deles. `blocos.py` desenha o nosso boneco e ajusta a pose até coincidir.

| Vídeo | Acordo mediano | Pior quadro | O que ficou de fora |
| --- | --- | --- | --- |
| andando de lado | 53% | 48% | nada que se veja na folha |
| quebrando porta | 64% | 50% | braço erguido por instantes antes de a porta ceder |
| atuando de frente | 53% | 33% | pernas (saem neutras); cabeça e inclinação do tronco se confundem |

Acordo = a pior entre camisa, calça e pele: parte em comum entre o desenho e o vídeo. Não é erro em graus: esses vídeos não têm gabarito.

- A nota antiga (média das cores) dava 84% com a cabeça desenhada no peito. Por isso a pior cor.
- De frente, perna que avança só encurta o desenho, e o ajuste inventava joelho a 90°. Agora há um peso para "em pé", que cresce quanto mais de frente.
- Tentar poses bem diferentes de braço a cada quadro triplicou o tempo e não mudou nada: removido.
- `clipe.alisar` apagava gesto curto: numa curva quase toda zero a mediana do erro é zero, e o gesto inteiro virava ruído. Valia também para rosto de gente.
- Rosto: sobrancelha, pálpebra, pupila e boca voltam certos no nosso próprio boneco (teste). O vão da boca sai menor que o real quando os dentes aparecem.

## Rosto (01/01/2027)

Teste com resposta conhecida: o manequim faz uma mistura de 3 expressões, o rastreador lê, e compara-se. 40 misturas por linha.

| Curva | cabeça até 8° | outro formato de rosto, até 20° |
| --- | --- | --- |
| boca.abre | 0,98 | 0,95 |
| boca.bico | 0,86 | 0,70 |
| boca.dentes | 0,75 | 0,52 |
| boca.sorri | 0,55 | 0,50 |
| olho esquerdo fecha | 0,97 | 0,69 |
| olho direito fecha | 0,52 | 0,41 |
| sobrancelha d / e | 0,64 / 0,59 | 0,34 / 0,52 |

(correlação; 1 = perfeito.) As intensidades saem menores que as reais: bico e dentes em torno de um terço.

- O Face Mesh simples não via pálpebra nem sobrancelha de um lado só. O modelo refinado vê; `malha_fina.py` o roda sem o MediaPipe e
  difere do pacote oficial 0.10.18 em 1,6 px na mediana (rosto de uns 200 px, 44 imagens do manequim).
- Medir a inclinação da cabeça com o queixo fazia a sobrancelha "descer" quando a boca abria.
- O manequim não é gente: a diferença entre os dois olhos pode ser do desenho. Falta medir em pessoa com gabarito.
- Vídeo real: uma pessoa com boa luz acompanhou bem, a olho. Duas cenas escuras erraram a boca; agora há aviso.

# VIA Movimento: laboratório

**Experimental.** Área de testes dentro da VIA. Não entra no pacote publicado da skill e nada aqui foi validado
contra captura de movimento 3D. O plano e o estado de cada fase estão em [ROADMAP.md](ROADMAP.md).

## Como as partes se encaixam

```
movimento.py (comando)
  ├─ rastreio.py   FFmpeg lê o vídeo → modelo TFLite acha os pontos
  ├─ medidas.py    pontos → eixos, giro, juntas, confiança (só NumPy, testável sozinho)
  └─ saida.py      vídeo de análise + folha de quadros + JSON

varios.py (comando, várias pessoas e vídeo com cortes)
  ├─ detector.py   acha pessoas: YOLOX (padrão) ou o detector do MediaPipe (--detector mediapipe)
  ├─ rastreio.py   segue cada uma com o modelo de corpo
  ├─ roupa.py      silhueta do próprio modelo de pontos → perna coberta e trilha do tecido
  └─ saida.py      vídeo de análise + folha; JSON por pessoa
```

## Atalho: do vídeo ao jogo num comando (01/01, experimental)

```bash
python obter_modelos.py                                          # uma vez
python capturar.py achar VIDEO --saida S                         # varre o vídeo: achados.png e achados.json
python capturar.py tudo  VIDEO --saida S [--de 3.4 --ate 4.1]    # captura corpo + rosto e faz .icmod, .mcaddon, previa.mp4
python mod.py RECEITA.json --saida S                             # junta várias capturas: parado, anda, ataque, boca
```

Leia primeiro [COMO-CAPTURAR.md](COMO-CAPTURAR.md): qual modo usar, como gravar e o que não prometer.

## Usar

```bash
pip install numpy Pillow ai-edge-litert onnxruntime   # e FFmpeg instalado
python obter_modelos.py                        # baixa os modelos (precisa de npm)
python movimento.py mao   VIDEO --saida saida
python movimento.py corpo VIDEO --saida saida --de 8.2 --ate 12.2 --inicio 340,880,850 --vista costas
python varios.py  VIDEO --saida saida --chao tomadas.json   # várias pessoas, cortes (a grade é obrigatória)
python curvas.py  saida/varios_dados.json --saida saida --video VIDEO   # curvas dos saltos
python gabarito.py montar VIDEO --folhas g/folhas --chave g/chave.json    # comparação às cegas
python gabarito.py apurar g/chave.json veredito.json
python -m pytest -q testes                     # testes sintéticos, sem modelo
```

| Opção | Para quê |
| --- | --- |
| `--de`, `--ate` | trecho em segundos (o limite é a memória: cerca de 2,5 GB de quadros por vez) |
| `--inicio X,Y,LADO` | onde está o alvo no primeiro quadro, em pixels do vídeo original. Sem ela, o programa procura |
| `--mao` | corrige a mão detectada (a detecção foi conferida num único vídeo) |
| `--pontos heavy\|full` | `varios.py`: modelo de pontos (padrão `heavy`) |
| `--vista costas\|frente` | corpo: de que lado a câmera vê a pessoa no trecho todo |

## O que sai

| Arquivo | Quem usa |
| --- | --- |
| `*_analise.mp4` | a pessoa assiste e pausa |
| `*_folha.png` | a pessoa e o modelo (8 momentos) |
| `*_dados.json` | o modelo: eixos, juntas, giro, confiança e avisos por quadro |

**Para devolver um erro:** número do quadro e o que está errado. Em conversa nova, anexe a folha e o JSON junto,
porque o modelo lê imagens e dados, não assiste ao vídeo.

`varios.py` grava `varios_analise.mp4`, `varios_folha.png` e `varios_dados.json`. No vídeo, `P3 210px` é a
pessoa 3 com 210 pixels de altura; cinza fino é baixa confiança; o X vermelho é uma detecção recusada.
O número da pessoa muda depois de corte ou perda: ele não reconhece quem é.

## Limites conhecidos

- Várias pessoas: em multidão distante quase todos se perdem, e a confiança do modelo de pontos não separa
  pessoa de invenção. Há filtro de altura e, com `--detector mediapipe`, também de inclinação.
- O número da pessoa recomeça a cada corte.
- Primeira pessoa: o corpo de quem grava não é lido, e a **sombra** dele é aceita como pessoa. O modo `mao`
  perdeu as mãos e confundiu uma câmera de segurança com uma mão.
- Desenho animado: o modelo foi feito para gente; acerta poucos momentos e também erra feio.
- A profundidade vem de uma câmera só: é sempre estimativa.
- `estimado` quer dizer que nenhum aviso disparou, não que o valor foi conferido.
- Quadros repetidos saem da conta pela diferença média da imagem. Movimento muito pequeno pode ser lido como repetição.
- A câmera ainda **não** é compensada.
- A distorção da lente **não** é corrigida.
- Junta fora do quadro ou que o modelo não vê é marcada como não confiável.
- Pessoa filmada de celular (32 s): o rastreio acompanhou quase tudo; braços e movimentos no chão são o ponto fraco.
- Corpo, num personagem de armadura visto de costas (Dark Souls III, 4 s): o modelo tomou costas por frente em parte
  dos quadros; pulsos e braços não servem; os joelhos esquerdo e direito sobem juntos, o que não se espera numa
  caminhada. Não use esses ângulos.

## Licenças

Ver [LICENCAS.md](LICENCAS.md). Os modelos e os vídeos de teste não ficam no repositório.

## Desenho em manequim (`volumes.py`)

O vídeo de `varios.py` mostra cada pessoa em blocos, cilindros e esferas, com a pessoa maior vista também de lado
e de cima (`--desenho palitos` volta ao desenho antigo).

```
33 pontos (varios.py) → pontos_3d (x, y vistos; z estimado) → corpo (peças) → pintar (vídeo)
                                                                            → vista (lado e cima)
```

- Cruz no rosto e linha no peito e na bacia: a frente. Peito e bacia giram separados, para a torção aparecer.
- Azul é o lado esquerdo da pessoa, rosa o direito, amarelo tronco e cabeça. Arame cinza: não visto.
- É um desenho: as espessuras são proporções fixas e não medem o corpo; a profundidade é de uma câmera só; o giro
  de braço e perna sobre o próprio eixo não aparece. Ele NÃO corrige um rastreio errado, só o deixa mais fácil de ver.

## Confiança por membro (`confianca.py`)

No vídeo, `!` laranja no cotovelo ou joelho = baixa confiança; a faixa embaixo mostra, para a maior pessoa, verde
(estimado), laranja (baixa confiança) e cinza (não sei), com o motivo. No JSON, cada quadro traz `membros` com
`estado`, `motivos` e `serve_para_velocidade` (o quadro e os dois vizinhos estimados). O outro modelo de pontos roda
junto para o sinal "modelos discordam"; `--sem-segunda-opiniao` desliga.

## Contato (`contato.py`)

No vídeo, anel azul = apoiado, anel amarelo = parado sem superfície conhecida; a segunda faixa mostra pés e mãos da
maior pessoa. No JSON, cada quadro traz `contatos`. Superfícies vêm de `superficies` na tomada (polígono em % do
quadro de referência da calibração). Sem `--chao`, só existe `parado`.

## Câmera, lente e revisor

`camera.py` (roda sempre) grava `camera` no JSON e escreve o estado no quadro. `python lente.py QUADRO.png
"x1,y1,x2,y2"` mede a flecha de uma reta marcada a olho. `revisor.py` monta folhas para julgamento às cegas
(`revisor/INSTRUCOES.md`). Com vídeo em pé, as vistas de lado e de cima ficam ao lado do vídeo.

## Falhas do modelo retiradas antes de medir (`limpeza.py`)

- **salto isolado**: o tronco muda de tamanho ou de direção por um ou poucos quadros e volta (comparado com os vizinhos
  dos dois lados, para não apagar quem deita, gira ou dá mortal);
- **trilha repetida**: duas com os ombros no mesmo lugar, fica a mais longa.

O total retirado sai no terminal e em `varios_dados.json` (`retirado`). Troca de número entre duas pessoas e falha de
muitos quadros seguidos continuam possíveis. O gráfico, as faixas e as vistas acompanham uma pessoa por tomada (a mais
medida no chão).

## Roupa e acessórios (`roupa.py`)

```
modelo de pontos ─┬─ 33 pontos ─────────────→ esqueleto ─→ confiança → contato → alturas
                  └─ máscara da pessoa ─┬─→ perna coberta? (tira joelho e pé das medidas)
                                        └─→ trilha do tecido (largura e quanto sai do eixo), separada do esqueleto
```

- **Perna coberta**: a silhueta no joelho **e** no meio da canela é larga demais para uma perna, com tronco e coxa
  pendendo para baixo. Joelho, tornozelo, calcanhar e ponta viram `nao_sei` (`coberta`); o manequim sai cinza. A marca
  não diz a causa: capa, calça larga com as pernas juntas ou outra pessoa encostada dão no mesmo.
- **Trilha do tecido**: no vídeo, contorno roxo em quem tem perna coberta; em `roupa_P*.png`, largura abaixo do
  quadril e quanto o centro sai do eixo do corpo. O atraso em relação aos ombros só vira número a partir de 2 quadros.
- **Não faz:** não detecta braço sob manto, não trata escudo nem arma, não mede cabelo, não julga quem está deitado,
  sentado ou com a perna levantada, e não estima a junta escondida.

**Testado e rejeitado:** estimar a junta escondida pelo comprimento dos ossos. Escondendo juntas visíveis e comparando
com o próprio detector, o erro mediano do joelho foi 0,31 tronco na sala e 0,25 no cavaleiro, contra 0,06 de um ponto
proporcional na reta quadril–tornozelo (cotovelo: 0,14 a 0,25 contra 0,05 a 0,11).

Quadros-pessoa marcados (perna esquerda / direita), conferidos a olho por amostra:

| Trecho | Marcados | Leitura |
| --- | --- | --- |
| Cavaleiro andando (Dark Souls) | 0 / 0 de 327 | sem falso alarme |
| Luta com chefe de manto (Dark Souls) | 153 / 146 de 268 | o chefe é marcado; mistura com o cavaleiro em parte dos quadros |
| Sala, em pé | 6 / 0 de 340 | poucos falsos alarmes |
| Sala, deitado | 0 / 0 de 193 | não julga |
| Cruzamento (Shibuya) | até 13 / 13 de 21 | calça larga e pessoas grudadas também marcam |

Os limites foram ajustados nesses mesmos vídeos, com um único exemplo de manto: **não é validação independente**.

## Chão, horizonte e alturas (`chao.py`, `piso.py`, `juntas.py`)

**A grade de perspectiva é obrigatória.** `varios.py` e `revisor.py montar` se recusam a rodar sem `--chao`, para
quem analisa não se perder sobre onde está o piso. Trecho sem piso à vista é declarado em
`"sem_chao": [{"de_s", "ate_s", "motivo"}]` e sai marcado `SEM GRADE` no vídeo, sem alturas.

Três formas de calibrar:

- **Câmera nivelada** (`linhas`): retas paralelas e verticais; ver `tomadas/parkour_mesa.json`.
- **Câmera inclinada** (`piso`): duas ou mais juntas do piso em cada uma das duas direções, mais uma pessoa em pé de
  altura informada (`"pessoa": true` mede a proporção do tronco nela). Saem lente, inclinação, altura da câmera e o
  lado do ladrilho, que serve de conferência; ver `tomadas/sala_s24.json`. Com `"juntas": false` as retas dão só a
  direção (bordas de corredor não são juntas). Com `"camera_segue": true`, a câmera anda junto com a pessoa: a mesma
  calibração vale em todo quadro e a grade fica presa à câmera; ver `tomadas/darksouls.json`.
- **Multidão** (`pessoas`): caixas de gente em pé e de corpo inteiro num quadro dão o horizonte e a altura da câmera,
  supondo pessoa mediana de 1,65 m. Com faixa de pedestre entram as listras (`piso`) e a lente sai delas; sem listras
  marcadas, informe `focal_larguras` e a grade segue a câmera, não o piso. `"pe_no_chao": true` tira a distância do pé
  mais baixo (gente andando); ver `tomadas/shibuya.json`.

  ```
  python marcar_pessoas.py VIDEO --t 10.2 --modelos modelos --saida SAIDA   # caixas para conferir a olho
  ```

  A grade é recusada quando as alturas estimadas variam demais ou mudam com a distância. Essa conferência **não pega**
  o corte igual das pernas de todo mundo (a câmera sai alta sem aviso): confira as caixas a olho.

Como as partes se encaixam:

```
marcas num quadro (retas paralelas + 1 ou 2 alturas conhecidas)
  → calibrar: horizonte, rumo da grade, altura da câmera
  → acompanhar: o mesmo chão nos outros quadros (fluxo óptico da VIA; com juntas à vista, preso a elas)
  → tamanho do tronco: distância da pessoa, também no ar
  → grade, prumo até o piso, alturas, vistas de lado e de cima e gráfico
```

Com chão calibrado, as vistas de lado e de cima saem em metros e alinhadas ao piso (a inclinação da câmera é
descontada), com linha do chão e escala fixas, centradas na pessoa. O desenho é assentado pela altura medida do pé mais
baixo. A profundidade continua sendo estimativa de uma câmera só. Sem chão, a vista só enquadra o corpo.

**Grade presa nas juntas** (`juntas.py`): somar o movimento quadro a quadro faz a grade escorregar do piso em
segundos. Onde há juntas visíveis, cada quadro é reajustado a elas; no vídeo da sala isso levou de 0 para 30–60 % das
amostras a menos de 2 px de uma junta, conferido a olho. Sem junta por mais de 15 quadros o acompanhamento para e o
trecho fica sem grade (`quadros_sem_grade`). Piso sem juntas (parkour, rua) segue só o fluxo óptico, e a grade ali
ainda pode escorregar em tomadas longas.

```
python varios.py VIDEO --saida SAIDA --de 398 --ate 418 --chao tomadas/parkour_mesa.json
```

Cada tomada leva `de_s`, `ate_s`, `quadro_s` (tempos do vídeo original), `linhas` (`x`: horizontais paralelas; `up`:
verticais), `referencia` (`pe`, `topo` em % do quadro e `metros`) e `focal_larguras`. `mesma_camera_de` reaproveita a
calibração de outra tomada filmada do mesmo lugar. Os números são estimativas: veja as suposições no `ROADMAP.md`.

## Curvas do salto (`curvas.py`)

```
varios_dados.json → voo (centro de massa acima do nível em pé) → parábola: g medido × 9,81
                  → preparação, impulso, voo, amortecimento → curvas.png (com tira de quadros) + curvas.json
```

`--de-q`, `--ate-q` escolhem o trecho; `--voo 529:537` marca o voo a olho. Se o `g` medido passar de 25% de
diferença, o gráfico diz `NÃO CONFERE` e as alturas do salto não são informadas. Joelho e quadril só entram quando a
perna está em `estimado`.

## Manequim com malha humana (`malha.py`, opção `--desenho malha`)

Malha base do MPFB/MakeHuman (quadriláteros, 13 378 faces no corpo, mesma topologia sempre), deformada em Python.
Não precisa de Blender. `obter_modelos.py` baixa os três arquivos de dados e a licença (CC0), presos a um commit.

```
33 pontos → um movimento por osso → cada vértice mistura os ossos que o seguram → as mesmas 3 vistas
```

Limites: é um desenho, não uma medida; não melhora o rastreio e um corpo realista pode fazer um erro parecer certo.
O giro de braço e perna vem da dobra do cotovelo e do joelho (membro esticado = palpite). O peito da malha original
foi alisado para um manequim neutro; o quadril e a cintura seguem os da malha base. Leva mais tempo para desenhar
(no trecho de 20 s: 252 s contra 187 s no total, numa medição). Sem a opção, o manequim em blocos continua valendo.


## Pescoço do desenho

A rede de pontos costuma pôr a cabeça mais perto da câmera do que um pescoço permite. `volumes.cabeca_no_limite`
corrige **só a profundidade** antes de desenhar (boneco e palitos): na imagem a cabeça fica onde a rede a viu, e
de perfil nada muda. Medidas e curvas usam os pontos originais. O quanto a cabeça andou fica em
`cabeca_movida_no_desenho_troncos`. Para frente/trás da cabeça na vista de lado não é medida confiável.

## Frente ou costas, cortes e câmera (auditoria de 31/12)

- O modelo de pontos pode ler um corpo visto de costas como visto de frente (esquerda com direita e profundidade
  espelhada). Declare `"vista": "costas"` ou `"frente"` na tomada (ou no trecho `sem_chao`); `varios.py` desfaz a troca
  antes de medir e marca cada quadro com `lados_corrigidos`. Sem a declaração nada é mudado: a ferramenta não decide
  a vista sozinha. A declaração vale para todas as pessoas do trecho.
- Regras físicas não detectam esse erro: um corpo espelhado também é um corpo possível.
- Um filtro que só muda o brilho (ligar o DLSS, um clarão) não conta como corte (`MESMA_CENA`). A margem é curta num
  caso medido (correlação 0,87 contra limiar 0,85).
- Quadros repetidos ficam fora da leitura de câmera (eles faziam a câmera parecer parada).
- Armadura escura: o detector de pessoas (YOLOX-Tiny) devolve zero caixas em vários quadros da luta do Dark Souls, e
  nada depois dele roda. Baixar o limiar ou clarear o quadro não resolveu nos quadros testados.


## Marcha sem lógica, alvo declarado e conferência de coerência (31/12)

Como as partes se encaixam:

```
detector ou "alvo" declarado → modelo de pontos → correções (vista, pernas, profundidade) → coerencia.py (só avisa) → desenho e JSON
```

- **Pernas trocadas** (`medidas.pernas_trocadas`): o modelo punha a perna esquerda na direita do joelho para baixo.
  Com "vista" declarada, escolhe na trilha inteira a rotulagem de pernas que menos pula de um quadro para o outro.
- **Pulos de profundidade** (`medidas.picos_de_profundidade`, só com "filtro_profundidade"): valor isolado a mais de
  15 cm dos vizinhos. O quadro alterado fica marcado no JSON.
- **Alvo declarado** ("alvo" na tomada, `[segundo, x0, y0, x1, y1]` em % da imagem): para quem o detector não acha.
  Os quadros ficam marcados com `caixa_declarada`.
- **Coerência** (`coerencia.py`, EXPERIMENTAL): compara a alternância dos pés na tela com a profundidade 3D e conta
  pernas cruzadas e pulos. Aviso quer dizer "olhe o trecho"; golpe, passo cruzado e salto também disparam.
- **Vistas declaradas** ("vistas": [{"de_s", "ate_s", "vista"}] na raiz da tomada): frente ou costas por trecho
  quando a pessoa se vira dentro de uma mesma grade.
- **Pés contra a grade** (`coerencia.contra_o_chao`, EXPERIMENTAL): com os dois pés apoiados, compara a
  profundidade dos pés no 3D do modelo com a distância tirada do piso, que não usa o 3D. Sai em
  `pes_contra_a_grade`. Só mede.

Medido no vídeo do Dark Souls (quadros sem repetição):

| Caminhada | antes | depois |
| --- | --- | --- |
| pernas cruzadas | 6 | 1 |
| pulos de profundidade do pé | 14 | 0 |
| acordo tela × 3D (correlação de postos) | 0,61 | 0,65 |

Na luta, o cavaleiro passou a ter esqueleto em 264 de 303 quadros, mas **as pernas dele não servem para o jogo**:
12 quadros cruzados, 26 pulos e acordo de -0,12. A olho, pernas inventadas ou sobre a espada em vários quadros, e
há quadros com ele visível e sem esqueleto. Sem gabarito, o viés das duas pernas para a frente segue sem correção.

## Andar de ida e volta em piso quadriculado (vídeo do usuário, 10 s, não vai para o repositório)

`tomadas/nyck_garagem.json`, câmera parada, 303 quadros. A altura de 1,70 m é suposição; com ela o ladrilho sai
com 0,45 m, um tamanho comum (indício, não prova).

| Medida | Resultado |
| --- | --- |
| frente/costas corrigido pela vista declarada | 1 quadro |
| pés contra a grade: erro mediano | 8 cm (154 quadros) |
| pés contra a grade: pé da frente certo | 92 de 92 |
| pontos conferidos pela VIA / sobra mediana | 84% / 2,0 px |
| quadros que a VIA manda olhar | viradas (140 a 159) e 279 |

**Bug corrigido aqui:** o "acordo tela × 3D" da coerência estava com o sinal trocado para quem está **de frente**
(no 3D do modelo, z menor é mais perto, de frente ou de costas). O teste sintético deu -0,99 em dados certos; neste
vídeo o valor era -0,29 e passou a 0,86. Os números do Dark Souls não mudam, porque lá a vista é só de costas.

**Perna estranha, causa 1 (corrigida):** a vista de lado e a altura dos pés punham todo ponto na distância do
tronco, então o pé de trás flutuava e o da frente afundava. Agora pé, mão e desenho usam a distância de cada ponto
(`chao.distancia_do_ponto`). Depois disso a altura depende da profundidade estimada pelo modelo.

| Dois pés apoiados, o mais alto | antes (mediana / p95) | depois |
| --- | --- | --- |
| garagem | 6 / 23 cm | 4 / 15 cm |
| sala (14 a 22 s) | 4 / 21 cm | 4 / 15 cm |
| salto na mesa | 10 / 16 cm | 9 / 15 cm |

**Perna estranha, causa 2 (aberta):** na ida, o joelho esquerdo dobra 41° (mediana) no 3D do modelo e 2° no plano da
tela; a coxa esquerda sai com 38 cm e a direita com 32. É profundidade inventada pelo modelo (provável; falta um
trecho de lado para confirmar).

`--desenho palito3d` desenha ossos finos com as mesmas vistas do manequim; `palitos` continua só com as linhas no
vídeo.

**Não confiar:** dobra do joelho com a câmera de frente ou de costas. Na ida o percentil 95 foi 80° (esquerdo) e
41° (direito); na volta, 15° e 21°. Sem um trecho de lado não há como saber qual está certo.

## Calibragem pela VIA (regra a partir de 31/12, pedido do usuário)

`movimento.py` e `varios.py` conferem sozinhos, a cada rodada, os pontos do modelo contra o fluxo óptico da VIA
(`testemunha.py`). Sai no JSON em `calibragem_via` e numa linha na tela. **Só mede; não muda nenhum número.**

```
modelo de pontos ─┐
                  ├─ testemunha.comparar → resumir (sobra, ruído parado, quadros para olhar)
pixels (VIA) ─────┘
```

Vídeo da mão (7,3 s, 220 quadros, punho–dedo médio ≈ 203 px):

| Medida | Valor |
| --- | --- |
| pontos conferidos | 72% (3% antes do realce de contraste) |
| sobra mediana, quadros "estimado" | 1,2 px |
| sobra mediana, quadros "baixa confiança" | 3,0 px |
| ponto com o pixel parado (p95) | 2,7 px |
| giro informado com a mão parada (p95, 16 quadros) | 16°/s |
| quadros sem julgar (movimento grande ou borrão) | 32 |

Lendo: giro abaixo de ~16°/s neste vídeo é ruído, não movimento. No corpo (caminhada do Dark Souls) a concordância
é bem pior (sobra mediana 7,6 px, 71 quadros para olhar) e a causa não foi separada: tremor do modelo, neve, borda da
silhueta. Ali o número serve para achar trecho suspeito, não como piso de ruído.

## Primeira pessoa (`pov.py`, `corpo.py`; etapa 8b, 31/12) — experimental

```
fundo da imagem ─► câmera (quanto o fundo andou)        medido na imagem
marcas à mão ────► modelo de mão: 21 pontos             estimado, conferido pelos pixels (testemunha.py)
marcas à mão ────► tênis                                marcado à mão
        └─ tamanho aparente + campo de visão suposto ─► mãos e pés em 3D (aproximado)
                                  └─► corpo.py ─────►  ombros, cotovelos, quadril, joelhos: INFERIDO
```

`python pov.py VIDEO --tomada tomadas/pov_muro.json --saida PASTA --modelos modelos` grava `primeira_pessoa.mp4`
(3× mais lento) e `pov_dados.json`. O que a tomada declara à mão: trechos das mãos (punho e base do dedo médio), tênis
e seu tamanho aparente, apoio das mãos, campo de visão (100°) e inclinação da câmera. Nada disso é detectado.

**Resultado no trecho de teste** (parkour em primeira pessoa, 210 quadros a 60 fps):

- mãos: modelo achou 41 de 57 quadros marcados (esquerda) e 51 de 65 (direita). Em movimento rápido alguns
  esqueletos saem achatados: a posição do punho serve, a forma dos dedos não.
- pixels (VIA): só 25% e 31% dos pontos puderam ser conferidos; neles a sobra mediana foi 2,9 e 3,7 px. O resto ficou
  sem julgar (borrão, mão girando), não "aprovado".
- câmera: 197 de 209 pares. Com deslocamentos sintéticos conhecidos o erro foi de até 0,1 px; no vídeo real há
  profundidade (paralaxe), e o número é o movimento do fundo na imagem, não a pose da cabeça.

Para as mãos foi preciso ampliar o alcance da testemunha (`arrasto`, até 160 px por busca de bloco): a mão anda de
40 a 60 px por quadro e o fluxo sozinho alcançava cerca de 25. Deslocamentos conhecidos de 5 a 200 px num quadro real
foram recuperados sem erro aceito acima de 1 px (translação pura; giro e escala não foram medidos).

**Quanto o corpo inferido erra** — escondendo o corpo de vídeos em terceira pessoa e usando só cabeça, punhos e
tornozelos (`corpo.comparar_com_referencia`). Erro mediano em cm; a referência é a estimativa do modelo de pose,
não a verdade; "em pé" é o palpite sem informação.

| junta | parkour (36 poses) inferido / em pé | andando (325 poses) inferido / em pé |
| --- | --- | --- |
| cotovelo | 22 / 28 | 17 / 16 |
| quadril | 27 / 36 | 13 / 16 |
| joelho | 17 / 41 | 26 / 23 |
| ombro | 23 / 23 | 11 / 11 |

(Corrigido em 31/12: a primeira tabela usava o 3D cru do modelo, que vem no giro do recorte.)

A inferência ajuda em postura dinâmica e não ajuda andando. O ombro vem só da cabeça e erra 23 cm quando o corpo
está longe de ficar em pé. **Não usar o corpo inferido como animação de jogo sem revisão**: serve para entender a
postura provável.

## Pós-processamento do clipe inteiro (`pos_processo.py`, 31/12) — experimental

```
vídeo → varios.py (rastreio cru, intocado) → varios_pontos.npz + varios_dados.json
      → pos_processo.py → movimento_limpo.npz, andar_antes.bvh, andar_depois.bvh, antes_depois.mp4
```

`python pos_processo.py RODADA VIDEO --saida DIR [--pessoa N]`

Resolve todos os quadros juntos (Levenberg-Marquardt, só numpy): cada ponto fica perto do raio em que a câmera o
viu; ossos de comprimento constante e iguais dos dois lados; pés não atravessam o piso; pé apoiado na altura da
sola e sem escorregar; joelho só dobra para a frente; aceleração suave. O resultado é **estimativa**, não medição.
Exige grade de piso e câmera parada (tremor de mão até 80 px).

Comprimentos dos ossos: medidos na imagem em quadros com a pessoa parada (15 ou mais); sem isso, percentil 75 do
clipe. Coxa e canela iguais (Drillis & Contini: 0,245 e 0,246 da estatura).

Andar sintético com resposta conhecida (média de 5 sementes):

| | erro 3D | erro da dobra do joelho | idem no balanço |
|---|---|---|---|
| com trecho parado | 6,6 → 5,5 cm | 19 → 3° | 18 → 13° |
| só andando | 6,3 → 6,2 cm | 19 → 5° | 18 → 4° |

Vídeo da garagem (sem resposta conhecida; ossos, altura do pé e escorregão melhoram por construção):

| | antes | depois |
|---|---|---|
| tremor (cm) | 3,3 | 0,3 |
| variação da coxa / canela (cm) | 6,3 / 10,5 | 0,8 / 1,0 |
| pé apoiado escorrega (cm por quadro) | 2,4 | 1,0 |
| pé apoiado, altura p95 (cm) | 12,4 | 6,2 |
| dobra do joelho E, mediana / p95 | 29° / 63° | 6° / 31° |
| dobra do joelho D, mediana / p95 | 15° / 30° | 4° / 11° |
| distância até o ponto na imagem, mediana (px) | 0 | 4,3 |

**O que não resolve**

- O joelho dobra pouco demais no passo (p95 de 11° no direito; numa marcha normal o balanço passa de 50°). Dobra
  menor não é melhora. Causa provável: de frente, a dobra acontece em profundidade, e as regras de suavidade e o
  comprimento fixo puxam para a perna reta. Um vídeo de lado testaria isso.
- Pernas fora do quadro são inventadas (traço cinza).
- O queixo continua levantado: o modelo põe o nariz 10–12° acima das orelhas quando a pessoa encara a câmera. A
  rotação da cabeça não é confiável.
- O BVH não foi aberto em nenhum programa de animação nem em motor de jogo.

## Minecraft Bedrock e Horizon (`minecraft.py`, 01/01) — experimental

`movimento_limpo.npz → minecraft.py → .mcaddon (Bedrock 1.16 ou mais novo) e .icmod (Inner Core / Horizon)`

`python minecraft.py PASTA_DO_POS --saida DIR --fps 29.97 [--de-quadro N]`

Duas entidades com joelho e cotovelo: `via:zumbi_palco` (parada, toca a atuação toda) e `via:zumbi_vivo` (anda e
ataca, com o trecho que melhor fecha em ciclo). O zumbi do jogo não é alterado. A textura é a do jogo, citada pelo caminho.

Primeiro uso: ator de zumbi (`tomadas/podre_vida_zumbi.json`, 360p, garagem escura), 8,4 a 15,3 s. A VIA separou a
câmera parada (0 a 18,2 s); o corte em 15,3 s foi a olho, porque ali ele para de atuar.

- Clarear o vídeo (gama 2,4 e redução de ruído) ajudou a conferência a olho, **não** o rastreio: detector 14/14 nas
  duas versões, tremor do punho 0,73 px (original) e 0,88 px (clareado). A captura usou o original.
- O .json relido do pacote bate com os pontos (0,02° no máximo): prova a exportação, não a captura.
- Perda do rig: mãos (a mão pendurada do ator some), dedos, pés e coluna.
- **Falha achada depois da entrega, corrigida:** `quadros_novos` media a mudança média da tela inteira e deu 205 dos
  207 quadros como repetidos (vídeo escuro, ator pequeno). VIA, coerência e contato ficaram desligados, só com uma
  linha no terminal. Agora compara com os quadros vizinhos e olha 1 pixel em 4: 2 repetidos; Dark Souls (124 e 102), anime (66) e garagem
  (0) não mudaram. Refeito: VIA confere 94% dos pontos, sobra mediana 0,72 px; nenhuma
  perna cruzada, acordo tela × 3D 0,64. Os pontos da captura são os mesmos, então o mod não mudou.
- **Mod aberto no jogo pelo Nyck (01/01), versão 1.0:** pose, braços e ciclo funcionaram. Defeitos vistos ali: ponta da mão azul
  (recorte da textura), fresta no joelho, joelho esquerdo torto, e `zumbi_vivo` girou sem sair do lugar em 6,5 s.
  Versão 1.1 trata os quatro; ainda não aberta no jogo. A velocidade (0,14) continua sendo chute.
- **Contato pelos pixels do sapato** (`contato.passos_por_pixels`): a VIA segue o pé e a câmera sai da grade. Entra
  sozinho quando o piso não tem textura, ou com `"contato": "pixels"` na tomada. Aqui os passos saíram alternados, e o
  pé plantado escorrega 0,5 cm por quadro (2,3 antes da correção). Não há anotação à mão para conferir os instantes.
- **Joelho torto era erro de ponto:** joelhos marcados com 4,6 cm de diferença ao longo da perna e quadris com 1,0 cm.
  `igualar_joelhos` e `igualar_quadris` tiram só a diferença constante entre os lados. Plantado: 27°/5° → 20°/16°
  (E/D). Quem manca de verdade com um joelho pouco dobrado sai igualado por engano.
- **Perna medida pelo pé plantado** (sem trecho parado): no andar sintético 0,90 → 0,84 m (real 0,83) e erro 3D
  6,6 → 5,6 cm; o passo passa a dobrar uns 4° a menos. Centrar cada joelho na perna foi testado e rejeitado (6,5 cm).
- **Garagem com contato pelos pixels (experimento, não é o padrão):** o pico da dobra no passo subiu (D: 18° → 61°, E: 32° → 73°),
  sinal de que o detector antigo prendia pés que andavam. Mas o joelho E plantado fica em 29° e 2 ossos giram mais de 60°.
- `varios.py`, `pos_processo.py` e `minecraft.py` agora avisam em destaque quando uma conferência não mediu nada (`nao_medido`).
- Antes disso: contato dos pés sai todo "não sei": o detector precisa de textura no piso, e aqui ele é liso e escuro.
  Sem contato, a correção não prende o pé no chão. O passo também é lento demais para o limite atual por quadro.
- Duvidoso: joelho esquerdo dobrado uns 25° o tempo todo. No rastreio cru os dois dobram parecido (30° e 25°); a
  correção esticou só o direito (3°), então a diferença entre as pernas pode ser dela, não do ator. A cabeça desce 11° fixos,
  viés medido noutro vídeo (versão antiga; ver QUEIXO). Altura de 1,65–1,70 m e lente supostas. Velocidade da entidade é chute.

## Modo livre, rosto e mod por receita (`capturar.py`, `rosto.py`, `mod.py`, 01/01) — experimental

- **Busca:** a VIA dá os cortes; cada plano é amostrado e recebe nota (corpo visto² × duração × movimento). Vídeo de
  46 s com 34 cortes: 59 s em CPU. A nota ordena, não garante: olhe `achados.png`.
- **Modo livre:** câmera mexendo e trechos de meio segundo. Esquerda/direita e altura vêm da imagem; a profundidade, do
  modelo. Motivo: o 3D do modelo tombava cabeça e ombros 11° a 13° em quem estava reto (na garagem caiu para menos de 1°).
  Desconta 20° do joelho, vício medido de 15° a 29° em pernas retas: agachamento sai raso demais.
  Não há deslocamento nem contato dos pés.
- **Rosto:** 468 pontos (Face Mesh) e pupila pelos pixels. Passa de 32° da câmera, boca e olhos viram "não medido":
  em dois atores gritando de perfil ou para trás o modelo dizia boca fechada. Conferido a olho em 3 vídeos; sem gabarito.
  O olhar vertical tem viés (marcou 0,3 a 0,6 em quem olhava para a câmera), por isso não vai para o mod.
- **No jogo:** mandíbula e pupilas. O olhar segue quem a entidade olha (`query.target_*_rotation`) e ela pisca; não é o
  olhar do vídeo. O estalador troca entre parado, anda e ataque por controlador de animação.
- O mod do estalador é **montagem**: corpo do jogo (3,43 a 4,08 s e 4,5 a 5,28 s), boca da atriz (37,6 a 39,1 s e 41,7 a
  43,6 s), andar do ator de zumbi. Ainda não aberto no jogo.

## Manequim padrão (`esqueleto.py`, 31/12) — experimental

```
33 pontos (3D girado de volta para a posição da imagem)
  └─► só a rotação de cada osso ─► esqueleto de tamanho fixo ─► perfil realista | anime | cartoon
                                        ├─► malha (mesma topologia) ─► vídeo comparativo
                                        └─► movimento_PERFIL.bvh
```

`python esqueleto.py VIDEO --de S --ate S --saida PASTA --modelos modelos` segue a maior pessoa do primeiro quadro.

Para que serve: o boneco não estica nem encolhe de um quadro para outro, como um personagem de animação. O atual
(`--desenho malha` no `varios.py`) continua: ele estica para ficar por cima da pessoa na imagem.

- deformação: dual quaternion nos braços (torção sem esmagar o punho), mistura simples no resto (no quadril e no
  joelho o dual quaternion estufava a dobra);
- membro não visto mantém a pose que tinha em relação ao pai e sai só em linhas;
- BVH em centímetros, Y para cima, ordem Z X Y. Conferido relendo o próprio arquivo; **ainda não foi aberto num
  programa de animação**.

Limites: sem posição no espaço (o quadril só sobe e desce para o pé ficar no chão, então pulo não aparece); sem
dedos; as proporções "anime" e "cartoon" são escolhas de desenho; rotação vinda de profundidade estimada.

## Anime (etapa 8c, 31/12) — experimental

`python conferir_marcas.py tomadas/anime_amv.json VIDEO --saida PASTA --modelos modelos` compara o rastreio com juntas
marcadas à mão, em três trechos de um AMV (7 quadros, 48 marcas do assistente, erro de marcação de uns 10 px,
feitas depois de ver o esqueleto em miniatura).

| trecho | acertos (até 20% do tronco/ombros): automático → alvo marcado | erro mediano (px, alvo marcado) |
| --- | --- | --- |
| de lado | 16 → 19 de 21 | 17 |
| de costas | 8 → 8 de 10 | 11 |
| correndo, visto de cima | 7 → 9 de 17 | 15 |

- A nota "tem corpo" não serve em desenho: monstro sem corpo humano saiu com 100%. A visibilidade por junta ajuda:
  mediana 1,00 nos acertos e 0,61 nos erros (amostra pequena).
- Visto de cima o boneco sai deitado: o 3D é da câmera, e a inclinação dela não é conhecida. Sem grade de chão
  nestes trechos.
- Cerca de metade dos quadros repete o desenho anterior (animação "de dois em dois"): velocidade precisa ignorá-los.
- Não testado: rosto, mãos, dedos, cabelo e capa.

**Achado na VIA (não corrigido):** `--video --scan` deixou passar os cortes de 5:04,5 e 5:05,0. Os dois planos têm
fundo claro parecido e a correlação fica em 0,63 a 0,66, acima do limite de corte (0,50). Mudar o limite pede teste
em outros vídeos.

## Correções de 1º de janeiro: flick de mãos e pés, dedos no BVH, pernas fora do quadro

O que o usuário via no jogo tinha três causas, agora tratadas em `pos_processo.py → esqueleto.py`:

1. **Piscar de confiança** (`estabilidade.py`, novo). A confiança do modelo de corpo oscilava em volta de 0,5 e o
   corte duro fazia o punho entrar e sair da conta a cada quadro (138 liga/desliga no vídeo da garagem). Agora a
   confiança vira peso contínuo (0 abaixo de 0,25, 1 acima de 0,60) com mediana no tempo, e os raios, a
   profundidade do modelo e o 3D dele são alisados com Savitzky–Golay (janela 5, grau 2: ganho 0,99 a 3 Hz e
   0,91 a 5 Hz, −30 % de ruído branco). Detector de picos foi **testado e rejeitado**: confundia o pico de um movimento
   rápido com salto do modelo.
2. **Giro do osso decidido por sim/não** (`malha.movimentos`, `esqueleto.Boneco.rotacoes`). A direção de um osso a
   imagem mostra; o giro em volta dele, só com o membro dobrado. Com o braço esticado a direção da dobra é ruído, e
   `if visto[15]` / `.all()` trocava a referência de um quadro para o outro: 45 giros de mais de 60° em um quadro no
   BVH (maior 169°), todos com o braço 92–100 % esticado. Agora: referências misturadas pelo peso; quando o giro não
   é observável a direção vem dos pontos e o giro fica como estava; o giro anda no máximo 60° por quadro (limite de
   velocidade, não recusa). A mão usa só a direção indicador–mindinho no plano da imagem (`malha.largura_da_mao`). Depois,
   `esqueleto.suavizar_rotacoes` (média 1-2-1 e corte de pico de 1 ou 2 quadros, no clipe inteiro, sem atraso, mas com
   perda de amplitude: 10 % a 3 Hz e 25 % a 5 Hz; num golpe rápido isso aparece).
3. **Euler do BVH** (`esqueleto.euler_zxy_continuo`). A mesma rotação tem duas escritas ZXY; sem escolher, os
   ângulos pulavam de +179° para −179° e o motor interpolava uma volta inteira. Agora escolhe a escrita mais perto
   do quadro anterior e desdobra cada eixo.

**Dedos** (`dedos.py`, novo): o modelo de corpo só dá três pontos por mão. O modelo de mão do projeto
(`hand_landmark_full.tflite`, que só o modo `mao` usava) roda agora no recorte em volta de cada punho, em duas
passadas (segunda no recorte que a própria leitura indica). Os 21 pontos ficam relativos ao punho, alisados no
tempo, e viram três dobras por dedo; `gravar_bvh(dedos=...)` escreve os 30 ossos dos dedos do rig do manequim
(index_01_l … pinky_03_r). No vídeo da garagem: presença em 84 % dos recortes, lado igual ao do corpo em 100 %,
9 ms por recorte. `varios.py` grava `p*_maos_*` no `varios_pontos.npz`; `pos_processo.py` lê de lá ou rastreia
(`--sem-maos` desliga). O painel "dedos" do vídeo mostra os 21 pontos e as dobras.

**Pernas fora do quadro** (`pos_processo._termos`): com as pernas fora da imagem (quadros 95–189 da garagem) o
resolvedor inventava joelho a 98° e tornozelo a 56 cm. Agora a perna não vista não dobra mais nem sobe mais do que
a mesma perna dobrou e subiu nos quadros vistos (percentis 5 e 95, folga pequena). Resultado: joelho p95 39°/23°,
tornozelo 33 cm. `movimento_limpo.npz` ganhou `pesos` e `inventado`.

**Conferência do BVH** (`esqueleto.conferir_bvh`): lê o arquivo e conta, por osso, saltos de Euler acima de 90° e
rotações reais acima de 60° entre quadros. Sai em `conferencia_antes.json` / `conferencia_depois.json` e numa linha
no terminal.

| `andar_depois.bvh` da garagem (20 ossos do corpo) | antes | depois |
|---|---|---|
| saltos de Euler > 90° | 47 | 0 |
| ossos girando > 60° em um quadro | 45 | 0 (em parte por construção: há limite de 60°) |
| maior rotação real em um quadro | 169° | 57° |
| juntas no arquivo | 20 | 50 |

**Revisão da entrega (01/01).** Estas correções foram feitas por outra IA (GLM) e revisadas aqui. Três erros dela
foram corrigidos, e nenhuma das contagens acima os acusava (só olhar o manequim acusou):

- Perna ou braço fora do quadro congelava na última pose vista em vez de seguir os pontos do resolvedor (até 88° de
  erro na canela; manequim ajoelhado). Agora `rotacoes(resolvido=True)`: direção sempre dos pontos.
- O limite de giro comparava a bacia com "de frente" e recusava salto acima de 120°: ela ficou virada para trás do
  quadro 130 ao fim.
- `PE_BAIXO`: a conta não seguia o comentário (limite de 0,15 m com o pé no chão, em vez de 0,40 m).

Não testado: movimento rápido num vídeo real.

Testes: `python -m pytest -q testes` → 137 passam. Os anteriores não mudaram.

**Limites que continuam**: o joelho dobra pouco nas pernas vistas (p95 32°/17°): no vídeo da garagem o detector de
contato marca 193 de 208 quadros como "apoiado" e o pé sobe no máximo 7 cm, ou seja, é o que o vídeo mostra (chinelo,
passo curto); sem um trecho de lado não há como conferir. No trecho sem pernas o quadril sai 12 cm mais alto do que
nos trechos vistos (viés do modelo de corpo de perto, com a câmera olhando de cima): a altura do quadril vem do tronco
(ossos + imagem), não da distância, e tentar ancorá-la pela distância não mudou nada (testado e rejeitado). O
detalhe dos dedos é estimativa: a profundidade é do modelo de mão. O BVH continua sem ter sido aberto em programa de
animação nem em motor: a conferência é a que está acima.


---

# Roadmap antigo (até 01/01/2027)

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

## Personagem inteiro, porta única e câmera torta (01/01/2027)

- **Ligação com a VIA.** Sete arquivos importavam a VIA por conta própria, ignorando `VIA_PASTA`; fora do repositório quebravam com erro do Python.
  Agora só `via_normal.py` importa, confere versão e argumentos, e `ponte testar` faz uma conta de resposta conhecida.
- **Personagem 3D.** `corpo3d.py`: 55 ossos, 16 formas de rosto, partes separadas ou juntas. Validador oficial do glTF: 0 erros, 0 avisos.
  Blender 5.3: cada vértice a menos de 0,3 mm da nossa conta (a diferença é o instante entre dois quadros).
  Erro achado ali: a prévia usava todos os pesos e o arquivo só quatro por vértice (2,6 mm); agora os dois usam quatro.
- **Câmera torta.** `extrair --tombo`, com o sinal do `roll_deg` da VIA.
- Falta: abrir numa engine (Godot, Unity ou Unreal); medir tornozelo e ombro no vídeo em vez de completar; pele e cabelo.

## Pernas de quem anda (01/01/2027, pergunta do Nyck sobre gait e foot locking)

- Causa da perna dura: de frente, o modelo de pontos erra a profundidade. Na garagem a coxa direita ficou entre -39° e 0° (nunca à frente).
- O ritmo aparece na imagem. `marcha.py` mede período, pé da frente e avanço; completa o resto com curvas de andar comum.
- Resposta conhecida (boneco filmado por câmera simulada): período até 3%, fase até 8% do ciclo de frente, 2% de costas e 1% de lado.
- Garagem: escorregão por passo de 40 para 10 cm. Um ator de zumbi foi recusado, como devia.
- Errei no caminho: conferi a velocidade com o tamanho do vídeo original em vez do reduzido, e a ponta do pé atrasava a fase de frente.
- Falta: vídeo de lado, correr, mancar, subir degrau; tornozelo (calcanhar e ponta) ainda não entra no clipe.

## Calibração de lado e acabamento (01/01/2027, dois vídeos do Nyck cruzando a tela)

- Duas idas, uma de cada lado. Perna de perto contra perna de longe no mesmo vídeo: 3° no quadril e 5 a 6° no joelho.
- Uma ida contra a outra: 7° e 8°. Andou diferente (passo comprido; depois seguindo a linha, joelho mais dobrado). Uma medida só não define a pessoa.
- Contra a curva média: 3 a 8° no quadril, 6 a 9° no joelho. Contra captura profissional (dois andares do Mixamo): média erra 11 a 19° no joelho;
  medida de lado, com câmera simulada, 1 a 1,5°.
- Escorregão por passo: 43 → 8, 20 → 8 e, na garagem de frente com a medida de lado, 40 → 7 cm.
- De lado o 3D inventava giro do peito de 26 a 35°; agora tem teto de 8°, avisado.
- `acabar`: andar do Mixamo (Xbot) 5,4 → 0 cm e soldado 3,2 → 0. Só `pe` corrige; o resto é estilo e ninguém avaliou ainda.
- De costas a fase pode errar até 10% do ciclo. Falta: tornozelo; correr; mancar; animação com deslocamento dentro dela (root motion) só tem teste indireto.

## Tornozelo (01/01/2027, medido nos mesmos dois vídeos)

- Junta nova `pe`: inclinação da sola somada à regra automática. Entra com `--marcha` e `andar`; os dedos dobram quando a ponta empurra.
- Medido no Nyck: ponta uns 14 a 18° erguida no toque; calcanhar até 32 a 47° ao sair. A olho, quadro a quadro, o real passa disso (uns 65 a 70°):
  o modelo de pontos encolhe o giro do pé. Falta o vídeo dos pés de perto.
- Um teste antigo passava por sorte do sorteio e caiu quando o clipe ganhou a junta; agora usa a mediana de 11 ruídos.

## Gabarito em graus, diagonal e pulo (01/01/2027, 4 vídeos do Gemini mandados pelo Nyck)

- Vídeos gerados, perna esquerda vermelha e direita azul: o rastreador acertou qual perna é qual em 271 de 271 quadros em que dava para separar.
  Canela contra a cor: 1,7 a 3,5° de erro, fora um desvio fixo de 6 a 8° que pode ser da panturrilha. A coxa não deu régua (mão e quadril na frente).
- Física deles: pulo de 18 cm fica 0,46 s no ar (o certo seria 0,38) e a queda sai a 4 a 6 m/s². Serviram de prova, não de calibração.
- `prova_de_captura.py`: ver a tabela no COMO-USAR. Cinco vistas foram feitas depois da última correção e passaram (até 4,5° e 6,1° com `--andar`).
- Corrigido: a diagonal era tratada como frente. Na vista de costas, um andar teve a perna da frente certa em 92% dos quadros (meta 95%).
- Novo `--perfil`. Falta: roupa larga e luz ruim no gabarito, corrida.

## Palco e três vídeos de pulo (01/01/2027, ideia do Nyck: sem chão não dá para saber da física nem do contato)

- O palco achou na hora um erro que a prévia sem chão escondia: um pulo caía a 5,2 m/s² (metade da gravidade). Causa: folga de uns 10 cm na altura
  do quadril ao escolher as poses, e pouso decidido pelo ponto do pé. Agora a gravidade decide saída e pouso.
- Gravidade medida nos vídeos com a régua da perna dele, antes de qualquer correção: 10,1 e 10,3 m/s² nos dois de um pulo só.
- O terceiro vídeo tem 4 pulos, não 3. Voos: 0,37 s; 0,43 s; e 0,47, 0,47, 0,40, 0,30 s. Pé sobe 13; 18; e 25, 25, 19, 9 cm.
- Depois de assentar, queda de 9,2 a 10,1 (isso é por construção, não prova). Pé apoiado, depois do `acabar`: 0,3, 0,1 e 1,1 cm/s. Chão atravessado: 0 cm.
- Defeito achado no caminho: `acabar` não reconhecia apoio de pé que patina, justo o caso a corrigir. Com chão parado o limite agora é mais folgado.
- Outro: `gabarito.py` novo escondia um `legado/gabarito.py` de mesmo nome e quebrou dois testes depois da última rodada. Renomeado para
  `prova_de_captura.py`, e um teste impede nomes repetidos.
- Correção: escrevi que a cabeça saía do quadro nos pulos altos. Era falso: quem cortou foi o recorte do vídeo de comparação.

## Cabeça rígida e técnicas de pulo (02/01/2027, ideias do Nyck: usar a orelha; aplicar as técnicas agora que há palco)

- Princípio do rastreio de objeto do VFX: forma conhecida, poucos pontos 2D dão giro e lugar. A forma foi aprendida em 4 vistas de um manequim de
  giro conhecido; 8 vistas de 4 s com a cabeça girando até 62°, as outras 4 só para conferir.
- Erro de para onde o nariz aponta (mediana), antes → agora: de perfil 46 → 25°, 56 → 24°, 51 → 23°; a 60° 17 → 13°; de costas 22 → 14°; de
  frente 18 → 14° e 14 → 15°. Melhor, mas longe dos 5 a 10° que queremos. O modelo de pontos puxa a cabeça para a pose comum.
- Tentado e descartado: segundo recorte fechado na cabeça (piorou), corrigir o encolhimento com um ganho (não generaliza).
- De perfil, tombar a cabeça para o ombro saía ao contrário do real. Agora fica reto em vez de inventar.
- Nos vídeos do Nyck, conferido a olho em 8 quadros: a linha do nariz bate e as duas orelhas caem perto da orelha visível. Sem número.
- `acabar` ganhou `preparo`, `pouso` e `pairar`. Nos pulos dele: pé a até 0,2 cm/s, sem afundar, queda de 9,2 a 10,2 m/s². Com `pairar`, 5,5 a 6,4.
- Defeito corrigido: em animação sem passo, o próprio escorregão virava "esteira" e o pé preso derivava 3 cm/s.
- Não feitos: mão presa em objeto (falta objeto na cena), transição com inércia e boneco de pano (são do motor do jogo).

## Roadmap, etapa 1: cabeça (02/01/2027)

- A prova anterior usava cabeça careca de 45 px; nos vídeos do Nyck ela tem uns 200. `prova_de_cabeca.py` usa o tamanho real e cabelo.
- WHENet sozinha: 6 a 8° até 60°, 25° de perfil, 50° de costas. Os pontos: 11 a 16° até 60°, 11 a 17° de perfil. Juntas, em 5 vistas fora do ajuste:

| Cabeça | Antes | Agora |
|---|---|---|
| até 60° | 11,5° | 5,8° |
| 60 a 100° | 15,3° | 11,7° |
| mais de 100° | 26,0° | 26,3° |

- Meta de 10°: atingida até 60°, **não atingida de perfil** (11,7°). Num ensaio sem a referência do "reto" dava 9,1°, mas nos vídeos reais isso
  apontava o rosto baixo demais, então não foi usado. Preferi o que acerta na pessoa de verdade.
- O "reto" do Nyck fica uns 11° abaixo do que os pontos dizem; visto a olho, a correção acerta a linha do olhar no vídeo 1 (1 s de rosto à vista).
- No vídeo 2 a rede não teve nenhum quadro confiável: ficou só pelas orelhas, com aviso.

## Roadmap, etapa 2: roupa larga e luz ruim (02/01/2027)

- `vestir.py` + `prova_de_captura.py --roupa --luz`: seis condições em 3 vistas, mais quatro casos de conferência (70°, 110° e -90° com calça larga
  no escuro; casaco comprido no escuro).
- Cada dificuldade sozinha piorou pouco. Calça larga com escuro: a captura recusava o andar em 3 de 4 vistas, e 8 a 22 de 90 quadros tinham as
  pernas trocadas. Com continuidade + ritmo ficaram 1 a 6, e o andar foi achado em todas.
- Clarear, limpar o ruído e somar quadros antes do rastreio: não melhorou ou piorou. Não usado.
- Erro meu pego na conferência: a primeira versão do ritmo ignorava que na diagonal um pé fica sempre à frente, e achou um ritmo dobrado no
  Xbot a 20°. Corrigido, com teste.
- Nas 37 capturas antigas (vídeos do Nyck, Gemini e provas) a continuidade não mexeu em nenhuma e o ritmo, em até 2% dos quadros; período igual em todas.
- Meta (até 5° pior que o manequim liso, ou aviso): cumprida. Casaco comprido no escuro passa de 5° no joelho, e o aviso aparece.
- Achado, fora da meta: os BRAÇOS erram 8 a 14° em qualquer condição, até na boa. Nunca tinham sido medidos.
- Limite: tecido de geometria simples, sem simulação; pessoa sem textura; só o andar foi medido. Vídeo real com roupa larga ainda falta.

## Braços (02/01/2027, ideia do Nyck: ragdoll para calibrar o corpo)

- Diagnóstico: de lado, o balanço visto na imagem estava certo (acordo 0,91); a abertura do braço, que é profundidade, saía 23° em quem não abria.
- Do ragdoll serve o corpo (osso fixo, limite, peso, inércia), resolvido no clipe inteiro. A queda não serve: ragdoll não tem intenção.
- A primeira versão parecia ótima só no andar (17 → 5°) e PIORAVA com os braços abrindo (11 → 48°): o peso puxava demais. Agora o puxão cede
  longe do repouso. Por isso a prova passou a ter erguer, socar, abrir e um movimento solto.
- O tamanho do braço é lido de cada pessoa. No Nyck, braço 0,56 a 0,63 e antebraço 0,46 a 0,55 do tronco.
- Resultado, braços à vista: andar 15,2 → 5,6°; Mixamo 17,5 → 13,1°; gestos 24,5 → 20,8°. O número do andar é otimista: esse movimento é do
  próprio banco, e o balanço comum usado de frente se parece com ele. O do Mixamo é o mais honesto.
- Pioram: abrir de frente (18 → 27° num braço) e na diagonal (17 → 22°). Abrir e avançar o braço se parecem na imagem.

## Pernas e tronco (02/01/2027)

- `bracos.py` virou `membros.py`: a mesma conta serve à perna, com outros tamanhos, limites e o joelho dobrando para trás.
- Pernas, no caminho inteiro (`clipe.de_captura`): agachar, chutar e girar o tronco 10,2 → 7,9°; dois movimentos soltos, fora do ajuste, 20,1 → 15,7°.
  Nenhum parâmetro foi mexido por causa disso: os palpites iniciais já eram os melhores. Pior caso: chute na diagonal, perna que chuta, 4 → 10°.
  Agachar de lado: a perna de trás, tapada pela da frente, continua em 31°.
- Tronco (coluna de tamanho fixo, ombros, limite e inércia): **não entrou**. Ajuste 9,2 → 13,0°, fora do ajuste 10,8 → 19,4°. A distância entre os
  ombros muda de pessoa para pessoa e com o encolher deles, e a conta lê isso como giro: andando de frente o erro foi de 5 para 37°.
  Ideia para quem quiser tentar: aprender a largura dos ombros da pessoa num instante de frente, ou uma rede que veja a roupa do peito.
- Cabeça já era tratada como corpo rígido (`cabeca.py`).

## Roadmap, etapa 3: motor de jogo (02/01/2027)

- Godot 4.6.1, sem placa de vídeo. Corpo, rosto e mãos comparados vértice a vértice com a nossa conta, em 10 instantes: pior 0,07 mm lendo o
  arquivo direto e 2,9 mm pelo importador do editor, que reamostra e comprime a animação.
- `via_mov.py jogo`: projeto com parado, andar, correr, pular, gestos, mistura entre eles e ragdoll. `teste.gd` joga sozinho e mede.
- Defeitos que só o motor mostrou: (1) ossos do ragdoll na mesma camada da cápsula jogavam o personagem longe, a 110 m/s; (2) o pé patinava
  20 a 25 cm/s, porque a exportação não prendia o pé no manequim humano. Agora 1,3 cm/s andando e até 2,2 correndo.
- Ragdoll: cai, para em menos de 2 s, osso estica até 1,4 cm (folga do motor), não atravessa o chão.
- Falta: virar andando ainda patina 13 a 19 cm/s (pede animação de virada ou passo ajustado na hora); o pulo é no lugar; Unity e Unreal.
