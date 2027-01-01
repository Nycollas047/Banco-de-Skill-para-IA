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
