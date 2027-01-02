# Como usar a VIA Movimento (guia para pessoa ou modelo)

Não reescreva código para usar. Primeira vez: `python obter_modelos.py`.

## 1. Antes de extrair, olhe o banco

`python via_mov.py banco --banco MEU_BANCO`. Se já existe um clipe que serve, use. Editar um clipe parecido costuma dar
resultado melhor do que capturar de novo.

## 2. Do vídeo ao clipe

```bash
python via_mov.py achar VIDEO --saida S            # abra S/achados.png e escolha com o olho
python via_mov.py extrair VIDEO --de 3.4 --ate 4.1 --nome ataque_garra --serve atacar \
       --descricao "Varre com o braço esquerdo por cima da cabeça." --banco MEU_BANCO
```

Saem **dois** arquivos: `ataque_garra.json` (editar) e `ataque_garra.mp4` (olhar: vídeo, captura crua, clipe de frente e
de lado). Use `--ciclo` no que repete. `--limpeza 2` alisa mais; `0.5` guarda golpe rápido.

Vídeo filmado de cima: `--inclinacao GRAUS`. Testado num vídeo a 18,7°: as pernas melhoraram, o tronco passou do ponto.

Leia os avisos. "ficou neutra" quer dizer que o vídeo não mostrou aquela parte: complete à mão e diga isso à pessoa.

**Rosto, num vídeo de perto:**

```bash
python via_mov.py rosto VIDEO --de 2 --ate 5 --neutro 2.2 --nome raiva_minha --serve raiva \
       --descricao "Fecha a cara e mostra os dentes." --banco MEU_BANCO
```

A prévia mostra o vídeo e o manequim lado a lado. `--neutro` é um segundo em que o rosto está relaxado: sem ele a
expressão sai pela metade. Para pôr no corpo, use o clipe como `gesto` numa receita
([GUIA-DE-MOVIMENTO.md](GUIA-DE-MOVIMENTO.md)). Confie nesta ordem: boca abrir, pálpebras, olhar, sorriso, dentes,
sobrancelhas. Nariz, olho arregalado e o meio da sobrancelha só existem à mão.

### Mãos e dedos

```
python via_mov.py mao VIDEO --ate 7 --neutro 1.5 --nome pinca --serve mao,pegar --descricao "..." --banco meu_banco
python via_mov.py extrair VIDEO ... --maos            # corpo inteiro, lendo também os dedos
```

- De perto, com a mão inteira no quadro. `--neutro` é um instante com a palma virada para a câmera.
- Cada dedo é um número: 0 esticado, 1 fechado. `garra` fecha só a ponta; `punho` tem `dobra`, `desvia` e `gira` em graus.
- Prontos no banco: `mao_punho`, `mao_aberta`, `mao_aponta`, `mao_agarra`, `mao_garra`, `mao_acena`. Entram como gesto numa receita.
- Dedo apontado para a câmera e mão de costas saem menos certos. No `--maos`, só os dedos: o punho precisa da mão de perto.
- No Minecraft os dedos não aparecem: o boneco de blocos não os tem.
- A mão da prévia é a do manequim humano (malha CC0), direita e esquerda. Sem os modelos baixados, sai uma mais simples.

As duas mãos em 3D, para Blender, Godot, Unity ou Unreal, com 16 ossos cada:

```
python via_mov.py mao3d --saida S                          # paradas
python via_mov.py mao3d mao_punho minha_mao --banco meu_banco --saida S   # com a animação de cada clipe
```

### Alguém andando: `--marcha`

```
python via_mov.py extrair VIDEO --de 1 --ate 4 --nome meu_andar --serve andar --descricao "..." --ciclo --marcha --banco meu_banco
```

| Como foi filmado | De onde vêm as pernas |
| --- | --- |
| **De lado**, cruzando a tela (o melhor) | medidas no próprio vídeo, cada perna por si, média das passadas |
| De frente ou de costas | completadas: o vídeo dá o ritmo, o pé da frente e o avanço; as curvas são de andar comum |
| De frente, com a mesma pessoa já filmada de lado | completadas com as curvas **dela**: `--andar pessoa.json` no lugar de `--marcha` |

```
python via_mov.py andar lado.mp4 --de 1 --ate 4 --saida ida.json          # mede uma ida; faça outra para o outro lado
python via_mov.py andar ida.json volta.json --saida pessoa.json           # junta as duas
```

- Câmera parada na altura do quadril, corpo inteiro no quadro, passada e meia ou mais, nada na frente das pernas.
- Não use para mancar, arrastar, correr ou zumbi: apagaria o jeito próprio. Sem ritmo de andar, o comando recusa.
- O tornozelo entra junto (`pe_d`, `pe_e`: `ponta` > 0 ergue a ponta, < 0 ergue o calcanhar). Só aparece no manequim humano. O rastreio
  enxerga menos calcanhar do que há: no empurrão, a olho, o pé real ergue uns 20° a mais.
- O braço que o corpo tapa é completado com o outro, meia passada depois. Os avisos do clipe dizem tudo o que não veio do vídeo.

### Quanto dá para confiar na captura de quem anda

Erro médio em graus, com resposta exata (`prova_de_captura.py`: 3 andares, 9 vistas, manequim liso):

| Vista | Quadril | Joelho | Situação |
| --- | --- | --- | --- |
| de lado, `--marcha` | 4 | 4 a 5 | confiável |
| outra vista, com `--andar` da mesma pessoa | 4 a 6 | 4 a 8 | confiável |
| outra vista, só `--marcha` | 2 a 11 | 3 a 20 | serve de rascunho |
| `--andar` de OUTRA pessoa | 4 a 16 | 8 a 21 | não use |
| sem `--marcha`, de frente ou de costas | 14 a 21 | 12 a 38 | não use |

### Movimento de lado que não é andar: `--perfil`

Pulo, agachar, dar um passo e parar. Câmera parada, pessoa de perfil. Pernas e altura do pulo saem medidas quadro a quadro, e o aviso diz se o
tempo no ar combina com a gravidade (vídeo gerado por IA costuma não combinar).

### Cabeça

Duas testemunhas: as orelhas, olhos, nariz e boca como objeto rígido (`cabeca.py`), e uma rede que olha o recorte da cabeça (`rede_cabeca.py`, opcional).
A rede só entra nos quadros em que seis recortes dela concordam; esses quadros também ensinam qual é o "reto" daquela pessoa.

| Cabeça em relação à câmera | Erro do nariz na prova (mediana) |
|---|---|
| até 60° | 6° |
| 60 a 100° (perfil) | 12° |
| mais de 100° (rosto escondido) | 26 a 30°, com aviso |

**Grave começando com 1 s de rosto virado para a câmera**: sem isso o subir e descer da cabeça sai menor que o real, e o programa avisa.
De perfil, a inclinação para o ombro não aparece na imagem e fica reta. `prova_de_cabeca.py` refaz a medição.

### Braços

`membros.py` trata o braço como o do ragdoll: dois ossos que não esticam, limites de junta, peso e inércia. Quem move é o vídeo, não a queda.
Assim a profundidade sai do braço que faria menos força, e não do chute do modelo de pontos.

| Movimento (erro médio da direção, braços à vista) | Antes | Agora |
|---|---|---|
| andar, com e sem roupa larga e luz ruim | 15° | 6° |
| andar de dois personagens do Mixamo, fora do ajuste | 18° | 13° |
| erguer, socar, abrir, movimento solto | 25° | 21° |

Andando, o braço tapado pelo corpo faz o do outro, meia passada depois; de frente o vaivém é o comum de quem anda. Os dois saem com aviso.
Fora do andar, braço tapado não é medido. Abrir os braços de frente para a câmera ainda pode sair pior que antes.

### Pernas fora do andar

`membros.py` faz o mesmo com a coxa e a canela de quem agacha, chuta ou se mexe solto.

| Movimento (erro médio da direção da coxa e da canela) | Antes | Agora |
|---|---|---|
| agachar, chutar, girar o tronco (usados no ajuste) | 10° | 8° |
| dois movimentos soltos, fora do ajuste | 20° | 16° |

Não entra em quem dá meia-volta, nem em quem anda (ali vale `marcha.py`), nem com `--perfil`.
Tronco: o mesmo jeito foi testado e **piorou** (11 → 19° fora do ajuste), então não entrou. Ombro largo ou peito girado são iguais na imagem.
O tronco erra de 3 a 9° em pé e de 10 a 20° quando a pessoa torce o corpo.

### Roupa larga e luz ruim

Medido num personagem vestido e filmado no escuro, sempre de movimento conhecido (andar, de lado, erro em graus):

| Condição | Quadril | Joelho |
|---|---|---|
| justa, luz boa | 4 | 5 |
| justa, no escuro ou contra a luz | 4 | 5 a 7 |
| calça larga, luz boa | 4 | 6 |
| casaco comprido, luz boa | 5 | 10 |
| calça larga **e** escuro | 5 a 7 | 8 a 10, com aviso |
| casaco comprido **e** escuro | 7 | 13, com aviso |

Uma dificuldade de cada vez quase não atrapalha; duas juntas, sim. O que quebrava era o modelo trocar a perna esquerda pela direita, e isso agora é
arrumado (`capturar.destrocar_pernas`, `marcha.destrocar`). Clarear o vídeo antes não ajudou. Para refazer: `prova_de_captura.py --roupa larga --luz escura`.

### Palco: chão, parede com régua e gravidade

`python via_mov.py palco NOME --saida S` põe o clipe num chão a 0 m, com grade de 50 cm e parede com metros, e confere:

| Pergunta | Como responde |
|---|---|
| O pé toca o chão? | menor altura da malha do pé: verde tocando, amarelo no ar, vermelho abaixo do chão |
| Está caindo certo? | queda do centro de massa no ar, contra 9,81 m/s² |
| O pé escorrega? | quanto o pé apoiado anda, em cm/s |

`--assentar` corrige só a altura e o lugar do quadril (os ângulos ficam); se a queda estiver muito longe da gravidade, avisa em vez de mexer,
porque pode ser estilo. `extrair --perfil` já faz isso sozinho. O palco é um mundo plano: não conhece degrau, mesa nem rampa.

### Acabamento de uma animação pronta: `acabar`

```
python via_mov.py acabar personagem.glb --animacao walk --saida S                          # o que costuma servir
python via_mov.py acabar personagem.glb --animacao walk --efeitos pe,contra=8 --saida S    # escolhendo
```

Funciona em `.glb` com esqueleto do Mixamo, do Unreal ou nosso, sem vídeo. Sai o mesmo arquivo com uma animação a mais; a original fica.

| Efeito | O que faz |
| --- | --- |
| `pe` | pé apoiado não desliza (é o único que corrige defeito medido) |
| `contra` | peito gira contra as pernas; só completa o que falta |
| `atraso` | antebraço, mão e cabeça chegam depois |
| `antecipa` | recuo antes do gesto e sobra depois |
| `preparo` | só em pulo: agacha um pouco mais antes de sair do chão |
| `pouso` | só em pulo: absorve a queda como mola, na medida da velocidade em que chega |
| `pairar` | só em pulo: mais tempo no alto. Quebra a gravidade de propósito, e o `palco` vai acusar |
| `inclina` | tronco para a frente |

Os quatro últimos são gosto: mostre o antes e o depois. Mão que segura objeto não combina com `atraso`.

### O personagem 3D inteiro, separado ou junto

```
python via_mov.py corpo3d --saida S                                                    # parado
python via_mov.py corpo3d corpo=andar_normal rosto=rosto_raiva maos=mao_punho --saida S   # cada parte com o seu clipe
```

Saem `inteiro.glb`, `corpo.glb`, `rosto.glb`, `maos.glb` e `previa.mp4`.

- Os quatro têm o **mesmo esqueleto** (55 ossos, mesmos nomes) e a mesma animação. Trabalhe numa parte só e, ao juntar, ela encaixa.
- Em `inteiro.glb` as três partes continuam sendo objetos separados. O rosto leva 16 formas (shape keys), uma por expressão.
- Trocar só a mão ou só o rosto: rode de novo com outro clipe naquela parte.
- O gesto mais comprido manda na duração; o andar dá voltas inteiras até ele acabar.
- O programa completa o que o vídeo não deu: clavícula, tornozelo (menos em clipe feito com `--marcha`), e mão sem clipe fica relaxada. Não diga que veio do vídeo.
- Precisa de `obter_modelos.py`. Conferido no validador oficial do glTF, no Blender 5.3 e no Godot 4.6.1.

### Num motor de jogo: `jogo`

```
python via_mov.py jogo --saida S                                                       # com os clipes do laboratório
python via_mov.py jogo andar=meu_andar pular=meu_pulo acenar --banco MEU --saida S     # com os seus
```

Sai um projeto do Godot pronto: abra o `project.godot` e aperte F5. Anda, corre, pula, faz gestos e solta o corpo (ragdoll, tecla R).
Papéis: `parado`, `andar`, `correr`, `pular`, `gesto`. O pé apoiado é preso na exportação e a velocidade de cada andar vai em `animacoes.json`.
Para outro motor, use o `personagem.glb` e essas velocidades. Conferido no Godot 4.6.1; Unity e Unreal não foram testados.

### Sem escrever ângulo nenhum: `pedir` e `mudar`

```
python via_mov.py menu                                                   # as palavras que servem
python via_mov.py pedir pedido.json --saida S                            # escolhe, ajusta, monta a árvore; sai RECIBO.md e o vídeo
python via_mov.py mudar andar_normal "braços mais altos" "mais lento" --saida S
python via_mov.py kit --saida S                                          # zip para outro modelo (Gemini, por exemplo)
```

É o caminho indicado para modelo que se perde com ângulos. O guia dele é o `KIT.md`.

### O vídeo é de um personagem de blocos

`extrair` e `rosto` só enxergam gente. Para zumbi, Steve e parecidos:

```
python via_mov.py blocos VIDEO --parte corpo --caixa X,TOPO,PE --virado 90 --bracos 70 --ate 4 \
    --nome zumbi_anda --serve andar,zumbi --descricao "..." --ciclo --banco meu_banco
python via_mov.py blocos VIDEO --parte rosto --caixa ESQ,TOPO,DIR,QUEIXO --neutro 0.2 --ate 10 \
    --nome rosto_zumbi --serve raiva --descricao "..." --banco meu_banco
```

- `--caixa` é em pixels do vídeo, no primeiro quadro do trecho (no rosto, no instante neutro). `X` é o meio do quadril.
- `--virado`: 0 de frente, 90 andando para a direita da tela, -90 para a esquerda. Erro de uns 10° ele corrige.
- `--fundo-da-cor-da-pele` quando há mato atrás de personagem verde.
- Abra a `folha.png` que ele indica: vídeo e boneco lado a lado. O número de acordo ajuda, mas quem decide é o olho.
- **De lado** mede bem perna, tronco e braço. **De frente** não mede perna: ela sai neutra. Abrir o braço e tombar só se veem de frente.
- Fundo liso, corpo inteiro e uma luz só ajudam muito. Leva perto de meio segundo por quadro.

## 3. Refinar à mão

Cada linha de `poses` é um instante. Junta que não aparece vale 0 (em pé, braço solto).

| Junta | Ângulos (graus) |
| --- | --- |
| `coluna`, `cabeca` | `inclina` + frente · `tomba` + esquerda dele · `gira` + esquerda dele |
| `braco_d/e`, `perna_d/e` | `frente` + para a frente · `abre` + para longe do corpo · `gira` + para fora |
| `cotovelo_d/e`, `joelho_d/e` | `dobra`, de 0 para cima |
| `boca` | `abre`, `sorri` (negativo = cantos para baixo), `bico`, `estica`, `dentes`: 0 a 1 |
| `olhos` | `fecha`, `arregala` 0 a 1 · `lado` + esquerda dele, `alto`: -1 a 1. Um olho só: `olho_d/e` `fecha` |
| `sobrancelha_d/e`, `nariz` | `sobe` -1 a 1 (negativo = desce), `dentro` 0 a 1 · `franze` 0 a 1 |
| `quadril` `sobe` | só para pulo; em pernas. O pé mais baixo já fica no chão sozinho |

O mesmo número nos dois lados é a pose espelhada. Receitas que funcionam:

- **Golpe:** recuo (anticipação) → batida → segura um instante → volta. A batida é o intervalo mais curto.
- **Andar:** 4 poses por passo (toca, desce, passa, sobe) e as mesmas 4 espelhadas na outra metade.
- **Peso:** o tronco se move antes; braço e cabeça chegam um pouco depois.
- **Mão acima da cabeça:** `braco` `frente` 170 a 180, `cotovelo` 20 a 45.
- **Braço cruzando o rosto:** `frente` 95 com `gira` -60. Com o braço já para a frente, quem cruza é `gira`, não `abre`.
- **Mais lento ou rápido:** multiplique todos os `t` e a `duracao_s`.

Depois: `python via_mov.py conferir ARQUIVO.json` e `python via_mov.py ver NOME --banco MEU_BANCO --saida S`.

Para ver para onde um osso aponta e em que eixo ele roda, use a esfera: `ver NOME --esfera antebraco_d ...`.
Para a mão filmada de perto: `python via_mov.py esfera VIDEO --parte mao --nome N --saida S` (o boneco ainda não tem mão).

**Conferir contra o vídeo com um agente:** `revisar` e `apurar`, explicados no [AGENTE.md](AGENTE.md).

**Conferir e ver na câmera do jogo:** `medir NOME`, `ver NOME --camera 45`, `distancia golpe_soco parado_respira`.

**Duas ações ao mesmo tempo** (correr e olhar o relógio): escreva uma receita, sem animar de novo. Veja o
[GUIA-DE-MOVIMENTO.md](GUIA-DE-MOVIMENTO.md).

## 4. Comportamento: a árvore

```json
{"nome": "guarda", "descricao": "Vigia; persegue e soca.", "velocidade_m_s": 1.2, "mistura_s": 0.2, "arvore":
  {"se": "atacando", "entao": {"clipe": "golpe_soco", "mistura_s": 0.08}, "senao":
  {"se": "andando",  "entao": {"mistura": {"por": "velocidade", "1.3": "andar_normal", "2.8": "correr"}}, "senao":
                              {"clipe": "parado_atento"}}}}
```

A árvore pergunta de cima para baixo: o mais urgente vem primeiro. `mistura_s` é a passagem entre clipes: curta (0,08) em
golpe, longa (0,3) em repouso. Clipe sem ciclo toca até o fim antes de trocar. Perguntas que existem: `morto`, `atacando`,
`andando`, `com_alvo`, `no_ar`, `velocidade > 1.0`, `vida < 0.3`, e `não` na frente (`não andando`).

`python via_mov.py montar guarda.json --banco MEU_BANCO --saida S` faz o mod e `guarda.mp4`, que passa por todos os ramos e
escreve na tela qual clipe toca e por quê.

## Gravar bem

Corpo inteiro, celular apoiado, boa luz, 2 s parado no começo. De lado para andar; de frente e de perto, num segundo
vídeo, para o rosto: comece relaxado por 2 s, com luz clara na cara e sem legenda por cima da boca.

## Não prometa

Profundidade certa com uma câmera, dedos, emoção, nem que funciona no jogo antes de alguém abrir.
Clipe tirado de vídeo ou jogo de outra pessoa serve para estudo: não publique no repositório.
