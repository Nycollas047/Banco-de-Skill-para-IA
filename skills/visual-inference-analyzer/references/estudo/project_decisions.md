# Do número à decisão no projeto

Leia antes de mudar shader, luz, malha, sombra ou arte com base em uma medida.

```
pergunta → medida certa → explicação rival → opinião com certeza → UM ajuste → mesma cena de novo
```

## Antes de tudo

1. Rode `python3 scripts/self_check.py`. Se algo falhar, não use aquela medida para mudar código.
2. Pergunte a intenção: o que a cena deve fazer sentir e o que o jogador precisa ver primeiro.
3. Escolha a medida pela pergunta, não pela que chamou atenção.
4. **Nunca ajuste o jogo para um número subir.** Entropia, contraste, bordas, PSNR e densidade não são metas.

## Como formar opinião

| Degrau | O que há | Como falar |
|---|---|---|
| 1 | só o que se vê | "parece"; peça outra captura |
| 2 | uma medida e o olho concordam | "provável"; cite a explicação rival |
| 3 | mesma câmera, só um efeito mudado | "este efeito fez isto nesta cena" |
| 4 | várias cenas + tempo de GPU + pessoas | "recomendo", com o custo |

Uma opinião útil diz: o que foi visto, a causa mais provável, o que a derrubaria, um ajuste e como conferir.
Medida e olho discordam? Mostre os dois e não mexa no código ainda.

## Leituras que já enganaram agentes

| Medida mexeu | Parece | Pode ser só |
|---|---|---|
| menos bordas ou menos "detalhe fino" | perda de detalhe | cena mais escura, sombra nova, névoa |
| mais bordas ou mais pontos | mais qualidade | ruído, halo, serrilhado |
| contraste baixo | luz errada | névoa, neve, noite, arte plana |
| um canal de cor no máximo | céu estourado | azul saturado de propósito |
| ruído "nenhum" no quadro inteiro | imagem limpa | ruído só em um canto |
| PSNR ou SSIM pior | versão pior | a mudança que você pediu |
| contraste alto do personagem | boa integração | personagem com cara de colado |

Para perda de detalhe use `--verify detail_loss` ou `scene_tools.py detail`: os dois cancelam brilho e contraste.

## Ferramentas de cena

`python3 scripts/scene_tools.py FERRAMENTA --help`. `measured_*` veio da imagem ou do mapa de profundidade;
`calculated_from_your_numbers` é conta sobre o que você informou. `unknown` significa sem resposta, não "sem problema".

| Pergunta | Ferramenta | Precisa |
|---|---|---|
| O pé está ligado ao chão? | `contact` | ponto dos pés e largura do personagem |
| Há sombra fraca? Qual a força dela? | `ground` | vídeo com câmera parada, até 10 s |
| Está mesmo no lugar? | `depth` | profundidade 16 bits ou `.npy`, near, far, formato |
| O acabamento combina com o entorno? | `match` | contorno do personagem |
| Onde sumiu detalhe? | `detail` | duas capturas iguais |
| Onde a mudança aparece ao olho? | `flip` | duas capturas; `pip install flip-evaluator` |
| Onde pago sombreamento que ninguém vê? | `shading` (experimental) | captura do jogo sem compressão; `--map` e `--preview` para olhar |
| A malha é pesada nesta distância? | `lod` | `.obj`, ou triângulos e área |
| O mapa de sombra tem resolução? | `shadow` | tamanho e cobertura |
| O raio de oclusão aparece? | `ao` | raio em unidades do jogo |
| Quantos raios estou pedindo? | `rays` | tamanho, escala, amostras |
| Cabe no quadro? | `budget` | tempo por passe |

**Acerto do `contact`.** Em 24 pontos de um jogo real, julgados antes pelo olho de um agente: das 11 sombras nítidas,
8 confirmadas, 3 `unknown`, nenhuma negada. Em cenas sintéticas sem sombra, 42 alarmes falsos em 240, quase todos em piso de
tijolo. Leia assim: `no_darkening` é confiável; `darker_at_the_feet` em piso com desenho é pista, confira no olho.
Os limites foram ajustados com esses mesmos materiais. Um jogo e nenhum jogador: não é validação.

**Sombra fraca pede vídeo.** Com a câmera parada, `ground` reconstrói o chão sem o personagem e mostra sombras que o olho
quase não vê. Só serve onde o personagem saiu do lugar durante o trecho.

## Personagem e cenário

Ordem: posição, contato, direção da luz, acabamento, leitura do caminho.

| Achado | Causa provável | Primeiro ajuste |
|---|---|---|
| `depth`: touching + `contact`: no_darkening | falta sombra ou oclusão | sombra de contato simples |
| `depth`: feet_nearer / feet_behind | altura, colisão ou ordem de desenho | corrigir posição; sombra não resolve |
| `depth`: no_ground_depth | cenário pintado sem geometria | malha invisível de chão que receba sombra |
| `match`: crispness ou black_level distantes | acabamentos diferentes | aproximar nitidez e preto do personagem ao mapa |
| tudo certo e ainda confunde | chão, parede e obstáculo iguais | separar caminho por valor e cor |

- Sem sombra nem luz refletida, pessoas julgaram no acaso se uma caixa tocava o chão; com as duas, foi o melhor
  resultado ([Madison e colegas](https://link.springer.com/content/pdf/10.3758%2FBF03194461.pdf), 22 pessoas).
- Sombra estilizada pode funcionar: em realidade aumentada, a clara superou a escura
  ([estudo com 6 pessoas](https://ar5iv.arxiv.org/html/2201.01889)). Indício, não prova para jogos.
- Direção da luz: compare no olho o lado claro do personagem e o do cenário. Não há instrumento para isso aqui.
- Estranheza: diga "possível mistura de níveis de realismo", nunca "vale da estranheza medido". A
  [revisão de 17 estudos](https://pmc.ncbi.nlm.nih.gov/articles/PMC4392592/) apoia a mistura, não a curva
  original, e trata sobretudo de figuras humanas.
- Enjoo não se conclui de imagem parada.

### Perspectiva: desenho técnico por cima da cena

Ideia de Nyck, vinda do desenho de arquitetura: tirar a arte da frente e ver só a construção.

| Traço | Mostra |
|---|---|
| grosso vermelho, azul, verde | arestas reais usadas: duas direções do chão e a vertical |
| fino da mesma cor | caminho até o ponto de fuga |
| amarelo tracejado | horizonte |
| grade branca | quadrados do chão, se houver câmera única |
| caixa rosa | volume que a figura deveria ocupar |
| planta (`--plan`) | chão visto de cima; só o piso é fiel |

Guia completo, tipos de projeção e quando não acreditar: [perspective_guide.md](./perspective_guide.md).

1. Marque só arestas que são paralelas **no mundo**: três ou mais por direção, longas e afastadas entre si.
2. Leia `disagreement_deg`: até 1 converge; de 1 a 3 é solto; acima, não converge. Solto pode ser marca errada, peça torta de propósito ou pintura.
3. `camera: impossible` quer dizer que nenhuma câmera única vê aquelas três direções em ângulo reto.
4. `size_vs_same_figure`: marque a mesma figura, na **mesma pose**, em lugares diferentes. Tendência longe de 1,0 indica câmeras diferentes.
5. Lente fechada muda pouco o tamanho. Compare a diferença com o erro da marcação antes de concluir.
6. Para saber se a repintura entortou algo, meça o mesmo lugar no original e no novo.

### Objeto branco: a cor da luz

Ache algo branco no personagem (tênis, pelo, dente) e compare vermelho/azul com o mesmo chão em outro horário.
Se o chão muda muito e o branco quase não muda, o personagem não recebe a luz da cena.

### Personagem 3D sobre mapa pintado: o que comparar

1. **Força da sombra do personagem contra a sombra pintada no mesmo chão**, em cada horário. Direção certa com força muito
   diferente já faz o personagem parecer de outra camada.
2. **Cor do personagem quando o mapa muda de horário.** Se o chão esfria e o personagem não, ele se destaca como recorte.
3. **Objeto na frente do personagem.** Peça transparente mostra as pernas através dela e confunde quem está na frente.
4. **Lugar sem chão visível.** Pode ser regra do jogo (ponte invisível). Pergunte antes de chamar de defeito.

## Mapas de calor: qual abrir

| Dúvida | Mapa | Não significa |
|---|---|---|
| cor dominante ou destoante | `hue`, `saturation`, `palette` | cor certa ou errada |
| nitidez por área | `sharpness`, `local_contrast` | área lisa não é área borrada |
| excesso de detalhe | `heatmap`, `edge_density` | ruído também acende |
| grão ou ray tracing ruidoso | `noise_map` | textura fina também acende |
| luz e sombra | `luminance`, `light_flow` | temperatura; é cor falsa |
| antes e depois | `diff`, mapa de `detail`, mapa de `flip` | melhor ou pior |

Olhe a legenda e a escala, depois a captura no mesmo ponto. Vermelho não quer dizer erro.
`diff` responde quanto o pixel mudou; `flip`, quanto se nota; `detail`, se o detalhe sumiu.

## Malha por distância

- Pequeno demais custa caro porque a GPU sombreia blocos de 2×2 pixels. A Imagination sugere evitar menos de
  [32 pixels por triângulo](https://docs.imgtec.com/performance-guides/graphics-recommendations/html/topics/triangle-size.html)
  em PowerVR; um [teste antigo](https://www.g-truc.net/post-0662.html) viu impacto já em blocos de 8×8 com dois triângulos.
  O alvo padrão de `lod` (16) é ponto de partida: meça na sua placa.
- Preserve primeiro a silhueta, depois as articulações, e só então corte o miolo.
- Troca visível entre níveis: compare as duas malhas na distância da troca com `flip`, na mesma câmera.
  Use margem entre a distância de ida e a de volta para não piscar.
- Malha leve não conserta gargalo de pixel. Veja `budget` antes.

## Sombra

| Sintoma | Causa comum | Ordem |
|---|---|---|
| riscos na própria superfície | pouca precisão, bias baixo | reduzir cobertura, depois bias |
| sombra solta do pé | bias alto | baixar bias; bias pela inclinação |
| borda em blocos | texel grande na tela | cascata, cobertura, filtro |
| borda andando com a câmera | mapa se move entre texels | prender a projeção ao texel |

Referência: [técnicas para mapas de sombra, Microsoft](https://learn.microsoft.com/en-us/windows/win32/dxtecharts/common-techniques-to-improve-shadow-depth-maps).

## Oclusão ambiente

- Serve para cantos e contato, não substitui a sombra da luz principal.
- Aplique na luz ambiente. Escurecendo a luz direta, a cena fica suja.
- Ajuste nesta ordem: raio, força, desfoque. Confira o raio na tela com `ao`.
- Oclusão de tela só conhece o que está no quadro e na profundidade. Sem profundidade no mapa pintado, ela não funciona ali.
- Halo escuro em volta do personagem: raio grande ou limite de profundidade frouxo.
- Referência aberta: [FidelityFX CACAO](https://github.com/GPUOpen-Effects/FidelityFX-CACAO) (MIT).

## Ray tracing

- Decida pelo que falta: contato, reflexo ou luz indireta. Um efeito por vez.
- Ruído cai com a raiz das amostras: metade do ruído pede quatro vezes os raios (`rays`).
- Por isso se usa pouca amostra mais denoiser. O [denoiser de sombra da AMD](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/denoiser/)
  foi feito para no máximo um raio por pixel.
- Veja o sinal **antes** do denoiser, com o filtro temporal desligado. Ruim na entrada, o denoiser só esconde.
- `SHP-NOISE-LOCAL` aponta grão em parte do quadro. Grão já filtrado escapa em um quadro só: grave vídeo parado e em movimento.
- Custos a medir separados: montar a estrutura, traçar, sombrear o que foi atingido, denoiser. A NVIDIA sugere até
  [2 ms para a estrutura](https://developer.nvidia.com/blog/rtx-best-practices/).
- Antes de ligar, compare com sombra de contato em tela e mapa de sombra. Em placa modesta, elas podem bastar.

## Upscaling e FSR

- Compare na mesma resolução de saída, parado e em movimento.
- O FSR 3 pede cor, profundidade e movimento; áreas sem movimento correto (água, partículas, reflexo) precisam de máscara
  ([manual](https://gpuopen.com/manuals/fsr_sdk/techniques/super-resolution-upscaler/)). Rastro nesses pontos sugere integração, não o algoritmo.
- `detail` "less" + bordas nítidas: resolução interna baixa. `more` + halo: nitidez exagerada.
- FSR Diamond: anunciado; em dezembro de 2026 não havia método publicado. Não use como parâmetro.

## Custo

1. A imagem não diz custo. Use tempo por passe da GPU (RenderDoc, Radeon GPU Profiler ou consultas de tempo do Vulkan).
2. Mude a resolução: o tempo caiu junto? O peso está nos pixels. Não caiu? Geometria, CPU ou memória.
3. Ataque o maior passe do `budget`. Metade de um passe de 5% dá 2,5%.
4. Passes se sobrepõem; consultas de tempo são [aproximadas](https://docs.vulkan.org/samples/latest/samples/api/timestamp_queries/README.html). Confirme no tempo do quadro inteiro.
5. Relate em milissegundos, com placa, resolução e cena. FPS sozinho engana.
6. Olhe p99 e engasgos, não só a média.

## Decisão de arte

- Estilo próprio não é defeito. Vira problema se impedir de ver onde pisar, para onde ir ou o que ataca.
- Ofereça duas ou três rotas (luz, material, composição) com ganho, custo e risco. A pessoa escolhe.
- Guarde o que é marca do jogo: anote cores, contornos e texturas que não podem mudar antes de "melhorar".
- Um ajuste por vez, mesma câmera, dia, noite e caverna.

## Formato da resposta

```
O que vi:
Medida (ferramenta, valor, o que ela não diz):
Causa provável / explicação rival:
Certeza: medido | provável | hipótese
Ajuste único:
Custo esperado e como medir:
Como saber se funcionou / quando desfazer:
```
