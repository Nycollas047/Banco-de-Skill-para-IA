# VIA Movimento

Extrai movimento de vídeo e transforma em **animação e comportamento para bonecos 3D** de jogos e projetos animados.
**Funciona em parte e está aberto a quem quiser melhorar: [CONTRIBUIR.md](CONTRIBUIR.md) · [English](CONTRIBUTING.en.md).**
Laboratório da VIA, experimental: o código fica aqui, fora do pacote que se instala.

```
vídeo ─► achar ─► extrair ──► clipe.json ─► BANCO ─► personagem.json ─► montar ─► jogo
         (VIA)    captura +    poucas       o que é    árvore de           .icmod, .mcaddon
                  limpeza      poses        e quando   decisão             e prévia .mp4
                               editáveis    usar
```

Uma porta de entrada, `via_mov.py`, e três arquivos que uma pessoa ou um modelo lê e edita:

| Arquivo | O que é | Onde |
| --- | --- | --- |
| clipe | uma animação em poses com ângulos de nome claro (`joelho_d: {dobra: 40}`) | `banco/` ou a sua pasta |
| banco | a lista dos clipes, com descrição e para que servem | `via_mov.py banco` |
| personagem | a árvore que escolhe o clipe e mistura na passagem | `personagens/` |

**Para usar: [COMO-USAR.md](COMO-USAR.md).** O que ainda falta: [ROADMAP.md](ROADMAP.md). Medidas, falhas achadas e
decisões, por data: [HISTORICO.md](HISTORICO.md). Licenças: [LICENCAS.md](LICENCAS.md).

## Peças

| Etapa | Módulos |
| --- | --- |
| Entrada | `via_mov.py` |
| Captura | `capturar.py` (modo livre), `rosto.py`, `rastreio.py`, `detector.py`, `medidas.py`, `estabilidade.py` |
| Clipe e limpeza | `clipe.py` |
| Revisão por agente | `agente.py`, guia em [AGENTE.md](AGENTE.md) |
| Ações ao mesmo tempo | `camadas.py`: receita base + gesto, guia em [GUIA-DE-MOVIMENTO.md](GUIA-DE-MOVIMENTO.md) |
| Colisão e pé no chão | `solido.py` |
| Prova com resposta exata | `prova_de_captura.py`: filma um movimento conhecido e diz o erro da captura em graus |
| Cabeça, também de perfil | `cabeca.py`: cabeça rígida encaixada nos pontos do rosto; acha a orelha escondida |
| Giro da cabeça pela imagem (opcional) | `rede_cabeca.py`: rede WHENet (Huawei, BSD-3-Clause), convertida aqui; `prova_de_cabeca.py` mede o erro |
| Roupa larga e luz ruim de mentira, para as provas | `vestir.py`: calça larga, casaco comprido, escuro e contraluz sem mexer no corpo |
| Braços e pernas com osso fixo, limite, peso e inércia | `membros.py`: a parte do ragdoll que serve para medir |
| Projeto jogável no Godot | `motor.py` e a pasta `godot/`: personagem, animações, velocidade do passo e ragdoll |
| Chão, contato e gravidade | `palco.py`: cena com grade e régua, queda contra 9,81 m/s², pé que toca, afunda ou escorrega |
| Acabamento de `.glb` pronto | `acabamento.py`: pé preso, contra-rotação, atraso, antecipação, inclinação, em qualquer esqueleto conhecido |
| Pernas de quem anda | `marcha.py`: ritmo e avanço medidos na imagem, quadril e joelho completados |
| Medidas de um clipe | `fisica.py` |
| Câmera do jogo | `camera_jogo.py` |
| Ver direção e giro | `esfera.py` (mão ou tronco filmados), `ver --esfera` (osso de um clipe) |
| Pedido em palavras e kit | `pedido.py`, explicado em [KIT.md](KIT.md): o modelo escolhe, o programa faz as contas |
| Mãos | `maos.py` (números ↔ 21 pontos), `mao3d.py` (as duas mãos do manequim humano, e o `.glb`), `dedos.py` (acha as mãos no corpo) |
| Personagem 3D inteiro | `corpo3d.py` (corpo, rosto e mãos num esqueleto só; separa e junta), `glb.py` (grava e lê `.glb`) |
| Conector com a VIA normal | `via_normal.py` (a única porta: acha a VIA e confere as funções), `ponte.py`, explicado em [CONECTORES.md](CONECTORES.md): **o agente começa por ali** |
| Personagem de blocos | `blocos.py` (corpo: desenha o boneco e ajusta até coincidir), `rosto_blocos.py` (rosto: desentorta o quadrado e mede) |
| Rosto | `rosto.py` (pontos), `malha_fina.py` (pálpebra, lábio e íris), `expressao.py` (pontos → curvas), `face3d.py` (manequim) |
| Testemunha | `testemunha.py`: a VIA confere pelos pixels todo ponto capturado |
| Comportamento | `arvore.py` |
| Jogo | `minecraft.py`, `previa_mod.py`, `malha.py`, `esqueleto.py` |
| Captura medida no chão (câmera parada, avançado) | `varios.py`, `pos_processo.py` e o que eles importam |
| Estudos antigos, sem uso no caminho acima | `legado/` |

### O que está em `legado/` e por quê

| Arquivo | Situação |
| --- | --- |
| `conferir_marcas.py` | guardar: régua contra juntas marcadas à mão, serve para medir mudanças na captura |
| `revisor.py`, `prova_de_captura.py` | as boas ideias (folha às cegas, erro plantado) foram para `agente.py`; este revisor é o da captura com chão |
| `pov.py`, `corpo.py` | guardar: primeira pessoa; o corpo inferido erra demais para virar animação |
| `lente.py`, `marcar_pessoas.py` | ferramentas de apoio de estudos pontuais |
| `mod.py` | substituído por `via_mov.py montar`; pode ser apagado |

Testes: `python -m pytest -q testes`.

## Limites

- Uma câmera só: a profundidade é estimativa. Parte do corpo que o vídeo não mostra volta ao neutro e é avisada.
- O rig tem 11 ossos: sem mãos, dedos nem pés. No Minecraft o rosto tem boca, dentes, pálpebra, pupila e sobrancelha; canto da boca, bico e nariz só aparecem no manequim.
- A expressão é movimento medido, não emoção. Precisa de luz, rosto a menos de 32° da câmera e um instante neutro.
- A limpeza tira tremor, não conserta pose errada. Golpe muito rápido perde um pouco de amplitude (`--limpeza 0.5`).
- A colisão usa as caixas do boneco de blocos; outro modelo 3D precisa das medidas dele.
- A câmera do jogo é desenhada sem perspectiva (vale para câmera distante).
- Só o Minecraft Bedrock tem exportador. O clipe e a árvore não dependem dele.
