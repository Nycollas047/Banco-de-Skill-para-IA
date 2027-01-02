---
name: realtime-3d-pipeline
description: >
  Skill de arquitetura, auditoria e otimização de 3D em tempo real com 34 técnicas (visual,
  otimização, empacotamento, frame pacing e frame generation), comportamento de memória por
  camadas e perfis Vulkan. Adota o hardware informado pelo usuário; na ausência, aplica o
  perfil padrão (4 cores CPU, 16 GB RAM, 4 GB VRAM, SSD SATA). Use ao planejar, auditar ou
  otimizar um jogo ou cena 3D em tempo real: FPS baixo, engasgos, falta de VRAM, streaming,
  iluminação dentro do orçamento ou frame generation.
---

# Real-Time 3D Pipeline Skill

## Como as partes se encaixam

```
[Entrada do Usuário]
  ├─► Informou hardware? ──► usa o alvo declarado
  └─► Não informou?      ──► assume DEFAULT_4C_4VRAM_SATA (4 cores, 16 GB RAM, 4 GB VRAM, SSD SATA)
            │
            ▼
[Gate 0: Escopo Travado + Perfil Vulkan]
            │
            ▼
[Bloco B (19–30): Otimização, Memória & Streaming SATA] ──► Baseline medido
            │
            ▼
[Bloco A (01–18): Visual & Iluminação sob teto de 4 GB VRAM]
            │
            ▼
[Gate 1: Frame Pacing (31) + Soft Cap RAM/VRAM]
            │
            ▼
[Bloco C (32–34): Síntese Temporal / Frame Gen]
```

Com outro hardware declarado, o teto de VRAM é o dele, não 4 GB.

## 1. Regra de Hardware (Override do Usuário + Fallback)
- **Prioridade:** Sempre usar o hardware e as metas declaradas pelo usuário.
- **Fallback automático (`DEFAULT_4C_4VRAM_SATA`):** Se o usuário não informar especificações, assumir:
  - **CPU:** 4 cores (priorizar baixo *overhead* de *draw calls* e *worker threads* enxutas)
  - **RAM:** 16 GB (sem *caches* ou *staging* duplicados sem teto)
  - **VRAM:** 4 GB (teto rígido de texturas, *shadow maps* e *render targets*)
  - **Armazenamento:** SSD SATA (streaming sequencial/em blocos, sem depender de leitura aleatória agressiva)
  - **API alvo padrão:** Vulkan com *pipeline cache* antecipado (compatível com Linux/Proton, Windows e perfis derivados)

## 2. Gates de Controle (Anti-retrabalho)
### Gate 0 — Escopo & Orçamento (obrigatório antes de recomendar 01–34)
- Exigir: `estado_do_escopo` (`travado` ou `prototipo_validado`), `meta_fps` e `alvo_hardware` (ou aplicar fallback `DEFAULT_4C_4VRAM_SATA`).
- **Perfil Vulkan:** escolher na seção 3 o perfil mais próximo do alvo e dizer qual foi.
- **Se o escopo não estiver travado:** bloquear a entrega da lista de técnicas e devolver apenas um checklist curto do que falta fechar.

### Gate 1 — Cadência & Memória (obrigatório antes de habilitar Frame Gen)
- **Memória:** *soft cap* em **75–80%** e *hard cap* em **90–95%** de RAM/VRAM. São pontos de partida de projeto, não norma; em Vulkan, o orçamento real de cada *heap* pode ser lido com `VK_EXT_memory_budget`, quando o driver oferecer.
- **Cadência:** *p95/p99 frame time* estável antes de ligar interpolação de quadros.
- **Proibição:** nunca recomendar *frame generation* (34) para mascarar *stutter* ou falta de *VRAM*.
- **FPS base:** é o FPS renderizado, medido com *frame generation* desligado e depois do *upscaling*, nunca o FPS exibido. Estabilidade sozinha não basta: 20 FPS cravados reprovam.

| FPS base | Decisão |
| :--- | :--- |
| Abaixo de 30 | Bloquear |
| 30 a 59 | Não recomendar. Exceção: FSR Frame Generation 4.0.2, que a AMD diz ter projetado para 30 ou mais; avisar de artefatos e latência e testar na cena |
| 60 ou mais | Pode seguir, se o resto do Gate 1 passar |

Fontes, conferidas em 2027-01-02:
- AMD, [página do FSR Frame Generation](https://gpuopen.com/amd-fsr-framegeneration/): melhor a partir de 60 FPS; abaixo de 30, evitar.
- AMD, [manual da *swapchain*](https://gpuopen.com/manuals/fsr_sdk/techniques/frame-interpolation-swap-chain/): 4.0.2 projetada para 30 ou mais; 3.1.x, para 60.
- NVIDIA (DLSS) e outros fornecedores: não encontramos mínimo oficial (no caso da NVIDIA, nos guias em texto do Streamline). Usar 60 e dizer que é escolha desta skill, não regra do fornecedor.

| # | Técnica do Gate 1 | Pré-condição | Risco / Cuidado |
| :--- | :--- | :--- | :--- |
| 31 | Frame pacing | *Baseline* medido (sem *stutter* de *streaming*/shader) | Fila alta ou *micro-stutter* |

## 3. Perfis Vulkan
| Perfil | Características | Prioridade de arquitetura |
| :--- | :--- | :--- |
| `DEFAULT_4C_4VRAM_SATA` | 4C, 16 GB RAM, 4 GB VRAM, SSD SATA | *Batching* forte, *trim sheets*, *LOD* cedo, *mip streaming* enxuto |
| `UMA_HANDHELD` | APU / memória unificada (ex.: Steam Deck / Proton) | Evitar cópia dupla CPU/GPU; *soft cap* agressivo no *pool* compartilhado |
| `TILE_MOBILE` | GPUs Android baseadas em *tile* | *Render passes* explícitos, *transient attachments*, *discard/load ops* |
| `DESKTOP_DISCRETE` | GPU dedicada com folga de VRAM/banda | Escalar *cascades*, *volumetrics* e *async compute* sob *profiler* |

## 4. Comportamento de Memória por Camada
| Camada | O que fica | Regra operacional |
| :--- | :--- | :--- |
| **Quente (fixa na cena)** | Câmera, malhas base, *trim sheets*, *shaders* ativos, *pools* mínimos | Pré-alocar no *load*; zero alocação no *frame loop* |
| **Morna (streaming SATA)** | Chunks vizinhos, *LODs* intermediários, *mips* sob demanda | Leitura em blocos com *budget* por frame; cancelar pedidos antigos |
| **Efêmera (scratch/frame)** | *Staging buffers*, *render targets* temporários, partículas | Reuso via *ring buffer* / *object pooling*; liberar *staging* após *upload* |
| **Fria (evictável)** | *Assets* fora da área, *mips* altos distantes, *caches* antigos | *Eviction* por LRU + prioridade semântica ao atingir *soft cap* |

## 5. Matriz das 34 Técnicas (Ordem de Pipeline)

### Bloco B — Otimização, Memória e Empacotamento (19–30) — *Aplicar primeiro*
| # | Técnica | Papel | Risco / Cuidado |
| :--- | :--- | :--- | :--- |
| 19 | Frustum culling | Descarta o que está fora da câmera | *Pop-in* por *bounding box* ruim |
| 20 | Occlusion culling | Descarta o que está oculto atrás de oclusores | Custo de CPU em cenas muito abertas |
| 21 | Draw call batching | Reduz chamadas à GPU (vital em 4 cores) | Quebra por *uniforms*/materiais únicos |
| 22 | Level of detail (LOD) | Simplifica malhas à distância | *Popping* sem *dither*/faixa segura |
| 23 | Billboard impostors | Planos/imagens para objetos distantes | Perda de paralaxe em zoom |
| 24 | Light baking | Pré-calcula luz/sombra estática | Não reage a mudanças em *runtime* |
| 25 | Object pooling | Reusa entidades/partículas sem realocar | Estado residual não limpo |
| 26 | Mesh quantization | Reduz peso de vértices em VRAM/SATA | Perda de precisão em mapas grandes |
| 27 | Trim sheets | Reaproveita textura em múltiplas peças | Repetição visível em planos amplos |
| 28 | Tree shaking | Remove código morto do *bundle* | Corte acidental de código dinâmico |
| 29 | Audio synthesis | Gera sons sem arquivos externos pesados | Menor realismo em sons orgânicos |
| 30 | Procedural generation | Varia cenário a partir de *seed* | Casos de borda em colisão/rota |

**Antes do Bloco A:** medir o *baseline* (*p95/p99 frame time*, pico de RAM/VRAM, *draw calls*).

### Bloco A — Qualidade Visual e Iluminação (01–18) — *Aplicar sob teto de budget*
| # | Técnica | Papel | Risco / Cuidado |
| :--- | :--- | :--- | :--- |
| 01 | Procedural noise | Quebra superfícies uniformes | Custo ALU em pixels pequenos |
| 02 | Normal maps | Relevo direcional de micro-superfície | Costuras UV / tangentes quebradas |
| 03 | Bump mapping | Relevo a partir de um mapa de altura de 1 canal (leve em memória) | Fraco em ângulos rasantes; na GPU pode custar mais que *normal map* |
| 04 | Roughness | Controla brilho fosco/especular | Calibração PBR inconsistente |
| 05 | HDRI sky | Iluminação e reflexo ambiente base | Bandas/ruído em *mip* baixo |
| 06 | Practical lights | Luzes locais motivadas | Custo por sobreposição de luzes |
| 07 | Soft shadows | Penumbra coerente com distância | *Shadow acne* / *peter-panning* |
| 08 | Ambient occlusion | Escurece cantos e frestas | Dupla oclusão com *light baking* |
| 09 | Planar reflection | Reflexo em superfícies planas | Passe extra caro em 4 GB VRAM |
| 10 | Water refraction | Distorção/visão do fundo na água | Artefatos em bordas de profundidade |
| 11 | Subsurface scattering | Luz atravessando folhas/materiais | *Blur* excessivo ou vazamento |
| 12 | Particles | Poeira, folhas, detritos | *Overdraw* de transparência |
| 13 | Volumetric light | Feixes/atmosfera visível | *Banding* e custo de *ray marching* |
| 14 | Instance scattering | Densidade procedural via código | Saturação de *fillrate* e VRAM |
| 15 | Depth of field | Foco seletivo de câmera | Embaçar HUD/leitura crítica |
| 16 | Motion blur | Desfoque de movimento rápido | Fantasmas em giros bruscos |
| 17 | Bloom | Halo em emissivos fortes | Lavar contraste global |
| 18 | Color grade | Ajuste tonal final | Mascarar iluminação base ruim |

### Bloco C — Síntese Temporal (32–34) — *Último estágio, depois do Gate 1*
| # | Técnica | Pré-condição | Risco / Cuidado |
| :--- | :--- | :--- | :--- |
| 32 | Motion vectors & disocclusion | Deltas de câmera/malha consistentes | Halos e rasgos em bordas |
| 33 | HUD / UI decoupling | Interface fora do passe interpolado | Texto tremendo ou fantasma |
| 34 | Frame generation | **Gate 1 aprovado** (inclui FPS base) + margem de VRAM/latência | *Input lag* e estranheza em cortes |

## 6. Protocolo de Resposta do Modelo
1. **Declarar perfil ativo:** hardware do usuário ou `DEFAULT_4C_4VRAM_SATA`.
2. **Checar Gate 0:** se o escopo estiver aberto, bloquear e pedir só os dados faltantes.
3. **Diagnosticar gargalo:** CPU (4 cores/*draw calls*), GPU (*fillrate*/ALU), VRAM (4 GB) ou I/O (SSD SATA).
4. **Selecionar subconjunto mínimo:** primeiro Bloco B (19–30), medir o *baseline*, depois Bloco A (01–18), então o Gate 1 com *frame pacing* (31) e, só se ele passar, o Bloco C (32–34).
5. **Definir critério de aceite:** *p99 frame time*, pico de RAM/VRAM (< *soft cap*), *draw calls*, bytes e inspeção de artefatos.
6. **Não inventar números:** sem medição do usuário, apresentar o gargalo como hipótese e dizer o que medir.
