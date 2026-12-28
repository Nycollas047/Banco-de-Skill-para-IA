# Modelo de evidências e verificador

## Como as peças se ligam

```
imagens / FPS / HDR ──> diagnostics.py ──> evidence.py ───────┐
                                                              ├──> relatório (L1–L5)
vídeo / quadros / áudio ────────────────> evidence_media.py ──┘          │
                                                                         v
                                             evidence_verifier.py <── --verify CLAIM
                                                         │
                                     status + evidência citada + conclusão permitida
```

O verificador lê só o relatório. Ele não reanalisa pixels nem som e não interpreta texto livre: quem
pergunta escolhe uma alegação (*claim*) de um catálogo fixo.

## Camadas

| Camada | Conteúdo | Imagem | Vídeo / áudio |
|---|---|---|---|
| L1 | medição, com id, unidade, método, região, confiabilidade | sim | sim |
| L2 | o que a medição significa | sim | sim |
| L3 | inferência perceptiva | sim | não |
| L4 | hipótese de diagnóstico | sim | não |
| L5 | recomendação | sim | não |

Vídeo e áudio param em L2 porque nenhum analisador deles emite diagnóstico.

## Status

| Status | Significa | O que fazer |
|---|---|---|
| `evidence_available` | há medições usáveis sobre o assunto | ler os valores e não passar de `allowed_conclusion` |
| `blocked` | há medições, mas algo as invalida para esta alegação | corrigir a causa (par, cena, banda inconclusiva) |
| `insufficient_evidence` | falta um tipo de entrada ou de medição | obter o que está em `missing_evidence` |
| `not_verifiable` | a VIA não tem instrumento para isso | usar outra fonte; não concluir |

`evidence_available` **não** quer dizer que a alegação é verdadeira.

## Regras fixas

São convenções do verificador, não limiares perceptivos.

| Regra | Valor |
|---|---|
| Log de frametime só conta se foi lido (`fps:status = ok`) | — |
| Mínimo de amostras no log | 10 |
| Log com cadência de gravação (`fps:recording_cadence`) bloqueia `stutter` e `frame_rate` | fonte declarada como vídeo, ou intervalos quase constantes (avisos de `fps.py`) |
| Perda de detalhe: `fine_structure_ratio` abaixo de / acima de | 0,90 / 1,10 |
| Perda de detalhe: blocos com textura que perderam, ganharam ou amoleceram, a partir de | 10 % |
| Cor e luz: "nada mudou" quando todas as variações ficam até | tom 0,004 (mediana, contraste local) e 0,02 (histograma); cor ΔE 1,0 e saturação 0,005 |

`detail_loss` devolve `direction` por candidata: `less`, `more`, `mixed`, `none` ou `unknown`. Desde a 5.6.0 a direção vem só de `fidelity.detail_direction` (detalhe fino dividido pelo médio, por bloco), que cancela brilho, sombra e névoa. O texto a seguir descreve as versões anteriores. A participação é usada
no lugar de `frequency.high_power_ratio` porque um ganho de brilho ou contraste multiplica a potência
(cerca do ganho ao quadrado) sem mudar o detalhe. Baixar a resolução de render e reduzir ruído com força
apagam detalhe de forma parecida; a VIA **não** separa as duas causas.

Quando o par foi alinhado com `--register`, a conclusão permitida avisa que a perda não se separa da
reamostragem.

## Alegações

| Claim | Precisa de | Bloqueios principais |
|---|---|---|
| `ghosting` | sequência | teste de rastro: no máximo candidato; bloqueado sem fundo descoberto |
| `flicker` | sequência | câmera ou cena nunca parada |
| `shimmering` | sequência | não há detector; alternância de bordas sobe também com movimento |
| `stutter`, `frame_rate` | log de frametime (`--fps-csv`) | log ilegível, curto ou com cadência de gravação; vídeo mede a gravação |
| `dropped_frames` | vídeo ou quadros com timestamps | quadro repetido não é quadro perdido |
| `pixel_difference` | par A/B | par não comparável |
| `detail_loss` | par A/B comparável com textura (`fidelity`, sempre ligado) | par não comparável; sinais em conflito são declarados |
| `quality_better` | intenção e avaliação humana | sempre `not_verifiable` |
| `blur` | imagem | banda inconclusiva 15–22 |
| `hdr_brightness` | arquivo HDR verificado | SDR ou codificação não verificável |
| `physical_temperature`, `shader_cost`, `upscaler` | dados que pixels não têm | sempre `not_verifiable` |
| `audio_clipping`, `loudness` | áudio | janela curta, muda ou layout não suportado |
| `av_offset` | vídeo com `--av-sync` e eventos claros | eventos insuficientes ou ambíguos |
| `sound_source`, `av_causality`, `medical_diagnosis` | fora do alcance | sempre `not_verifiable` |

## Uso

```bash
via a.png b.png --analyzers all,edge,frequency --verify detail_loss,quality_better
via --video jogo.mp4 --report r.json --verify flicker,stutter
via --from-report r.json --verify av_offset        # sem reanalisar
via --verify ghosting                              # sem entrada: diz o que falta
via --list-claims
```

(`via` = `python3 scripts/analyze_visual_inference.py`.)

A saída também traz `diagnostics_audit`: cada diagnóstico do relatório marcado como
`stands_on_measurements`, `limited`, `blocked` ou `unsupported`. Numa comparação, `also_in_reference`
marca o alerta que a referência também recebe: a presença dele sozinha não é uma diferença.

## Visão de resposta (`--answer`)

Serve para quem vai responder uma pessoa, inclusive um agente de IA. A fonte única é `via/reading.py`.

```
relatório ──> verificador ──> answer_contract ──> brief ──> facts ──> not_measured
                              (antes de qualquer número)
```

| Parte | Conteúdo |
|---|---|
| `can_state` | o que as medições sustentam |
| `cannot_state` | a frase que nunca pode ser dita para cada alegação |
| `say_instead` | a resposta honesta quando falta base |
| `must_mention` | condições que acompanham a resposta (compressão, HUD, texto na tela, confiabilidade) |
| `unconfirmed` | diagnósticos, sempre como hipótese, com o que conferir antes |
| `facts` | valor, unidade, escopo, `reads_as` e `do_not_read_as` |
| `not_measured` | `value: null` com o motivo; nunca zero nem campo ausente |

O `status` antigo foi mantido (o exemplo da especificação o usa). `reading` é o nome neutro:

| `status` | `reading` |
|---|---|
| `evidence_available` | `has_usable_measurements` |
| `blocked` | `blocked_by_condition` |
| `insufficient_evidence` | `missing_input` |
| `not_verifiable` | `no_instrument` |

Sem `--verify`, as perguntas são escolhidas pelo tipo de entrada, incluindo as que mais enganam
(upscaler, shader, FPS). `evaluations/v4/reading_traps.json` guarda as perguntas-armadilha; os testes
garantem que o aviso está na saída, **não** que um leitor vá respeitá-lo.

## Limites

- Um relatório salvo é tratado como dado: o formato é conferido, mas os valores não são recalculados.
  Um relatório editado à mão engana o verificador.
- As regras são limiares fixos, testados com material sintético e sem calibração humana.
- O catálogo não cobre toda pergunta possível. Fora dele, vale o que o relatório e o bom senso permitem.
- `--frames` sem `--motion` (modo experimental antigo) não gera relatório nem verificação.
