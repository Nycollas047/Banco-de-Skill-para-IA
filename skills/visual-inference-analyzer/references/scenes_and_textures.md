# Scenes and textures for image generators (SceneLang)

For a model that can generate images, or a person who uses a generator. **SceneLang says what was asked
for; VIA measures what came back.** Experimental: tested on synthetic pictures only, never on the output
of a real generator.

```
idea ──► scene.yaml ──► prompt + guide ──► generator ──► picture
             ▲                                              │
             │                                   the model marks boxes
             │                                              ▼
        cena.next.yaml ◄── corrections ◄── checks ◄── SceneLang rules + VIA measures
```

| Part | Who does it |
|---|---|
| Turn the person's idea into `scene.yaml` | the model |
| Validate the scene, check its layout, write the prompt and the guide | SceneLang (copy in `scripts/vendor/`) |
| Generate the picture | the person's generator; VIA generates nothing |
| Say where each element appeared (`boxes.json`) | the model looking at the picture, or the person |
| Measure inside those boxes, turn failures into corrections | SceneLang + VIA |

## Flow for a scene

```bash
python3 scripts/analyze_visual_inference.py --scenelang scene.yaml --out-dir rodada0
# generate with rodada0/prompt.txt (guia.png too, if the generator takes a reference), then:
python3 scripts/analyze_visual_inference.py picture.png --scenelang scene.yaml --boxes boxes.json --out-dir rodada1
# next round: the written scene plus the previous report
python3 scripts/analyze_visual_inference.py picture2.png --scenelang rodada1/cena.next.yaml --boxes boxes2.json \
    --previous-round rodada1/cena_relatorio.json --out-dir rodada2
```

Minimal scene (labels and descriptions go into the prompt, so write them in the person's language):

```yaml
scene: "Cristal na caverna"
canvas: {ratio: "16:9"}
style: "pintura digital"
intent: {focal: crystal}
entities:
  - {id: rock, kind: terrain, label: "a rocha", desc: "rocha escura", plane: background, box: [0.0, 0.0, 1.0, 1.0]}
  - {id: hero, kind: character, label: "a heroína", desc: "heroína de capa", plane: midground, box: [0.55, 0.3, 0.2, 0.6]}
  - {id: crystal, kind: prop, label: "o cristal", desc: "cristal turquesa", plane: foreground, box: [0.15, 0.3, 0.2, 0.3], brightness: max, saturation: max}
asserts: ["left_of(crystal, hero)"]
```

The full format is SceneLang's one-page guide (Portuguese):
`PYTHONPATH=scripts/vendor python3 -m scenelang primer`.

`boxes.json`: fractions `[x, y, width, height]` from the top left; `null` for an element that did not appear.
`pedido_caixas.txt` is the request with the ids.

```json
{"rock": [0, 0, 1, 1], "hero": [0.58, 0.28, 0.18, 0.62], "crystal": null}
```

**Marking boxes is the model's job.** Look at the generated picture and mark what is really there, before
reading the requested boxes: copying the request back makes every position rule pass by construction.

An element marked `null` is a failed `presente(id)` check, and the next prompt asks for it. That one is the
observer's report, not a pixel measure.

Each rule ends as `measured_pass`, `measured_fail` or `not_verifiable`. No box or no instrument is never
"met". `brightness: max` and `saturation: max` are failed by VIA when more than 2% of the pixels outside the
element's box beat it.

## Repeatable textures

```yaml
# texture.yaml
desc: "parede de pedra antiga com musgo"
material: {base: stone, finish: matte}   # optional; SceneLang's closed material words
colors: ["#6b6a63", "#4d5a3a"]           # optional, up to 8
style: "pintado à mão"                   # optional
size: 1024x1024
repeat: both                             # both | horizontal | vertical
```

```bash
python3 scripts/analyze_visual_inference.py --texture-request texture.yaml            # prints the prompt
python3 scripts/analyze_visual_inference.py --texture-request texture.yaml --texture surface.png --out-dir t1
python3 scripts/analyze_visual_inference.py --texture surface.png --out-dir t1        # any picture, no request
```

| Check | What is measured | What it does not say |
|---|---|---|
| Seam | color step across the wrapped border against the steps inside | a broken rhythm with no step (look at the mosaic) |
| Uneven light | brightness plane and centre against border | whether it is painted shadow or the material itself |
| Frame | all four borders lighter or darker | |
| Landmark | a few small areas far from the rest, which will be seen repeating | whether it is meant to be there; faint or very large patches can be missed |

`*_mosaico.png` is the 3×3 repetition and `*_mosaico_marcado.png` marks the tile borders and the landmarks.
Show the person both: the mosaic is what a player would see. The thresholds are heuristic, and the check
neither makes nor judges material maps.

## From the picture to material maps

```bash
python3 scripts/analyze_visual_inference.py --texture-convert surface.png --out-dir m1
python3 scripts/analyze_visual_inference.py --texture-convert surface.png --texture-size 1024 --height-invert --out-dir m1
```

| File | What it is | How far to trust it |
|---|---|---|
| `*_cor.png` | the picture at a power-of-two size, seam mixed away when one was found | the input's own pixels, resampled or mixed |
| `*_altura_estimada.png` | 16-bit height | **estimate**: lighter is higher, which is wrong for dark paint or a light mortar (`--height-invert`) |
| `*_normal_opengl_estimada.png`, `*_normal_directx_estimada.png` | the same normals with green up or down | **estimate**, derived from that height (`--normal-strength`) |
| `*_rugosidade_palpite.png` | roughness between 0.65 and 0.95 | **guess**: a starting value to tune by hand |
| `*_mosaico.png`, `textura_conversao.json` | 3x3 preview and the record of what was done | |

`--seam auto` (default) mixes only the borders where a step was found, `fix` always mixes and `keep` never
does. The mix overlays a half-shifted copy near the borders: in bricks and tiles it doubles lines, so look
at the mosaic. `--flatten-light` removes slow brightness changes, including ones that belong to the
material. A `--texture-request` file, if given, limits the repeat to its direction. No metalness or
occlusion maps are made, and nothing was tried inside a game engine yet.

## A reference picture

`--scene-draft reference.png [--mood ...]` writes its dominant colors as a scene `palette` and, as comments,
the measured light and temperature. It does not describe what is in the picture.

## Dependencies

| Feature | Needs |
|---|---|
| Scene prompt, textures, scene draft | PyYAML |
| Checking a picture against a scene | PyYAML and SciPy |
| `guia.png` (optional) | an SVG converter such as `rsvg-convert`; without one the step runs and says the guide was skipped |

`pip install PyYAML scipy`, or `pip install "visual-inference-analyzer[scenes]"` plus SceneLang. The rest of
VIA does not import either. The copy in `scripts/vendor/` is unedited; `VENDORED.json` records the commit and
the hash of every file, and `tools/vendor_scenelang.py` renews it from a clean checkout.
