---
name: "visual-inference-analyzer"
description: >-
  Critically analyze single images or compare multiple images (games—polished or in-development,
  stylized or photorealistic—real photographs, artwork, and UI), and measure video, frame sequences,
  audio and frametime logs, using Visual Inference, spatial detail grids, lightweight ROI,
  light-flow/entropy, directional oversharpening and noise-vs-detail separation, and geometrically
  validated A/B diffs (PSNR, luma/chroma MAE, SSIM-lite). Produces explicit 5-layer evidence-linked
  diagnostics with rule-based confidence caps, input quality and A/B comparability checks, and
  concrete P0/P1/P2 project decisions. Also reads art direction (light, color, composition, mood as
  a hypothesis) and suggests visual resources for a game scene, such as bounce light, materials,
  animation and composition, and builds a color guide with shader values. Checks contact shadow,
  depth, ambient occlusion, mesh LOD, ray tracing and frame cost. For image generators: writes scene
  prompts, checks the result and texture seams.
---

# Visual Inference Analyzer

Version 5.15.0 · NumPy + Pillow, CPU only · measures pictures, video, audio and frame logs, and says what each figure cannot prove

The tool measures; you look, think and explain. A wrong reading makes you change the wrong thing.

## Start here

**One picture or pair?** See *Which tool*.

**More than one problem to fix, or several captures or changes** (a report, a game, a shader, a series)? Work inside an organised folder. State lives in files, so a new chat or smaller model can resume:

```bash
python3 scripts/workspace.py start analise-via --name "Meu jogo" --style low_poly --goal "o que a pessoa quer"
python3 scripts/workspace.py next analise-via      # prints ONE step, with the command. Do it. Run next again.
```

1. If the folder already exists, read its `LEIA-PRIMEIRO.md` before anything else, then run `next`.
2. Do only the step printed. Do not plan three steps ahead, and do not mark by hand what the tool checks in files.
3. Never invent the person's approval. Show them the plan, wait, and copy their words into the note.
4. **Several problems?** Register every one before fixing any: `item analise-via add "P0: ..." "P1: ..."`. Fix, then `item ... fixed ID` and `item ... verify ID --proof FILE` (a file made after the fix). Optimizing? `protect` what must survive.
5. **Before saying you finished**, run `finish analise-via` and paste its report. If it refuses, you have not finished. Code only, no pictures: `start ... --only-items`.
6. Captures scattered? `import analise-via antes=PASTA1 "nome da etapa"=PASTA2` copies them in; the originals stay.

Details: [workspace.md](./references/workspace.md).

## Which tool

| The person wants | Run | Read first |
| --- | --- | --- |
| Look at one picture | `analyze_visual_inference.py IMG --style STYLE --answer` | [style profiles](./references/estudo/style_profiles.md) |
| Compare before and after | `analyze_visual_inference.py --compare-dirs BEFORE AFTER --same-camera --out-dir DIR` | [comparing versions](./references/comparing_versions.md) |
| Compare with rain, particles or a target look | add `--noise-dir BEFORE_AGAIN`, `--target-dir LOOK`, `--jobs 3` | same page |
| New shader or setting: changes and cost | `--compare-dirs`, `--fps-compare OLD NEW`, `--noise-dir`, `--zoom-at x,y`, `--maps banding` | [home recipe](./references/comparing_versions.md) |
| Change colors, light, fog | `analyze_visual_inference.py IMG [REFERENCE] --palette` (`--ignore-sky`) | [color guide](./references/color_guide.md) |
| Art direction, ideas for a scene | `analyze_visual_inference.py IMG --suggest` | [art direction](./references/art_direction.md) |
| "Something looks wrong and I can't say what" | order in [visual integration](./references/estudo/integracao_visual.md) | same page |
| Perspective, isometric, camera angle, parallax (`--layers`) | `perspective.py IMG --find --svg n.svg` | [perspective guide](./references/estudo/perspective_guide.md) |
| Shadow at the feet, mesh, ray tracing, cost | `scene_tools.py --help` | [project decisions](./references/estudo/project_decisions.md) |
| Pixel art grid | `scene_tools.py pixels IMG` | [style profiles](./references/estudo/style_profiles.md) |
| FPS or frametime log | `analyze_visual_inference.py --fps-csv LOG.csv --answer` | [metrics](./references/metrics.md) |
| Video, flicker, ghosting | `analyze_visual_inference.py --video CLIP --answer` | [video, AMD docs](./references/video_and_temporal.md) |
| HDR: nits, black, wide color | `analyze_visual_inference.py --video CLIP --check-hdr --answer` (or an HDR image) | [HDR video](./references/hdr_video.md) |
| Audio | `analyze_visual_inference.py --audio FILE --answer` | [audio](./references/audio_analysis.md) |
| Prompt, texture or check for an image generator; material maps (height and normal are estimates, roughness a guess) | `--scenelang`, `--texture`, `--texture-convert` | [scenes and textures](./references/scenes_and_textures.md) |
| A video that shows the findings | `--replay-dir DIR` | [replay studio](./references/replay_studio.md) |
| Know where to look in a long video | `--video CLIP --scan --out-dir DIR`: cuts, still-camera stretches, dark, frozen and pulsing parts, each stretch with its `--video-start`. Run it before `--panel` or `--regions`; check the `*_trechos.png` sheet. `--thumbnails`; scene medians: `--compare-segments` | [video](./references/video_and_temporal.md) |
| See a map along a video, original on the left and map on the right | `--video CLIP --panel light_flow,binary_entropy --out-dir DIR` (or `all`). You cannot watch it: read the `*_quadros.png` sheet and the per-frame numbers in `*_painel.json`; add `--regions r.json` for a brightness graph of fixed regions; give the person the `.mp4`. A/B of two moments or two captures: add `--compare-start S` or `--compare-video FILE` | [video](./references/video_and_temporal.md) |
| Any other option | `--help`, `--list-capabilities` | [full manual](./references/full_manual.md) |

Scripts: `scripts/`. Index: [references/README.md](./references/README.md).

## Rules that always hold

1. **Look at the picture yourself, at full size.** The tool does not see a house without windows, green grass under snow, or a button over text. No alert does not mean no defect. With two pictures, write 3 differences of shape before reading any number.
2. **Declare the style** (`--style`). Flat faces are not a defect in low-poly, nor are few colors in pixel art. Each style has its own way of being wrong.
3. **Read `--answer` in this order:** `cannot_state` and `unconfirmed` (never say these), `say_instead` and `must_mention`, then `can_state` and `facts`. A `null` means unknown, not zero.
4. **Equal averages hide local damage.** In a comparison, open the picture at every place listed under *Onde mudou*.
5. **Capture every reference scene again after every change.** A scene nobody captured is a scene that may have broken.
6. **Never tune a game to move a number.** One change at a time, same camera, then compare. Ask what got worse, not only what improved.
7. **Say how sure you are:** measured, probable, or could not be measured. `unknown` and `weak` mean no answer: do not quote the figure. Never claim `High` confidence with compressed, reduced or undeclared-style input.
8. **Never invent** pixel counts, render resolution, FPS, camera data, the upscaler, shader cost or real temperature. A single picture says nothing about time.
9. **A video is not the game.** A sped-up or converted video has frames blended two by two, which looks like ghosting. An "HDR on/off" video is usually SDR and shows nothing about HDR.
10. **Lost detail, blur, halo and noise on compressed input** may come from the capture. Pass `--source-lossy` for frames taken from video.
11. Run `python3 scripts/self_check.py` once per installed copy. If a line fails, base nothing on that measurement.

## Before changing the person's project

**PT:** **Antes de alterar qualquer coisa, apresente problema, mudança, risco e verificação, e aguarde a aprovação do usuário.**

**EN:** **Before changing anything, present the problem, proposed change, risk, and verification plan, and wait for the user's approval.**

**Delegated work:** an explicit and complete request ("make the next version while I sleep") is the approval for what it covers: stay inside it, keep the previous version, report each change, risk and check. Deleting, publishing, another project or a cost still needs a question.

## How to answer the person

Use their language and plain words. For each finding that matters: what is happening, how it was measured in one sentence, the figure and what it means, what it cannot prove, and the next action. Rank by importance: `P0` breaks the experience, `P1` clearly hurts it, `P2` is worth a look. Do not hand over a list of metrics, and do not repeat an alert you checked by eye and found false: say that it was false and why.
