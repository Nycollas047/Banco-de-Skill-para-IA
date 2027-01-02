# Full manual

Everything the short [SKILL.md](../SKILL.md) points to, in one place. Read the section you need, not the whole file.

Separate **objective pixel measurements** from **human perceptual inference**, execute only the analyzers and maps needed, and translate corroborated signals into concrete project decisions (`P0 / P1 / P2`). Never soften real defects with polite filler, never misread intentional art style as a bug, and never claim `High` confidence when input data or context is insufficient.

Read [visual-inference-theory.md](./visual-inference-theory.md) for mathematical definitions, style taxonomy, confidence hard-cap rules, lightweight ROI math, and the **Temporal Analysis Feasibility Study**.

## Modes

- **Mode A — Single image audit:** Spatial density grid (`detail_gini`, `center_periphery_ratio`, Harris `IP/MP`), lightweight ROI & border HUD check, photometric/Otsu bimodality/clipping, directional oversharpening + noise-vs-detail separation, and 5-layer diagnostics (`P0/P1/P2`).
- **Mode B — A/B comparison (2+ images):** First image is the `100%` reference. Enforces a **Geometric Parity Guard** (`> 2%` aspect-ratio delta refuses silent stretched pixel diff under default `--align-mode error`), supports optional translational auto-alignment (`--auto-align`, refusing SSIM if alignment fails), computes relative interest-point retention (`%`), strictly monotonic `float64` `PSNR` (`null` + `psnr_infinite=true` when bit-identical), luma/chroma `MAE`, `SSIM-lite`, `% changed`, and both `oversharpening_inflation_warning` (`<= ref` pixels) and `upscaled_oversharpening_warning` (`> ref` pixels).
- **Mode C — Temporal / FPS CSV Telemetry (`--fps-csv`):** Parses real frametime CSV logs (**PresentMon**, **CapFrameX**, **MangoHud**, or generic CSVs) standalone or alongside images. A log that mixes programs or swap chains is refused until one is chosen with `--fps-process`; a frametime unit is taken from the header or the log's fps column, and an implausible one is refused (`avg/median/1%/0.1% low FPS`, `p99/p99.9 ms`, stutter spikes, pacing CV, video-container caveat). When `FrameType` marks generated frames, the figures count application frames and `displayed_fps` is given apart; PresentMon has no mark for NVIDIA DLSS frame generation, so never say generation was off. `--video` takes a log beside it: one report, two clocks. They are **not synchronized** unless the person gives `--sync-mark VIDEO_S:LOG_S` (ask for it; never invent one). Then each long frame gets `supports`, `contradicts` or `missing`: say the margin and that happening together is not cause. Video and frame sequences have their own experimental path (see *Video and sequences* below). Never infer runtime FPS, temporal shimmer, TAA smearing, or stutter from a single static image (`temporal confidence = 0.0 / Low`).

## Before changing a project

A wrong reading makes the agent program the wrong thing. So:

1. Run `python3 scripts/self_check.py` once per installed copy. If a line fails, do not base a change on that measurement.
2. Read [project_decisions.md](./estudo/project_decisions.md): which measure answers which question, readings that misled agents, how sure to sound, and shadows, ambient occlusion, ray tracing, mesh by distance, cost and art choices.
3. Never tune a game to move a metric. Change one effect, capture the same camera, compare.
4. For one place or one plan, use `python3 scripts/scene_tools.py`:

| Tool | Answers |
| --- | --- |
| `contact`, `depth`, `match` | dark patch joined to the feet, really touching the ground, finish close to the surroundings |
| `ground` | faint shadows, from a still-camera clip (needs ffmpeg) |
| `detail`, `flip` | where fine detail was lost (light cancelled out), where a person would notice the change |
| `shading` | where each shade could cover 2 or 4 pixels without showing (experimental; an upper bound, never FPS) |
| `lod`, `shadow`, `ao`, `rays`, `budget` | arithmetic on numbers you supply: triangle size, shadow texel, occlusion radius, ray count, frame time |

For a scene that looks wrong as a whole, draw over it with `python3 scripts/perspective.py IMAGE MARKS.json --svg o.svg --png o.png --plan floor.png`. You mark straight edges by looking (three or more per direction, in percent); the tool moves each mark onto the real edge and gives vanishing points, horizon, camera, floor squares and boxes. Look at the drawing before trusting it: a line on the wrong object spoils the result. See "Perspectiva" in the decisions guide.

Start with `python3 scripts/perspective.py IMAGE --find --png numbered.png`: it numbers the straight edges, and the marks file may then hold those numbers. The answer names the projection (1, 2 or 3 points, isometric, dimetric, trimetric, oblique) and which grid to use. Never quote a camera whose `state` is `weak`. No straight edges (grass, beach, rocks)? Mark round things lying flat with `circles`, a figure walking away with `walk`, and check the backdrop with `--scroll` (experimental). Scene with parallax, to study or rebuild? `perspective.py A.png --layers B.png C.png --png map.png` gives the speed of each layer, or the horizon of a 3D floor (experimental). `camera` also says `roll_deg`, `field_of_view_deg` and `shot`. Read [perspective_guide.md](./estudo/perspective_guide.md) first.

**Judge by the declared style, not by realism.** Pixel art, low-poly and cel shading each have their own way of being wrong: read [style_profiles.md](./estudo/style_profiles.md) before calling flatness, few colours or hard edges a defect. For pixel art run `python3 scripts/scene_tools.py pixels IMAGE`.

`unknown` means no answer, not "no problem". `flip` needs `pip install flip-evaluator`; ask before installing.

## Read this first

1. Start with `--summary`. It lists input flags, comparability verdicts and diagnoses in a few lines.
2. Fetch numbers with `--query "sharpness.*"` instead of loading the whole JSON; use `--report file.json` for the full L1-L5 report ([report-schema.md](./report-schema.md)).
3. Obey `reliability.level`: `insufficient` means answer "not enough data", `reduced` means say why.
4. In A/B, if `comparability.verdict` is not `comparable`, do **not** quote PSNR, MAE, SSIM or region differences as evidence of better or worse.
5. Flags `suspected_prior_compression` and `low_high_frequency_content` mean a blur, noise or banding finding may be a capture artifact.
6. `--video` / `--frames` analysis is experimental. A frametime CSV is not visual temporal evidence.

Formulas, ranges and failure cases for each metric: [metrics.md](./metrics.md).

## Comparing versions of a game or shader

Ready-made commands (add `--source-lossy` for frames taken from a video):

```bash
# 1. One capture, HUD left out
python3 ./scripts/analyze_visual_inference.py shot.png --exclude-rect 0,0,100,10 --summary
# 2. Without and with the shader, camera not moved
python3 ./scripts/analyze_visual_inference.py vanilla.png shader.png --same-camera --analyzers all,tone,chroma,vignette --answer
# 3. Many scenes: two folders with the same file names
python3 ./scripts/analyze_visual_inference.py --compare-dirs v100/ v110/ --out-dir ./compare
# 4. The same, telling a real change from noise and from the look wanted
python3 ./scripts/analyze_visual_inference.py --compare-dirs v100/ v110/ --same-camera --noise-dir v100_again/ --target-dir look/ --jobs 3
```

Capture the BEFORE version twice whenever particles, rain or clouds move, and pass the second folder as `--noise-dir`: without it, a small change proves nothing. `FID-BORDER` means only the border changed brightness, usually the game's own vignette fading: capture again before blaming the shader for blacks or contrast. `COL-STRAY` lists small spots of a color foreign to the scene: look at each place, because a lamp or a flower reads the same.

`--compare-dirs` prints a scene x measure x before x after table with new and resolved alerts (Portuguese by default, `--lang en`). Read [comparing_versions.md](./comparing_versions.md) before using `--same-camera`, `--same-camera-only`, `--scene`, `--foliage`, `--gpu-passes`, `--auto-regions` or `--diff-reports`: each rests on something the caller declares.

## Art direction: read the look and suggest visual resources

Use this when someone wants to understand a visual style, get closer to a look they like (another game, a renderer, an AI feature they do not have), or asks what to add to a scene.

```bash
# One frame: art reading and options
python3 ./scripts/analyze_visual_inference.py scene.png --suggest --mood somber --subject 30,40,20,50 --analyzers look
# Your version first, then the look you like (same instant, same camera): what the change is made of
python3 ./scripts/analyze_visual_inference.py mine.png target.png --suggest --analyzers look --out-dir out --maps value_study,look_layers --export-lut out/scene.cube
```

(`out` must exist for `--export-lut`.) Work like an art director and teacher:

1. **Intention first.** If the person said what the scene should feel like, pass `--mood`. If not, run without it, give the mood as a hypothesis and ask one short question. Never present a studio's intention as measured.
2. **Look before reading numbers.** Say in plain words where the light comes from, what is the main character, what the eye reaches first, what the materials are. VIA sees contrast, not objects: the "strongest contrast" spot is often a lamp or the sky.
3. **Run `--suggest`** and check every option against the picture. Drop the ones that do not fit the place, the story or the style, and say why. Add what only you can see (direction of a light, a surface that should reflect) and mark it as your visual reading.
4. **Offer, do not impose.** For each option kept give: why, how to do it, the expected behaviour in play, how to check, the risk. Cover light, material, animation and composition when they apply, then the three routes. A trait that supports the declared mood stays, even when an analyzer alert dislikes it.
5. **The developer chooses.** Change nothing in the project before they pick (see the approval gate). Then apply one option at a time, capture the same shot and compare.

`basis` tells how firm an option is: `difference` copies what the target did, `measured` is outside the reference captures, `option` is only an idea. A still never shows whether an animation already exists. The grade in the LUT belongs to that one scene: on real pairs it made other scenes worse. The three layers do not say how the target was produced, and most of a strong relighting or a new material stays in "what is left". Read [art_direction.md](./art_direction.md).

## Color guide for shaders (`--palette`)

Use it before changing any light, fog, sky or grading color, and whenever a picture looks like one single filter.

```bash
# Your capture and the look you want (the scenes may differ; HUD can be excluded from yours)
python3 ./scripts/analyze_visual_inference.py mine.png reference.jpg --palette --mood melancholic --out-dir out
# No reference: neighbours of the scene's own color, or of a color you choose
python3 ./scripts/analyze_visual_inference.py mine.png --palette --mood cold
python3 ./scripts/analyze_visual_inference.py --palette --base-color "#c98a4b" --mood cozy
```

1. **Look at both pictures first** and say what color the light, the shadow and the focus have. Pick a reference of the same kind of scene (dusk with dusk, cave with cave) where the place, not a character, fills the frame.
2. **Run it and read "What to adjust"** and the color distance in degrees. The shares there overlap between neighbouring colors: never add them. A missing hue matters more than any average: "blue 42% there, 4% in yours" says exactly what to add.
3. **Surroundings in neighbouring hues, contrast only on the focus.** Shadows, haze and light come from the table; the accent goes to fire, a window, magic or the character.
4. **Change color without touching brightness:** `new = table_value * dot(old_color, vec3(0.2126, 0.7152, 0.0722))`, in linear color. Brightness is a separate step. Doing both at once is how a test shader crushed its caves while fixing its daylight.
5. **A big sky decides the reading.** When the guide says one color dominates, add no more of it, and run again with `--ignore-sky` to read the scenery alone.
6. **One light per scene type.** Keep separate values for day, dusk, night, rain and cave. Never apply one tint to the whole game.
7. **Look at the `color_sheet.png`**, then capture the same camera and run again. Stop if the focus lost its color or the nearly black share grew.

Say "study" or "habit" as the guide does. Color never proves an emotion. Read [color_guide.md](./color_guide.md).

## Capabilities and plan

VIA runs only what the request selects ([v4_architecture.md](./v4_architecture.md)).

```bash
python3 ./scripts/analyze_visual_inference.py --list-capabilities        # tools, inputs, cost tier, limitations
python3 ./scripts/analyze_visual_inference.py a.png b.png --plan         # what would run and why; opens no file
```

`maturity: tested` means automated tests exist. It does not mean validated against human judgement.

**Edges (opt-in):** `--analyzers all,edge` adds thin edges, density, direction, width and, for A/B, which edges were kept, lost or added. Maps: `edges`, `edge_diff`, `edge_orientation`, `edge_density`, `edge_magnitude`, plus `luminance` (false color, not temperature). Read [edges_and_colormaps.md](./edges_and_colormaps.md) before interpreting them.

**Frequency, registration, regions (opt-in):** `--analyzers all,frequency` (spectrum, bands, periodic patterns, A/B band power); `--register similarity` (undo scale, rotation and shift of B before comparing); `--regions file.json` (user-annotated polygons or masks, figure/ground contrast). Read [frequency_registration_regions.md](./frequency_registration_regions.md) first: resampling lowers fine detail, and VIA never knows what a region contains.

**Tone, color, SSIM (opt-in):** `--analyzers all,tone,chroma,ssim` adds tonal percentiles and local contrast, hue, saturation, Lab palette and color difference, and SSIM per channel, cell and region. `--register homography` also corrects a small perspective. `--regions r.json --goals g.json` checks declared per-entity limits (`measured_pass`, `measured_fail`, `not_verifiable`). Claims: `color_change`, `lighting_change`. Read [color_tone_goals.md](./color_tone_goals.md): distributions are not quality, and a goals file that parses is not a goal that is met.

**Input integrity and structure (opt-in):** `--analyzers all,integrity,structure` looks for traces of resampling, few tonal levels, overlay-like marks, hard stair steps and black bars, and maps noise (`noise_map`), local complexity (`complexity_map`) and edge kinds (`edge_types`). These are traces and heuristics: overlay boxes can flag scene content, a smooth upscale can go unnoticed, and edge kinds do not identify objects. Read [inspection_and_regions.md](./inspection_and_regions.md).

**Region proposals and history:** `--propose-regions DIR` writes color-based proposals (not object detection) to edit and pass to `--regions`. In A/B with `--regions`, `located_in_candidate` says where each region's content moved. `--multiscene-history file.json` keeps the figures of each run and reports the change.

## Scenes and textures for image generators (experimental)

When the person wants to **generate** an image or a texture, or asks why a generated one missed what they
asked for, read [scenes_and_textures.md](./scenes_and_textures.md). You write the scene from their
idea; `--scenelang scene.yaml` prints the prompt; with the generated picture and the boxes **you** marked by
looking at it, it says which rules were met and writes the next round. `--texture` / `--texture-request` check
whether a surface repeats without a seam and show it 3×3. VIA generates nothing. Never mark a box by copying
the requested one, and never report a rule without instrument or box as met.

## Video and sequences

`--video clip.mp4` (needs ffmpeg/ffprobe) or `--frames DIR --motion`: repeated frames, optical flow and camera motion, temporal outliers, luminance rhythm, probable hard cuts, edge versus flat alternation, trail (ghost) candidates, fades and dissolves, frame intervals with a histogram, and five maps. For a frametime log, `--maps frame_pacing --out-dir DIR` writes the graph with median, P95, P99 and stutter threshold. `--probe-only` reads metadata only. A cut off or damaged file is reported (`coverage.file_incomplete`): say so before any result. Read [video_and_temporal.md](./video_and_temporal.md) before interpreting: by default only the first 240 frames are read (`coverage` says how many of the total), an outlier is not a flicker diagnosis, a ghost candidate is not confirmed ghosting (motion blur gives the same signal), edge alternation does not identify shimmering, and video cadence is not the game's frametime.

## Replay studio: a video for the person's audience

When the person wants to show the findings on video (`--video`, optionally `--fps-csv` with `--sync-mark`), use `--replay-dir DIR`: it writes a plan and preview images and renders nothing. Show the previews, apply their changes to `plano.json`, and run `--replay-render DIR/plano.json --approve` **only after they agree**. Never add `--approve` on your own. On-screen text is Portuguese. Read [replay_studio.md](./replay_studio.md). Experimental: tested on synthetic material only.

## Audio and audio-video

`--audio file` (twice to compare): levels, estimated true peak, clipping, silence, BS.1770 loudness (mono, stereo and declared 3.0 to 7.1), spectrum, onsets, waveform and spectrogram. `--video clip.mp4 --av-sync` (or `--video ... --audio track.wav`): time offset between sudden visual events and audio onsets. Read [audio_analysis.md](./audio_analysis.md): a spectrogram does not identify a sound's origin, and an offset is not causality.

## Verify before concluding

`--verify claim1,claim2` (list: `--list-claims`) says whether usable evidence exists for a claim such as `ghosting`, `flicker`, `stutter`, `detail_loss` or `shader_cost`: `evidence_available`, `blocked`, `insufficient_evidence` or `not_verifiable`, with the cited measurement ids and the strongest wording they allow. Run it before answering one of those questions. `evidence_available` does not mean the claim is true. `--report`, `--summary`, `--query` and `--verify` also work for video, sequences (`--motion`) and audio; `--from-report r.json` re-checks a saved report. Read [evidence_model.md](./evidence_model.md).

## Answer from `--answer`

When the result feeds a reply to a person, run `--answer` (with `--verify claims` to choose the questions) and read it in this order:

1. `answer_contract.cannot_state` and `unconfirmed`: never state these, however the question is asked.
2. `answer_contract.say_instead` and `must_mention`: the honest answer and the conditions that go with it.
3. `answer_contract.can_state`, then `facts`: quote a value only with its `scope`, as `reads_as`, never as `do_not_read_as`.
4. `not_measured`: a `null` means unknown. It is not zero and not "no problem".

Frames saved from a video (or any re-saved JPEG) look lossless once they are PNG: pass `--source-lossy`. It marks the inputs as compressed, which lowers the reliability of fine-detail figures and caps `COL-BANDING` at `P2`. The same cap applies when compression is detected on its own. It does not remove the alert.

In a comparison, an alert that `unconfirmed` says the reference also raises is not a change introduced by the candidate. For `detail_loss`, read `direction` (`less`, `more`, `mixed`, `none`, `unknown`; it cancels out brightness, shadow and haze, so a darker frame is not a loss) and keep its caveats: new edges are not recovered detail, and lower render resolution cannot be told apart from strong noise reduction.

On screenshots and video frames, text, HUD and overlays are measured as part of the picture and can dominate the sharpness and halo figures. Exclude them with `--exclude-rect x,y,w,h` (percent, repeatable) and compare before reporting a halo or oversharpening hypothesis. When 30% or more of the halo sits on flat two-tone areas (`overshoot_in_two_tone_areas_pct`: letters, panels, also thin branches against a plain sky), one frame only yields a P2 zoom check; a clear rise against a matching reference keeps the full severity. Text written on screen (upscaler, resolution, FPS counter) is a claim someone made, not a VIA measurement.

## How to explain results

Do not hand over a list of metrics. For each finding that matters, say: the phenomenon; the tool and how it works, in one or two sentences; what the map or graph shows; the values; what they mean; what cannot be concluded; the hypothesis that fits; what data would confirm or weaken it; and the next action. Weigh the analyzer's diagnosis against what you see yourself instead of repeating it.

## Fast 4-step workflow

1. **Sanitize & run only what is needed:** Inspect the input for HUDs, YouTube chrome, or black `4:3`/ultrawide bars, then run [analyze_visual_inference.py](../scripts/analyze_visual_inference.py):
   ```bash
   python3 ./scripts/analyze_visual_inference.py <img_or_ref> [others...] --out-dir <dir>
   ```
   - **Source hygiene:** EXIF orientation is auto-applied before cropping, and real camera EXIF metadata (`iso`, `exposure_time_s`, `f_number`, `focal_length_mm`, `camera_model`) is extracted cleanly into L1 `objective_measurements` when present (contextualizing high-ISO noise and slow-shutter blur in photos); 16-bit (`I;16`/`I`) and 32-bit float (`F`) modes are safely scaled; `RGBA`/`LA`/`P` transparency is alpha-composited onto `--alpha-bg gray|black|white` (default `gray`). Strip outer overlays with `--crop T,R,B,L` (finite %, each `<50`, opposing sums `<85`, runs first) and/or `--auto-trim-bars`, or mask inner HUD/webcam rectangles with repeatable `--exclude-rect x,y,w,h` (% coordinates `0..100`, also supports `;`-separated rects). Cap decode size with `--max-megapixels` (default `50.0`).
   - **Resolution & aspect safety:** `--analysis-width` defaults to `1280` (caps both width & height using aspect-safe `BOX` downscale / `BILINEAR` upscale, no `BICUBIC` ringing); pass `0` for native viewport analysis or `>= 64`. `zoom_check` 3× ALWAYS crops from the **native cropped viewport** (not the downsampled analysis buffer).
   - **Grid & style prior:** Match grid aspect with `--grid 16x9` (default), `12x9` (`4:3`), `12x12` (square), `9x16` (portrait; `2x2..64x64`, clamped automatically on tiny images). Supply `--style auto|photorealistic|painterly|cel_npr|pixel_art|low_poly|photo|ui` when known to adjust style-aware triage and lift the `style_auto_intent` confidence cap.
   - **Selective execution (stay light):**
     - `--analyzers all` (default: `spatial,photometric,sharpness,fidelity,roi,color`) or any comma subset of `spatial,photometric,sharpness,fidelity,roi,color,hdr`.
     - `--check-hdr` forces HDR verification (`PQ`/`HLG` metadata, peak nits, `>203 nits` %, wide gamut outside sRGB; also auto-checked safely when bit depth `> 8` or PNG HDR chunks are present). On 8-bit SDR or untagged files, reports explicit `unverifiable` / `sdr_only` (`não verificável`).
     - `--fps-csv <path>` (optional `--fps-source auto|presentmon|capframex|mangohud|video`) verifies frametime/FPS telemetry standalone (no image required) or alongside images.
     - `--neutral-sample x,y` or `x,y,w,h` measures light temperature & tint strictly from a user-specified neutral gray/stone reference patch (warns when clipped/saturated/too dark).
     - `--multiscene-targets <targets.json>` (+ optional `--multiscene-baseline <prior.json>`) evaluates multi-scene target ranges and flags cross-scene regressions.
     - `--radiograph <path>` runs grayscale radiograph tonal/contrast/noise/blur calibration reference ONLY (preserves `>8-bit` dynamic range, enforces DICOM PHI privacy guard, excludes non-transferable color/lighting metrics; **NEVER for medical diagnosis**).
     - `--roi auto|thirds|off|x,y,w,h` (default `auto` lightweight `160x90` saliency proxy + border HUD contamination detector; marks ROI comparison `inconclusive` when background `< 10%` instead of emitting inflated ratios).
     - `--maps default` (`heatmap,zoom_check`) or selective subset of `heatmap,zoom_check,keypoints,light_flow,binary_entropy,diff,roi,before_after,clipping,sharpness` (alias `comparison`, or `all` / `none`). `before_after` generates a single side-by-side labeled `ANTES/DEPOIS` (`BEFORE/AFTER`) PNG with compact A/B delta bar in Mode B. `--extra-maps` remains as a backward-compatible alias adding `keypoints,light_flow,binary_entropy,diff`. `--no-overlay` skips all PNG generation and avoids importing the renderer.
     - Mode B aspect alignment: `--align-mode error|letterbox|stretch` (default `error`), plus `--auto-align` for translational shift correction (refuses SSIM on alignment failure). Alignment is translation-only: it cannot fix scale, rotation or perspective, and accepting a pair does not prove the camera was identical, so inspect the overlay or diff map before quoting per-pixel numbers.
     - Blur scores from 15 to 22 are inconclusive: report them as such, not as blur or as sharp.
     - FPS logs report two 1% / 0.1% low definitions (percentile frametime and `_mean_worst`); state which one you quote.
     - Output controls: `--json` (strict `allow_nan=False` stdout; structured `{"error": ...}` with exit code 1 on failure), `--json-out <path>` (atomic write), `--overwrite` (disable collision-safe `_1/_2` filename suffixing; with `--report`/`--json-out` it also allows replacing a file that is not an earlier JSON result; a file the run reads is never written over), `--lang pt|en` (display & epistemic labels, default `pt`).
   - If Python/local files are unavailable, run visual-only inspection and mark all observations as **visual estimates**.
2. **Classify style & dominant perceptual pillar:** Identify style (`3D Photorealistic`, `3D Painterly`, `Cel-Shading/NPR`, `Pixel Art`, `Retro/Low-Poly`, `Real Photo`, `UI/Diagram`) and which pillar carries perception (*density*, *lighting/PBR*, *silhouette/negative space*, or *motion/camera*).
3. **Triangulate (`Numbers × Heatmap × Native Zoom 3×`):** With a reference or a previous version, **first look at both pictures and write 3 differences of shape** (silhouette, parts missing or extra, what the main object is made of) before reading any number: VIA measures color, light and edges, and a tree without branches raises no alert. Inspect the original image, `heatmap`, and native-res `zoom_check` (plus selective extra maps only when needed) before concluding. Use `estimated_noise_sigma` + `edge_coherence` (`noise_dominated`) and native 3× zoom to classify strong edges into one of **4 causes**: *artificial oversharpening halos*, *stylized ink outlines*, *pixel-art step grid (check non-integer scaling + JPEG)*, or *isotropic noise / dithering*.
4. **Deliver explicit 5-layer diagnostics & ranked decisions (`P0 / P1 / P2`):** Keep measurements, math, perception, hypotheses, and fixes strictly separated, tag every alert/diagnosis with its explicit epistemic certainty (`medido` / `provável` / `não deu para medir`, i.e. `measured` / `probable` / `unmeasurable`), and state the heuristic confidence level and limitations. For `pixel_art`, `cel_npr`, and `painterly`, never issue an automatic `P1` oversharpening verdict directly — require native 3× zoom confirmation first (`zoom_verification_required=true`).
5. **Mandatory approval gate before any modification (Portão obrigatório de aprovação):**
   - **PT:** **Antes de alterar qualquer coisa, apresente problema, mudança, risco e verificação, e aguarde a aprovação do usuário.**
   - **EN:** **Before changing anything, present the problem, proposed change, risk, and verification plan, and wait for the user's approval.**
   - **Delegated work (trabalho delegado):** an explicit and complete request, such as "make the next version while I sleep", is the approval for what it covers. Go ahead inside that scope, keep the previous version, and report each change, risk and check at the end. Anything outside it (deleting, publishing, another project, a cost) still needs a question.

## What each signal points to in your project

| Measured signal | What it points to in the project | Concrete decision / check |
| --- | --- | --- |
| **`low_tonal_entropy` (`< 5.2 bits`) or `moderate_tonal_entropy` (`< 6.0`) + `low_contrast_flat` (`< 0.35`)** | Flat/washed-out lighting, unlit shaders, or narrow exposure—unless intentional fog, minimalism, or flat NPR/UI style. | Check `--style` & `key_type`. **P1:** Add directional key light, AO, or widen contrast curve if unintentional. |
| **`high_sparse_area` (`> 40%`) + `detail_gini`** | High Gini + sparse = focal composition / intentional negative space; low Gini + sparse = bare/empty scene exposing weak assets. | Check *where* sparse cells sit on `heatmap` and `center_periphery_ratio`. Keep intentional framing; fix bare foregrounds/flat shadows. |
| **`crushed_blacks` (`>= 12%`), `blown_highlights` (`>= 6%`), or `channel_highlight_clipping` (`>= 6%`)** | Lost shadow detail, clipped white sky/skin/bloom, or saturated single-channel neon clipping (`R/G/B >= 254`). | Account for `key_type` (`low_key`/`high_key`). **P1/P2:** Rebalance exposure, apply ACES/AgX highlight roll-off, or lift shadow floor. |
| **`unbalanced_light_flow` (`M > 90%`, or `S/H > 75%` with `< 2%` opposite) or low Otsu `eta < 0.40`** | Luminance trapped in midtones or unimodal/multimodal lighting without clear figure-ground luminance separation. | Inspect `light_flow` and `binary_entropy` via `--maps`; redirect key/rim light to the subject. |
| **Directional `Oversharpening` (`Moderate`/`High`) + Mode B `oversharpening_inflation_warning` / `upscaled_oversharpening_warning`** | Real edge overshoot halos (clean step edges score `Low`/`0.0%`), inflating edge counts or degrading upscaled FSR/DLSS/raw output. | **P0/P1:** Lower sharpen strength/radius, switch to restrained CAS, and verify on native 3× `zoom_check`. |
| **`noise_dominated=true` (high `estimated_noise_sigma` + low `edge_coherence`)** | Apparent detail/edge counts are driven by isotropic ISO grain, under-sampled raytracing, or 240p dithering—not real structure. | **P1:** Do not equate edge count with quality; reduce film grain, increase samples, or apply edge-preserving denoise. |
| **`suspected_hud_or_overlay_contamination` (ROI border check)** | Top/bottom 12% border strips show disproportionately sharp/clipped HF energy from HUDs, subtitles, or browser chrome. | **P1:** Re-run with `--crop T,R,B,L` and/or `--auto-trim-bars` before drawing conclusions. |
| **Mode B `geometric_mismatch=true` or low `SSIM-lite` / `PSNR` / split luma vs chroma `MAE`** | Mismatched aspect ratio (`>2%`, pixel diff refused under `error` mode) or real luminance vs color-grading/subsampling divergence. | Fix capture crop/aspect first; use `--maps diff` to localize changes across shadows, edges, foliage, or chroma. |
| **`very_high_saturation` (`> 0.62`, luma-gated) or `flat_temperature` (low `normalized_warmth_index` & `warm_cool_spread`)** | Aggressive neon/oversaturated palette or lack of warm-vs-cool spatial separation. | Unify palette cohesion or introduce warm/cool contrast between focal subject and background. |

## Output format (5-layer epistemic separation + Confidence)

Match the user's language and keep the 5 diagnostic layers explicitly separated (mirroring `diagnostics` in JSON):

1. **L1 — Objective Measurements & Hygiene:** Native resolution, cropped viewport, analysis canvas (`downsampled` flag), format/bit-depth/EXIF/alpha/lossy preconditions, and raw numeric metrics with exact units (zero verdicts).
2. **L2 — Mathematical Interpretations:** Domain-neutral signal properties (histogram spread, Otsu `eta` bimodality, Gini clustering, isotropic noise vs coherent edges, luma/chroma diff).
3. **L3 — Perceptual Inferences:** Rule-based visual perception hypotheses (`indicates` / `suggests`) combining L1+L2, style pillar, ROI deltas, and native 3× zoom observations.
4. **L4 — Probable Diagnoses (`P0 / P1 / P2`) & Confidence:** Ranked root-cause hypotheses with explicit `epistemic_status` / `epistemic_label` (`medido` / `provável` / `não deu para medir`, or `measured` / `probable` / `unmeasurable`), `supporting_evidence`, mandatory `alternative_explanations`, and heuristic `Confidence` (`Low | Medium | High`, score, evidence, and active limitations/hard caps).
5. **L5 — Correction Recommendations:** Concrete fixes (`target_domain`, `action`, `verification_step`) prioritized by visual ROI, plus clickable links to generated artifacts.

## Resource budget

Older v2.0.0 measurements on a different image set:

- **Default `--analysis-width 1280` (recommended):** `~0.39–0.78s` / `62–135 MB` RSS single (`~0.56–0.98s` with `heatmap+zoom`), and `~0.53–1.42s` / `66–170 MB` RSS in A/B across `360p–4K` inputs (native 3× `zoom_check` still inspects true native pixels at `~15 ms` / `+0.28 MB`).
- **Native `--analysis-width 0`:** `1080p` `1.12s` / `180 MB` RSS (`2.20s` / `222 MB` A/B); `4K` `3.06s` / `572 MB` RSS (`7.09s` / `765 MB` A/B — `1.58×` faster and `-31.2%` RSS vs v1.2). Full `4K` native PNG maps add `~0.83–1.16s` each (zlib encode); use `--analyzers` (e.g., `photometric` alone is `0.30s` / `60 MB` at `720p`) and selective `--maps` / `--no-overlay` to stay lean. Full Before/After tables are in [visual-inference-theory.md](./visual-inference-theory.md#7-resource-consumption--benchmarks-v12-vs-v200).

**Measured in V4** ([performance.md](./performance.md), seeded synthetic inputs, one 2-core Linux VM): at width 1280, 1080p all analyzers 0.9 s / 181 MB, A/B 1.8 s / 187 MB. Native 4K: all 8.1 s / 1.1 GB, A/B 16 s / 1.2 GB (sharpness dominates). Video at the default 640 px: about 0.1 s per frame. Prefer the default width on a machine that is also running a game.

## Guardrails

- **Mandatory approval gate:** Antes de alterar qualquer coisa, apresente problema, mudança, risco e verificação, e aguarde a aprovação do usuário. *(Before changing anything, present the problem, proposed change, risk, and verification plan, and wait for the user's approval.)*
- Never invent pixel counts, internal game resolutions, camera EXIF, or runtime FPS not visible or supplied.
- Never emit an automatic `P1` oversharpening defect verdict for `pixel_art`, `cel_npr`, or `painterly` without native 3× zoom confirmation (`zoom_verification_required=true`); always account for drawn/pixel edges and video compression.
- Always tag every alert/diagnosis with its explicit epistemic certainty (`measured` / `probable` / `unmeasurable` — `medido` / `provável` / `não deu para medir`).
- Never claim `High` confidence (`>= 0.75`) when any hard cap is active: lossy input (`<=0.65`), downsampled analysis (`<=0.65`), `--style auto` (`<=0.60`), unverified edge triage before native 3× zoom (`<=0.65`), auto/thirds ROI (`<=0.65`), `<128px` / `<50` edges (`<=0.35`), Mode B geometric mismatch (`0.0`), or temporal claims from a single static frame (`0.0`).
- Never silently stretch mismatched aspect ratios in Mode B, and never treat Harris corner counts (`interest_points`) or raw tracker density as equivalent to human visual quality or Gestalt inference.
- Never generate extra maps unless lighting, silhouette, ROI, or A/B pixel diff actually needs visual proof (`--maps` selects only what is needed).

## Other options

Options the sections above do not mention, with the text of `--help`.

| Option | What it does |
|---|---|
| `--allow-8bit-downscale` | Explicit opt-in for 8-bit downscale warning in --radiograph calibration mode. |
| `--colormap` | Colormap for the luminance, edge_magnitude and edge_density maps (default: viridis). |
| `--timestamps` | CSV with timestamp_ms, one row per frame in --frames. |
| `--capture-meta` | Capture environment JSON, one per image, in order. |
| `--answer-out` | Save the --answer view to this file (implies --answer; folders are created). |
| `--compare-segments` | With --video (and --compare-video) and --out-dir: median, min and max per scene over the times in the file. |
| `--fps-compare` | Compare frame times: each side is a log, or a folder of repeated runs. Alone, or with --compare-dirs. |
| `--thumbnails` | With --scan and --out-dir: also a sheet of 24 frames spread over what was read, each with its time. |
| `--zoom-at` | Point to magnify, in percent of the picture (repeatable, up to 6). Needs --out-dir. |
| `--video-start` | Seconds to skip before the window. |
| `--video-max-frames` | Frames in the window (3..3600, default 240). |
| `--hdr-samples` | With --video and --check-hdr: frames read over the whole file (4..240). More frames find a shorter peak. |
| `--video-width` | Analysis width, never upscales (64..1920). |
| `--panel` | With --video and --out-dir: side-by-side videos, the frame and one map of it. 'all' or a comma list of light_flow,binary_entropy,sharpness,keypoints,heatmap,edges,clipping. |
| `--compare-start` | With --panel: compare the window at --video-start with another at this second, side by side. |
| `--compare-video` | With --panel: the second window comes from this file (same shape of picture). |
| `--scan` | With --video: read the whole file small and list cuts, still-camera stretches, dark, frozen and flashing parts, with the options to analyse each one. Add --out-dir for a timeline, a sheet and a JSON. |
| `--sync-uncertainty` | How far off the marks may be. |
| `--sync-refine` | Refine the marked offset by the uneven pacing seen in repeated frames; refused when there is no signal. |
| `--boxes` | With --scenelang and an image: where each element appeared, as fractions [x, y, width, height]. |
| `--previous-round` | With --scenelang and an image: say what was fixed or broke since that report. |
| `--scene-draft` | Read colors and light of one reference image as scene fields. |
| `--texture-convert` | Make colour, height, normal and roughness files from the image(s) in --out-dir. All but colour are guesses. |
| `--texture-size` | With --texture-convert: longest side, a power of two (default: nearest to the input). |
| `--seam` | With --texture-convert: mix away a seam only where one was found (auto), always (fix) or never (keep). |
| `--flatten-light` | With --texture-convert: even out slow changes of brightness. |
| `--height-invert` | With --texture-convert: darker is higher. |
| `--normal-strength` | With --texture-convert: relief strength (default 1). |
| `--replay-mark` | A moment of the video you want in the replay; repeatable. |
| `--replay-before` | Seconds before a moment (default 2). |
| `--replay-after` | Seconds after a moment (default 2). |
| `--replay-max` | Most moments in the replay (1..20, default 6). |
| `--replay-info` | What you tell about the machine (jogo, placa, driver, resolucao, preset, gerador_de_quadros). |
| `--audio-start` | Seconds to skip (audio only). |
| `--audio-max-seconds` | Longest window, up to 3600 s (audio only, default 600). |
| `--edge-operator` | Gradient operator. |
| `--edge-thresholds` | Hysteresis 'low,high' in luma change per pixel (default: 0.03,0.08). |
