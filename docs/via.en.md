[Português](via.md) · **English**

# VIA (Visual Inference Analyzer) 5.16.0 guide

[← Back to the catalog](../README.en.md)

VIA gives the AI measuring instruments: it measures the image, video or audio, and the AI reads that
together with what it sees. No heavy model and no graphics card.

## How the parts fit

```
your file ──▶ VIA (measurements and maps) ──▶ claim check ──▶ AI explains ──▶ you decide
                                             (what it may and may not state)
```

## Use it through the AI (easiest)

[Install the skill](installation.en.md), attach a file and ask:

- "Analyze this screenshot of my game."
- "Compare before and after: what changed?"
- "Is this video HDR? How bright does it get?"
- "Write the image-generator prompt for this scene, then check the result."

The skill tells the AI to present the problem, the change, the risk and how to verify it, and to wait for your approval before changing your project.

## Use it from the terminal

Needs Python 3.10+, NumPy and Pillow. Run inside `skills/visual-inference-analyzer/`.
Add `--lang en` for English labels where supported; many messages are in Portuguese by default.

```bash
pip install numpy Pillow
python scripts/analyze_visual_inference.py shot.png --summary --lang en
python scripts/analyze_visual_inference.py before.png after.png --same-camera --answer --lang en
python scripts/analyze_visual_inference.py --list-capabilities
```

| I want | Option | Also needs |
| --- | --- | --- |
| One image | `image.png --summary` | |
| Before and after | `before.png after.png --same-camera` | same camera |
| Many scenes | `--compare-dirs before/ after/ --out-dir out` | same file names |
| Frame times of two versions | `--fps-compare logs_old/ logs_new/` | 3 runs per side |
| Gain against visual change | `--compare-dirs ... --noise-dir before_again/ --fps-compare ...` | the old version captured twice |
| Scenes inside a video | `--video old.mp4 --compare-video new.mp4 --compare-segments scenes.json --out-dir out` | FFmpeg |
| Thumbnails of a long video | `--video clip.mp4 --scan --thumbnails --out-dir out` | FFmpeg |
| Magnify a point, or see the colour bands | `--zoom-at 40,60 --maps banding --out-dir out` | |
| Video | `--video clip.mp4` | FFmpeg |
| HDR video | `--video clip.mp4 --check-hdr` | FFmpeg; PQ or HLG video |
| FPS and stutter | `--fps-csv log.csv` | PresentMon, CapFrameX or MangoHud log |
| Audio | `--audio sound.wav` | FFmpeg for some formats |
| Color guide | `shot.png reference.jpg --palette` | |
| Scene for an image generator | `--scenelang scene.yaml --out-dir round0` | PyYAML; SciPy to check the picture |
| Side-by-side maps along a video | `--video clip.mp4 --panel all --out-dir panel` | FFmpeg |
| Picture to material maps (colour, height, normal, roughness) | `--texture-convert wall.png --out-dir maps` | height and normal are estimates |

Long job, or a smaller model? Use the folder with a checklist, one step at a time:

```bash
python scripts/workspace.py start via-analysis --name "My game" --style low_poly \
    --goal "make the scene easier to read"
python scripts/workspace.py next via-analysis
```

The goal must have at least 15 letters. The checklist messages are in Portuguese.

More detail (part of it in Portuguese): [COMO_USAR](../skills/visual-inference-analyzer/COMO_USAR.txt) ·
[comparing versions](../skills/visual-inference-analyzer/references/comparing_versions.md) ·
[reference index](../skills/visual-inference-analyzer/references/README.md)

## Testing a game under Proton (Linux and Steam Deck)

Compare two conditions (for example two Proton versions) on the same scene, with the same settings and resolution.

1. Create the log folder (`mkdir -p ~/mangologs`) and set the game's Steam launch options, replacing `USER`:
   `MANGOHUD_CONFIG="output_folder=/home/USER/mangologs" PROTON_LOG=1 mangohud %command%`
2. Do not set `log_interval`: with an interval the log has no row per frame and VIA refuses it.
3. In game, `Shift_L+F2` starts and stops the log. Walk the same route both times.
4. Capture PNG (Steam, In-Game settings, save an uncompressed copy). Hide the HUD with `Shift_R+F12`. Use the same
   file name for the same scene in each folder.
5. Compare:
   ```bash
   python3 scripts/analyze_visual_inference.py --compare-dirs before/ after/ --out-dir comparison/
   python3 scripts/analyze_visual_inference.py --fps-csv before.csv --answer
   python3 scripts/analyze_visual_inference.py --fps-csv after.csv --answer
   ```
6. `PROTON_LOG=1` writes `~/steam-APPID.log`. Proton developers read that file; VIA does not.

**Showing it to the Proton community:** their tracker (`ValveSoftware/Proton`) has one thread per game, for bug
reports. Search the AppID before opening another, attach `steam-APPID.log`, say how to reproduce, and add only
pictures and figures you checked by eye. Mention the skill in one line, with the link.

VIA cannot say which layer (Proton, DXVK, VKD3D-Proton, driver or game) caused a difference. This recipe has not
been tried on a machine running Proton.

## Reading the result

- **measured**: came from the pixels or the file.
- **probable**: an interpretation that needs checking.
- **unmeasurable**: data is missing. It does not mean "no problem".

## Limits

- The confidence shown is rule-based, not calibrated against people's judgement.
- HDR: not tested with a direct game capture, or with real HLG, Dolby Vision or HDR10+. Still HDR images still use SDR thresholds, with a notice.
- Image-generator scenes (SceneLang): experimental, never tested with a real generator. The prompts are written in Portuguese, with a known wording error ("coberta de musga").
- Video, audio and replay are experimental. Sped-up or edited video can look like ghosting.
- Analyzing one image is about 20% slower than in 5.5.0, because of the new measures.
- A still image shows no FPS, stutter or flicker.

## Tests

```bash
cd skills/visual-inference-analyzer
pip install numpy Pillow PyYAML scipy pytest
pytest
```

## Licenses

VIA is [MIT](../LICENSE). It carries a copy of SceneLang (MIT, in `scripts/vendor/`).
It uses, without redistributing: NumPy (BSD), Pillow (MIT-CMU), SciPy (BSD) and PyYAML (MIT), the last two optional.
Optional, installed separately: NVIDIA FLIP (`pip install flip-evaluator`, BSD-3).
FFmpeg is a separate program under LGPL/GPL.
