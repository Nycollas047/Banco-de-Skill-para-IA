[Português](via.md) · **English**

# VIA (Visual Inference Analyzer) 5.12.1 guide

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
