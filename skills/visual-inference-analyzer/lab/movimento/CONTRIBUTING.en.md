[Português](CONTRIBUIR.md) · **English**

# The motion extractor works only in part. It is open for you to improve.

It turns ordinary single-camera video into animation for 3D characters. It is not reliable enough to use without checking the result.

## Why I am opening it

I took it as far as I could on my own. What is left needs things I do not have:

- **Budget**: for more tests, equipment and model usage.
- **Technical knowledge**: this work calls for a motion capture background that I do not have.
- **Current models**: AI multimodal understanding is still far from what this task demands unless the person leading it has solid technical knowledge.
- **People to record**: I have nobody to film the tests with me.

If you have any of these, your help matters a lot. The code is [MIT](../../../../LICENSE).

## What works and what fails

Errors are in degrees and come from **3D characters filmed by a simulated camera**, where the right answer is known. There is no figure for real people yet.

| Part | Status | Measured error |
| --- | --- | --- |
| Legs, walking, side view | works | 4 to 10°; long coat in the dark, 13° |
| Legs, walking, front view | not measured: filled in with a common gait | the clip says so |
| Legs, crouching, kicking or moving freely | partly | 8 to 16° |
| Visible arms | partly | 6° walking, 13° on outside characters, 21° on gestures |
| Hidden arm or leg | fails | up to 31° on a leg; while walking, the arm is filled in from the other side |
| Head up to 60° from the camera | works | 6° |
| Head in profile | partly | 12° |
| Hidden face | fails, with a warning | 26° |
| Twisting torso | fails | 10 to 20° |
| Jump | the fall matches gravity | 10.1 and 10.3 m/s² in two real jumps (true value 9.8) |
| Godot 4.6 | opens, walks, runs, jumps, falls as a ragdoll | vertices off by up to 2.9 mm |
| Turning while walking in Godot | the foot slides | 13 to 19 cm/s |
| Unity and Unreal | never tested | – |
| Minecraft mod | **do not use**: one version went wrong, cause unknown | – |

## Where help matters most

1. **Recordings with a known answer**: the same person filmed from the front and the side at once, or video with motion capture, under a free license. This is the biggest gap.
2. **Torso twist**: the image confuses narrow shoulders with a turned chest. What was tried and failed is in [HISTORICO.md](HISTORICO.md) (Portuguese), under "Pernas e tronco".
3. **Hidden limbs**: joining two cameras, or a model that fills in what cannot be seen.
4. **Arms opening toward a front camera**: today this can be worse than the pose model alone.
5. **Testing in Unity and Unreal.**

## How to run

```bash
cd skills/visual-inference-analyzer/lab/movimento
python -m pip install numpy Pillow pytest ai-edge-litert onnxruntime opencv-python onnx h5py    # plus FFmpeg and npm
python obter_modelos.py          # downloads the models into modelos/
python -m pytest -q testes
```

The Godot tests only run with `GODOT=/path/to/godot`. Code names, comments and the other guides are in Portuguese. Usage: [COMO-USAR.md](COMO-USAR.md).

## Sending a change

- Measure before and after with `prova_de_captura.py` or `prova_de_cabeca.py`, and check on a motion you did **not** tune on.
- Report what got worse, too.
- Do not send video of other people, or game models and files you have no license for. Licenses in use: [LICENCAS.md](LICENCAS.md).
- Questions or ideas: open an [issue](https://github.com/Nycollas047/Banco-de-Skill-para-IA/issues).
