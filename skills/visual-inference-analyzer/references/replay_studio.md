# Replay studio (VES), experimental

A recording, and optionally its frametime log, become a 16:9 video that explains a few moments, plus a
manifest saying where every frame and every figure came from. It reads the evidence report and measures
nothing itself. Tested on synthetic material only.

## Two commands, with a stop between them

```bash
V=./scripts/analyze_visual_inference.py
python3 $V --video game.mp4 --fps-csv log.csv --sync-mark 12.5:0 --replay-dir out --replay-info info.json
# out/plano.json, out/relatorio.json, out/previa_*.png. Nothing is rendered.
python3 $V --replay-render out/plano.json --approve
# out/replay.mp4, out/manifesto.json
```

1. Run the first command and **show the preview images to the person**, with the warnings.
2. Apply what they ask for in `plano.json`.
3. Run the second command **only after they say yes**. `--approve` records their yes: never add it on your own.

## Which moments

A fixed rule: the person's marks (`--replay-mark SECOND[:comment]`), then long frames of the log (only with
`--sync-mark`), then cuts and brightness steps of the picture; larger first, ties by time. Events within 1 s are
one moment. Where two windows touch, the footage plays once and the text changes halfway. `--replay-before`,
`--replay-after` (seconds, default 2) and `--replay-max` (default 6) limit it. Cuts and brightness steps are
looked for only in the analyzed window (240 frames unless `--video-max-frames` says more). Ghost candidates are
never chosen: too many false alarms.

## What can be edited in plano.json

`include`, `start_s`, `end_s`, `speed` (0.25 to 1; slow motion has no sound and says so on screen), `zoom_pct`
(`[x, y, width, height]`), `comment` (up to 80 characters, shown as "Comentário") and the summary card. Titles
and figures are rebuilt from the report at render time, so they cannot be typed. If the video, log or report
changed since the plan, the render refuses.

`--replay-info` is a JSON object with `jogo`, `placa`, `driver`, `resolucao`, `preset`, `gerador_de_quadros`.
It is shown under "informed by the author, not measured".

## What the video does and does not say

- A hitch is "in the log and in the picture", "only in the log" or "the video cannot confirm it". Never a cause.
- Without sync marks the log is not placed on the recording; only the closing card shows it.
- The log does not show DLSS, FSR, XeSS, AFMF or lsfg-vk frame generation unless it marks those frames. If the
  person says one was on, put it in `gerador_de_quadros` and say the FPS may include generated frames.
- 1920x1080 output. The recording is scaled to 1536x864 above the text band, never covered. Above 60 FPS it is
  shown at 60. HDR is refused (no tone mapping). Only the first audio track is kept.
- The manifest lists, per moment, the output frames, the source time stamps (`source_pts` in `time_base`), the
  transforms, the evidence ids and every number shown with the field it came from.

## Encoder and license

H.264 with the `libx264` of the installed FFmpeg (GPL); VIA ships no binary. Without it, FFmpeg's MPEG-4
encoder is used and the result says so.
