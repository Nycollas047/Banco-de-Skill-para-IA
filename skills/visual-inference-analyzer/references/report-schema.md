# v3 evidence report

```bash
python scripts/analyze_visual_inference.py shot.png --report report.json     # full L1-L5 report
python scripts/analyze_visual_inference.py shot.png --summary                # verdicts and diagnoses only
python scripts/analyze_visual_inference.py shot.png --query "sharpness.*"    # selected measurements
```

Agents should read `--summary` first and `--query` what they need.

| Field | Content |
|---|---|
| `schema_version`, `analysis_id` | "3.1" (3.0 reports are still read by `--from-report`); hash of inputs, options and values (same input, same id) |
| `input[]` | `id` (img1...), format, compression flags, resolutions, bit depth, colour space, sha256, limitations. A frametime log is listed as `fps` with its sha256 |
| `measurements[]` (L1) | `id` = `img1:section.metric`, value, unit, method, region, parameters, reliability, artifact, and `time` where it applies (see below) |
| `interpretations[]` (L2) | what a measurement means; `evidence` = measurement ids |
| `inferences[]` (L3) | probable perceptual reading; `evidence` |
| `diagnostics[]` (L4) | hypothesis, severity, `evidence`, alternatives, `applied_limits`, `heuristic_score` |
| `recommendations[]` (L5) | action and verification, tied to a diagnosis and its evidence |
| `comparisons[]` | `comparability` verdict and the 3 most different regions |
| `summary` | first block: data status, input flags, comparability, diagnoses with severity, key measurements and how many are reliable |
| `environment` | capture sidecars and what changed between them (`--capture-meta`) |
| `limitations[]`, `artifacts[]` | everything that limits or illustrates the above |
| `unresolved_evidence[]` | evidence ids that could not be matched; expected to be empty |
| `confidence` | `value: null`, `type: heuristic` |

`reliability.level`: `normal`, `reduced` (read with the listed reasons) or `insufficient` (do not conclude).
"normal" means no rule lowered it, not that the metric is calibrated.

## Video, sequence and audio reports

Same shape and flags (`--report`, `--summary`, `--query`), built by `evidence_media.py`.

| Part | Content |
|---|---|
| `input[].id` | `video`, `frames`, `audio` (`audio1`, `audio2` in a comparison), each with the file's sha256 (frames: digest of the analyzed files); the `analysis_id` includes it |
| measurement ids | `media:*` (container), `seq:*` (sequence), `audio:*`, `av:*` (sound against picture) |
| `interpretations[]` | meaning of a measurement |
| `diagnostics[]`, `recommendations[]` | empty: these analyzers make no diagnosis |
| `reliability` | `reduced` on lossy input for metrics that compression can change |

Per-frame rows are not measurements; they are in `--json-out`.

`--video clip.mp4 --fps-csv log.csv` puts both sources in one report. Without `--sync-mark` they are **not
synchronized**.

With `--sync-mark`, two optional blocks appear (see `video_and_temporal.md`):

| Block | Content |
|---|---|
| `log_sync` | `status`, `method`, `marks`, `offset_s`, `rate`, `uncertainty_ms` (video = offset + rate x log); `reason` when refused; `refine` when asked |
| `correlations` | `statement`, `counts`, `events[]` (`verdict` = supports, contradicts or missing, `reason`, times, `margin_ms`, `chance_pct`, `evidence` = measurement ids), `holds_without_long_frame[]` |

### `time` of a measurement (schema 3.1, optional)

| Key | Content |
|---|---|
| `clock` | `video` (seconds of the file), `frames` (the given timestamps), `audio` (seconds of the audio file or track), `log` (seconds from the first frame of the log) |
| `start_s`, `end_s` | window the value was measured on |
| `at_s` | moments behind the value (repeated frames, cuts, peaks, stutters, clipping, onsets), when known |
| `only_some_listed`, `only_the_slowest_listed` | `at_s` is not the complete list |

Times in different clocks compare only through `log_sync`: a video and a log may start at different moments and drift. A
measurement of a still image, or of the container, has no `time`. Log times have the resolution of one frame.

`not_measured[]` (media reports) lists what could not be measured as `{id, value: null, not_measured_because}`.

## Verification

`--verify claim1,claim2` answers whether usable evidence exists for each claim; `--from-report r.json`
does it on a saved report. Each claim also carries `reading` (neutral name of the status) and `verdict_allowed: false`,
and the output starts with `answer_contract`. `--answer` returns, in this order: `answer_contract`, `brief`, `facts`,
`not_measured`, `claims`. See [evidence_model.md](evidence_model.md).

## Capture environment sidecar (one per image, same order)

```json
{"game": "", "game_version": "", "build": "", "os": "", "kernel": "", "proton": "", "wine": "",
 "gpu": "", "cpu": "", "driver": "", "mesa": "", "graphics_api": "", "resolution": "",
 "graphics_preset": "", "upscaler": "", "frame_generation": "", "shader": "", "shader_preset": "", "world_seed": "",
 "captured_at": "", "capture_id": ""}
```

Omit what you do not know. A visual match says nothing about audio, input, stability or compatibility.

## Frame sequences (experimental)

`--frames DIR [--timestamps ts.csv]` (column `timestamp_ms`). Needs 3+ frames with the same aspect ratio,
sorted by file name. Two frames are held in memory at a time.
