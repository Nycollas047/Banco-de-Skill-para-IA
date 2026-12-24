# V3 acceptance criteria (specification section 21) — status on 2026-12-24

**Status: 3.0.0 release candidate.** Criterion 2 is only partly met.

| # | Criterion | Status | Evidence / gap |
|---|---|---|---|
| 1 | Tests run and documented | met | `pytest`: 2.1.0 had 95, 2.1.1 had 99, this version in `evaluations/` |
| 2 | Fundamental metrics mathematically validated | **partial** | known values: MAE, PSNR, SSIM identity, entropy, clipping, contrast, Gini. Harris, halo, blur, banding, noise only have synthetic ladders and regression tests |
| 3 | Input quality assessed | met | `input_quality`; thresholds in-sample; ICC profiles reported, not applied |
| 4 | Inferences separated from measurements | met | report levels L1-L5 |
| 5 | Limitations exposed | met | per input, per measurement, global |
| 6 | Confidence levels justifiable | met as rules | listed reasons; **not** calibrated against people |
| 7 | A/B detects incompatible inputs | met for tested cases | shift, zoom, rotation, different content, aspect; large lighting changes read `not_matched` |
| 8 | Maps have legends and scales | met for scalar maps | diff, light_flow, sharpness, clipping, heatmap |
| 9 | Memory measured | met | `benchmarks/run_benchmarks.py` |
| 10 | Selective processing works | met | `--analyzers`; input quality always runs |
| 11 | JSON documented and consistent | met | `report-schema.md`; previous fields unchanged on 9 screenshots |
| 12 | Benchmarks reproducible | met | seeded input, median of 3 |

## Not done

- Perceptual calibration with independent human ratings (specification section 8).
- Detectors for aliasing, shimmer and ghosting; flicker is experimental.
- Scale/rotation correction (only detected), semantic foreground/background separation.
- Real HDR captures and real DICOM files remain untested.
- Full line-by-line audit of color, HDR, radiology, multiscene and render code.
