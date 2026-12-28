# Metric definitions (V4)

All values are heuristics or direct statistics of one decoded frame. "Scores" (0-100) are weighted
combinations chosen by hand, not probabilities. Luma is Rec. 709 on encoded sRGB values, 0-1.
"Res." = how much the value moves when the same scene is resized; "Comp." = effect of lossy compression.

| Metric | Formula | Range | Res. | Comp. | Do not trust when | Validated by |
|---|---|---|---|---|---|---|
| detail trackers, sparse cells | pixel is a tracker if grad > 0.065 or abs(laplacian) > 0.115; counted per grid cell | 0-100% | high | medium | noisy or tiny image | `test_regression.py` |
| detail Gini | G = 2*sum(i*x_i)/(n*sum(x)) - (n+1)/n over sorted cell densities | 0-1 | medium | low | frame almost without detail | regression |
| interest points | Harris R = det - 0.04*trace^2, threshold, 5x5 non-maximum suppression | count | high | medium | noise creates corners; blur removes them | regression |
| entropy | -sum(p*log2 p) over 256 luma bins (`tonal_and_light`); `tone` uses 64 bins, 0-6 bits, do not compare the two | 0-8 bits | low | low | used as a quality score | known values 1 and 8 bits |
| contrast P95-P05, P99-P01 | luma percentile difference | 0-1 | low | low | small bright subject on dark frame | known values |
| crushed / blown | % of pixels with luma8 < 8 / >= 248 | 0-100% | low | low | intentional black or white art | known values |
| warmth | (mean R - mean B) / mean luma | unbounded | low | low | read as light temperature: object colour mixes in | regression |
| saturation | mean of (max-min)/max | 0-1 | low | medium | dark frames | regression |
| noise sigma | Immerkaer 3x3 kernel, median abs response / (6*0.6745) | 0-1 | high | high | dense texture; very light noise is missed | calibration ladder |
| blur score | 100*(0.40 HF ratio + 0.30 local sharpness + 0.30 edge width), normalized | 0-100 | high | high | 15-22 is inconclusive; fewer than 50 edges; upscaled input | calibration ladder |
| two-tone share | percent of overshoot pixels in 16 px tiles that are two flat tones far apart; from 30 a single frame gives P2 only | 0-100 | from 30: text or panel likely | - | thin bare branches against sky also pass it; art with text 41-100, one game's frames 0-17 | text panels vs scene |
| halo score | 100*(0.15 HF + 0.60 overshoot + 0.25 edge clipping) | 0-100 | high | high | pixel art, cel shading, UI; weak (25%) sharpening is missed | calibration ladder |
| banding score | share of area in stair-step plateaus times step severity; flag needs >= 5% area | 0-1 | medium | high | video frames, flat art, dithering | regression |
| MAE | mean abs RGB difference | 0-255 | low | medium | pair not comparable | known value 10 |
| PSNR | 10*log10(255^2 / MSE) | dB, inf if identical | low | medium | pair not comparable; never a perceptual verdict | known value 28.13 dB |
| SSIM-lite | Wang et al. 2004 on luma, Gaussian sigma 1.5, C1=0.01^2, C2=0.03^2 | -1 to 1 | medium | medium | pair not comparable | identical = 1 |
| block grid ratio | strongest / second strongest of the 8 column phases of abs luma differences | >= 1 | destroyed by resize | detects it | 8 px pixel-art tiles | JPEG q40 test |
| high-frequency ratio | FFT power (0.6-1.0 Nyquist) / (0.15-0.35), P75 of textured tiles | >= 0 | high | medium | cannot separate upscaling from blur | upscale test |
| comparability | local-contrast NCC, per-tile phase correlation 4x3, 80 px coarse check | verdict | - | medium | large intentional lighting or renderer changes read as `not_matched` | verdict tests |
| flicker (experimental) | % of pixels changing > 8/255 and reversing on the next transition, camera still | 0-100% | medium | medium | animation, particles, moving camera | synthetic patch |
| edge density | thin edge pixels / usable pixels (Scharr, NMS, hysteresis 0.03/0.08) | 0-100% | medium | medium | noise, texture and text count | synthetic step, flat |
| edge width | median half-peak gradient width across edges | px | medium | low | resolution, thin double lines | soft vs hard ramp |
| resampling trace | periodic second-difference peaks on both axes, threshold 4.5 | flag, scale candidates | - | high | smooth 2x upscale is missed; codec grid | 9 photos with known scale |
| levels used | distinct luma levels / levels between min and max | 0-100% | low | medium | flat art, dark frames | 9 photos, posterized |
| noise tiles | Immerkaer median per 32 px tile | 0-1 | high | high | fine texture reads as noise | synthetic |
| complexity tiles | entropy of gradient strength per 32 px tile | 0-1 | high | medium | noise raises it | synthetic |
| trail candidate | old position mixed with uncovered background, 0.12 < alpha < 0.85 | % of uncovered area | medium | medium | motion blur, particles, transparency | 9 photos with pasted object: 4/18 false candidates |
| true peak | 4x interpolation, 48-tap Kaiser sinc | dBTP | - | medium | certification | tone between samples; FFmpeg within 0.1 dB |
| fine structure ratio | median over 32 px tiles of (fine RMS / medium RMS) in B over the same in A | 1 = kept | high | high | tiles under 2/255 of medium variation are skipped | 4 scenes x 21 known changes: light only 0.95-1.03, loss 0.92 or less |
| softened tiles | textured tiles with medium variation under half while mean brightness moved 10% or less | 0-100% | medium | low | haze of the same brightness as the scene | strong background blur |
| local noise | tiles with fine RMS >= 3/255 and >= 2.4x medium | 0-100%, alert from 5% | high | high | dithering; grain already denoised is missed | grain on a quarter of the frame; leaves, text, pixel art |
| lone bright pixels | brighter than 8 calm neighbours by 0.20 | per MP, alert from 100 | high | medium | stars, snow; fireflies over busy texture are missed | 400 planted pixels |
| edges retained / added | edges with a match within 1 px, after comparability check | 0-100% | medium | medium | sub-pixel motion, contrast near the threshold | identical, blur, shift |
| frequency bands | share of luma variance below 0.1, 0.1-0.25, from 0.25 cycles/px (Hann FFT) | 0-100% | medium | medium | noise and aliasing look like detail | sinusoids, noise, blur |
| periodic candidates | isolated spectral spikes | period px | medium | low | regular geometry is periodic too | sinusoid, step |
| similarity registration | coarse search + Gauss-Newton on local contrast | scale, deg, px | high on synthetic | medium | parallax, moving objects, repetition | known transforms, unrelated frames |
| figure/ground | region mean vs surrounding band (luma, CIE76) and step across outline | 0-1, dE | high if annotation is right | medium | wrong or loose annotation | synthetic square |
| 1% low | percentile: 1000/P99 frametime; `_mean_worst`: 1000/mean of slowest 1% | FPS | - | - | short logs | 990+10 frame test |

## Thresholds and where they came from

- Block grid >= 1.07 and high-frequency < 0.008: nine screenshots plus JPEG q30/50/75 and 1.5x/2x
  upscaled copies (2026-12-24). Set and checked on the same images.
- Coarse content match >= 0.40: zoomed/rotated copies 0.45-0.80, different games at most 0.24.
- Blur 15-22 inconclusive: unblurred screenshots reached 19.

None of these is an independent validation.

## Sequences (experimental)
Meaning and limits of each field: [video_and_temporal.md](video_and_temporal.md). Thresholds, chosen on synthetic material only:

| Threshold | Value |
|---|---|
| Changed pixel / temporal outlier margin | 8/255 |
| Repeated frame | mean change < 1/255 and fewer than 16 pixels in solid changed areas |
| Tracked point | round-trip error < 0.5 px |
| Independent motion | > 1 px from the global fit |
| Static camera | shift < 0.2 px, scale and rotation < 0.001 |
| Luminance step | mean change > 3/255 |
| Periodicity reported | ≥ 16 frames, amplitude ≥ 1/255, ≥ 50% of variation |
| Long gap | interval > 1.5 × median |

## Audio and audio-video
Definitions, thresholds and limits are in [audio_analysis.md](audio_analysis.md).

## Added in 5.8.0

| Figure | How | Do not read as |
|---|---|---|
| `color.banding_staircase_pct`, `_step` | share of the frame inside three or more steps in the same direction, of similar size, over plateaus of similar width | visible banding: a 1-level step is the finest 8 bits can do |
| `color.flat_facets_detected` | flat areas with a small step beside them, without that repetition | banding: low-poly faces do this |
| `input_quality.block_grid_support` | share of the 8 px boundaries that stand out from both neighbours; compression needs 0.28 or more besides the ratio | proof of no compression: high-quality JPEG can stay under it |
| `fps.locked_to_refresh_hz` | 95% of the frames within 3% of a known refresh rate | the game costs that much, or that little |
| `fps.zero_duration_rows` | rows of exactly 0.0 ms | lost frames |
| `comparability.still_geometry` | the areas that match did not move | same camera proved: a fixed HUD does it too |
