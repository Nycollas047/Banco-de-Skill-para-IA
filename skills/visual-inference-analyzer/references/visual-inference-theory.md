# Visual Inference Theory, Metrics & Architecture Reference (v2.0.0)

This reference documents the perceptual principles, exact pure-NumPy mathematical definitions, style taxonomy, 5-layer confidence system, lightweight ROI model, and **Temporal Analysis Feasibility Study** behind `visual-inference-analyzer` v2.0.0.

## 1. Visual inference is cognition, not raw pixel or corner count

Human vision reconstructs coherence from light, contours, repeated familiar patterns, and spatial hierarchy via two core Gestalt mechanisms:

- **Grouping by similarity and proximity:** The eye reads density/color clusters as cohesive textures or structures.
- **Cognitive closure (completion):** The brain fills in broken or lower-resolution contours when surrounding context is consistent.

High detail density or strong lighting can mask lower native resolution perceptually, **never** changing the underlying pixel fact. Conversely, **Harris interest-point counts (`interest_points`, `interest_points_per_mp`) and `relative_inference_pct` are low-level local autocorrelation feature proxies — NOT direct measurements of human visual inference or perceptual quality.** Noise, aliasing, HUD text, and sharpening halos all inflate corner/tracker counts while degrading human readability.

## 2. Style taxonomy & dominant inference pillars

Identical numeric signals carry different meanings across visual styles. Supplying `--style` adjusts diagnostic triage:

| `--style` prior | Dominant inference pillar | Typical metric trap |
| --- | --- | --- |
| `photorealistic` | Lighting, volumetrics, PBR materials, geometric density | Flat shadows and sparse zones expose low resolution or weak assets; low-key/night scenes naturally carry large dark area |
| `painterly` | Layer composition, atmospheric depth, soft bloom, silhouettes | Soft TAA/brush edges show lower contrast/HF ratios despite strong visual impact |
| `cel_npr` | Ink outlines, flat color separation, intentional negative space | Crisp 1–2 px black ink outlines raise `HF/grad` and sparse-zone % by design (not oversharpening or weak assets) |
| `pixel_art` | Maximum intent per logical pixel, crisp discrete step edges | Clean step edges trigger high `HF/grad` (v2.0 directional overshoot keeps them `Low`); watch for JPEG ringing and non-integer scaling on native 3× zoom |
| `low_poly` | Bold figure-ground color contrast, faceted geometry (e.g., PS1/retro) | Coarse pixelation & 15-bit dithering inflate edge counters as isotropic noise |
| `photo` | Optical sharpness at focal plane, dynamic range, natural lens bokeh | Smartphone halos, high-ISO noise vs "watercolor" denoise, blown sky/skin, or missed focus plane |
| `ui` | Legibility, clean alignment, high-contrast typography, flat backdrops | Flat white/dark backgrounds produce low entropy and high extreme-luma ratio without being a lighting bug |

## 3. Spatial, Photometric, Sharpness & Fidelity Metrics (v2.0.0)

### 3.1 Spatial density & Harris interest points (`via/analyzers/spatial.py`)
- **Detail tracker mask:** Binary pixel mask `(grad_mag > 0.065) | (|lap| > 0.115)` computed on Rec.709 float32 luminance (`0.2126 R + 0.7152 G + 0.0722 B`).
- **8-tier spatial grid:** Divides the analysis canvas into `cols × rows` (clamped to `min(cols, w) × min(rows, h)` on tiny images). Each cell's tracker density is classified across 8 tiers (`Ultra Alto >= 0.56`, `Alto >= 0.40`, `Médio/Alto >= 0.28`, `Médio >= 0.18`, `Médio/Baixo >= 0.11`, `Baixo >= 0.055`, `Ultra Baixo >= 0.018`, `Pouco Visível < 0.018`).
  - `weighted_detail_macro_pct` weights `Ultra / Alto`, `Medianos`, and `Baixos` by **tracker count**, not cell area.
  - `sparse_cells_pct` sums `Ultra Baixo + Pouco Visível` cell area (`> 40%` triggers `high_sparse_area`).
- **Spatial clustering (`detail_gini`) & balance (`center_periphery_ratio`):** Gini coefficient (`0..1`) over cell densities separates clustered focal composition + negative space (`>= 0.45`) from spatially uniform clutter/noise (`< 0.22`). `center_periphery_ratio` compares inner 70%×70% (~49% area) tracker density to the outer periphery.
- **Multi-scale Harris corners:** Two Gaussian/Sobel scales (`(0.6, 1.2)` and `(1.3, 2.0)`), separable `5×5` NMS, deduplicated on a 4 px grid using overflow-safe `int64` dynamic strides, normalized as `interest_points_per_mp`.

### 3.2 Photometric, entropy, Otsu & color (`via/analyzers/photometric.py`)
- **Shannon luminance entropy (`0–8 bits`, `+0.0` eliminates `-0.0`):**
  - `< 5.2 bits` -> `low_tonal_entropy` (severely narrow dispersion)
  - `5.2 <= H < 6.0 bits` -> `moderate_tonal_entropy` (narrow dispersion; below typical `>= 6.0` well-lit photorealistic target; rich scenes typically score `>= 6.8 bits`)
- **Percentiles & effective contrast:** Derived directly from the 256-bin luminance histogram (`P01, P05, P50, P95, P99`). `effective_contrast_p95_p05 < 0.35` triggers `low_contrast_flat`.
- **Otsu threshold & bimodality ratio (`eta`):** Uses exact class convention `dark <= otsu_t`, `bright > otsu_t` with midpoint tie-breaking across tied argmax valleys. Zero-variance uniform images return `otsu_uniform=True` and `binary_bright_pct=0.0`.
  - **Caveat:** Global Otsu is a 1D luminance cut assuming a bimodal histogram — **not** semantic foreground/background silhouette segmentation! `otsu_bimodality_eta = sigma_B^2 / sigma_T^2` (`0..1`) quantifies validity: `>= 0.65` strongly bimodal, `0.40–0.65` moderate, `< 0.40` unimodal/multimodal (binary split is arbitrary).
- **Light-flow zones & scene key:** Shadows (`< 25%`), Midtones (`25–75%`), Highlights (`> 75%`). Classifies `key_type` as `low_key` (`P50 < 0.30` and `S >= 50%`), `high_key` (`P50 > 0.70` and `H >= 45%`), or `mid_key`. Emits `unbalanced_light_flow` if `M > 90%`, or `S > 75% & H < 2%`, or `H > 75% & S < 2%`.
- **Clipping (luma + per-channel):** `crushed_blacks_pct` (`luma < 0.03`, flag `>= 12%`), `blown_highlights_pct` (`luma > 0.97`, flag `>= 6%`), plus per-channel highlight clipping (`R/G/B >= 254`; emits `channel_highlight_clipping` when `any >= 6%` even if luma `< 0.97`) and shadow clipping (`R/G/B <= 1`).
- **Color saturation & warmth:**
  - **Luma-gated uint8 saturation:** Computes `(cmax - cmin) / cmax` only where `cmax > 12` (~5% luma) so dark 8-bit quantization noise (e.g., `RGB(1,0,0)`) never reads `1.0` saturation. Flags `very_high_saturation` (`> 0.62`) and `desaturated_palette` (`< 0.14`); also reports `chroma_weighted_saturation`.
  - **Exposure-normalized warmth & local spread:** `normalized_warmth_index = (mean(R) - mean(B)) / max(mean_luma_255, 12.75)` (`> +0.08` Warm/Quente, `< -0.08` Cool/Fria, else Neutral/Neutra) plus `warm_cool_spread` (std of normalized warmth across an `8×6` grid so warm-subject vs cool-background scenes aren't masked by global cancellation). Emits `flat_temperature` when `|norm_warmth| < 0.04` and `warm_cool_spread < 0.06`.

### 3.3 Directional oversharpening & noise-vs-detail separation (`via/analyzers/sharpness.py`)
- **Directional edge-normal overshoot detector:** Samples luminance along each strong edge's gradient normal (`-5..-3` dark plateau, `-2..+2` shoulders, `+3..+5` bright plateau) and compares shoulder extrema against median outer plateaus. Clean monotonic step edges (pixel art, UI, checkerboards) remain within `[outer_lo, outer_hi]` and score `0.0%` overshoot (`Low`/`Baixo`), whereas real sharpening halos (`UnsharpMask`, aggressive CAS) overshoot/undershoot beyond the plateaus (`Moderate`: `score >= 28` or `overshoot >= 8%`; `High`: `score >= 52` or `overshoot >= 18%`).
- **Four causes of high-frequency edge spikes:** (1) artificial oversharpening halos, (2) intentional stylized ink outlines, (3) pixel-art step grids (check non-integer scaling & JPEG ringing), (4) isotropic noise / dithering / visual clutter.
- **Noise-vs-detail separation:**
  - **Immerkaer (1996) separable 3×3 MAD noise estimator (`estimated_noise_sigma`):** Applies `[1,-2,1]^T * [1,-2,1]` on non-edge pixels (`sigma = MAD / (6 * 0.67448975)`).
  - **Structure Tensor Coherence (`edge_coherence` in `[0,1]`):** Energy-weighted `((Jxx - Jyy)^2 + 4 Jxy^2) / (Jxx + Jyy + eps)^2`. Coherent edges/outlines approach `0.7–1.0`; isotropic random noise/grain falls to `0.05–0.25`.
  - Sets `noise_dominated = True` when `(sigma >= 0.025 and coherence < 0.35)` or `(sigma >= 0.04 and coherence < 0.48 and sigma / mean_grad > 0.45)`, suppressing false oversharpening halos on noisy frames.
- **Native-resolution zoom hotspot:** Exact `O(H×W)` 2D summed-area-table hotspot mapped back to `hotspot_native_xy` on the **native cropped viewport** so `zoom_check` 3× inspects true native pixels.

### 3.4 Mode B A/B fidelity (`via/analyzers/fidelity.py`)
- **Geometric Parity Guard:** Compares candidate vs reference effective viewport aspect ratios. If relative delta `> 2%`, default `--align-mode error` refuses silent stretched diff (`geometric_mismatch=True`, `pixel_diff_valid=False`). Explicit `--align-mode letterbox` or `stretch` is supported with warnings.
- **Strictly monotonic `float64` PSNR:** Computed in 256-row chunks for low RAM. Bit-identical inputs (`mse == 0.0`) return `psnr_db: null`, `psnr_infinite: true` (no non-monotonic `99.99` dB sentinel).
- **Luma/chroma MAE & `SSIM-lite`:** Splits RGB `MAE` into Rec.709 `mae_luma_0_255` and `mae_chroma_0_255`, and computes pure-NumPy Wang et al. (2004) luminance SSIM (`sigma=1.5`). Reports `native_pixel_exact` (`true` only when both viewports match the analysis canvas 1:1).
- **Safe relative retention & viewport-aware warnings:** When reference `interest_points == 0`, reference is `100.0%` and candidates return `null` with a warning. `oversharpening_inflation_warning` (`item_px <= ref_px`) and `upscaled_oversharpening_warning` (`item_px > ref_px`) both use `effective_viewport` pixel counts.

## 4. Lightweight Region of Interest (ROI) Model (`via/analyzers/spatial.py`)

Runs without neural networks or heavy segmentation in pure NumPy on a `160×90` `BOX`-downsampled proxy:
- **Multi-cue bottom-up saliency (`--roi auto`):**
  $$S(x, y) = 0.40 \cdot \hat{C}_{\text{DoG-luma}} + 0.30 \cdot \hat{C}_{\text{Achanta-color}} + 0.30 \cdot \hat{E}_{\text{Sobel-grad}}$$
  Extracts the bounding box of the top-20% saliency core and weighted centroid. Also supports `--roi thirds` (densest `3×3` quadrant), `--roi x,y,w,h` (explicit % box), or `--roi off`.
- **ROI vs background deltas:** `detail_density_ratio`, `luma_contrast_delta`, `saturation_delta`, `warmth_delta`, and `sharpness_delta`.
- **Border HUD contamination check:** Compares top/bottom 12% strips against the interior; flags `suspected_hud_or_overlay_contamination` when border strips exhibit disproportionately sharp/energetic high-frequency activity alongside elevated clipping or tracker density relative to the interior.
- **Limitation:** Auto/thirds ROI is low-level contrast/color/edge saliency, **not** semantic object detection (bright HUDs, specular water, or lens flares can pull the proxy box; confidence is hard-capped at `<= 0.65 Medium`).

## 5. Five-Layer Output Separation & Confidence Hard Caps (`via/diagnostics.py`)

Every diagnostic report strictly separates five epistemic layers:
1. `objective_measurements` — raw numbers, units, scale (`native` vs `analysis`), and preconditions only (zero verdicts).
2. `mathematical_interpretations` — domain-neutral signal statements (histogram dispersion, Otsu `eta`, Gini, coherence).
3. `perceptual_inferences` — rule-based perceptual hypotheses (`indicates` / `suggests`).
4. `probable_diagnoses` — ranked `P0/P1/P2` root-cause hypotheses with `supporting_evidence`, mandatory `alternative_explanations`, and per-diagnosis `confidence`.
5. `correction_recommendations` — concrete engineering/art/capture actions with `target_domain` and `verification_step`.

**Confidence thresholds:** `High >= 0.75` (requires `>= 2` corroborating cues AND no active cap below `0.75`), `Medium: 0.40–0.74`, `Low < 0.40`.

| Condition / Cap ID | Hard Cap | Max Level | Reason |
| --- | ---: | --- | --- |
| `lossy_input` (JPEG, lossy WebP/AVIF) | `<= 0.65` | `Medium` | Lossy compression adds ringing/chroma artifacts |
| `downsampled_analysis` (`analysis < viewport`) | `<= 0.65` | `Medium` | Downsampling attenuates 1:1 halos & micro-detail |
| `unverified_edge_triage` (Moderate/High halo) | `<= 0.65` | `Medium` | Requires visual confirmation on native 3× `zoom_check` |
| `auto_roi_proxy` (`--roi auto` or `thirds`) | `<= 0.65` | `Medium` | Bottom-up saliency is not semantic segmentation |
| `style_auto_intent` (`--style auto`) | `<= 0.60` | `Medium` | Cannot separate intentional art look from defect without style prior |
| `tiny_image` (`< 128px`) or `few_edges` (`< 50`) | `<= 0.35` | `Low` | Insufficient pixel/edge sample size |
| `ab_geometric_mismatch` (aspect delta `> 2%`) | `0.00` | `Low` | Pixel diff refused/invalid across mismatched geometry |
| Single static frame temporal scope | `0.00` | `Low` | FPS, shimmer, stutter, and motion blur cannot be measured from 1 frame |

## 6. Temporal Analysis Feasibility Study (Spec Only — Future Phase 2)

> **History:** this section was written for v2.0.0. Video and frame sequences are now measured (experimental): see [video_and_temporal.md](./video_and_temporal.md). What stays true: Static single-image analysis cannot measure runtime FPS, frame pacing, temporal anti-aliasing (TAA) smearing, or sub-pixel shimmering.

### 6.1 What lightweight temporal analysis can measure (without heavy AI)
- **Phase 2A — Ordered frame sequences (2–30 sequential PNG/JPEG frames + `--fps`, zero new dependencies):**
  - *Inter-frame temporal stability / flicker:* Per-frame luminance mean/histogram delta and temporal variance of `tracker_mask` (detects sub-pixel aliasing and FSR/DLSS shimmering on foliage/wires).
  - *TAA smearing / motion-blur proxy:* Tracks edge sharpness (`grad_mag` / `lap`) drop across consecutive frames relative to inter-frame motion energy.
  - *Frame pacing / duplicate-frame detection:* Near-zero inter-frame `MAE < 0.5` flags dropped/duplicated frames or 30 FPS content inside a 60 FPS capture container.
- **Phase 2B — Video containers (MP4/WebM/MKV):**
  - Adds lightweight motion-vector magnitude (block-SAD on a `160×90` or `320×180` proxy in pure NumPy, or optional dense Farnebäck flow) to distinguish **camera-pan motion blur** from **static-camera temporal shimmer**.

### 6.2 Dependency & packaging trade-offs
| Tier | Input scope | Dependencies | Added Python wheel size | Recommendation |
| --- | --- | --- | ---: | --- |
| **Phase 2A (Core)** | Ordered frame files + `--fps` | Existing `numpy` + `Pillow` | `0 MB` | Implement first — zero dependency risk, covers controlled game-dev frame dumps. |
| **Phase 2B (Soft CLI dep)** | Video clips (`.mp4/.webm/.mkv`) | System `ffmpeg` / `ffprobe` via `subprocess` pipe (`rawvideo rgb24`) | `0 MB` | Pragmatic video path — extracts exact PTS timestamps (`ffprobe`) for true frame pacing without heavy binary wheels. |
| **Phase 2C (Optional extra)** | Dense optical flow (Farnebäck) | `opencv-python-headless` (optional `[temporal]` extra) | `60–90 MB` | Strictly optional plugin; never a required core dependency. |

### 6.3 RAM & CPU budgets (engineering constraints)
- **Mandatory O(1) streaming RAM budget (~40–65 MB at `1280×720`):** Keep only a **2–3 frame sliding window** in RAM (`~2.8 MB` uint8 RGB + `~3.7 MB` float32 luma + `~11.1 MB` Sobel per active frame). Never load a full clip tensor into memory (a naive 300-frame 1080p float32 buffer would exceed `~8–10 GB` RAM). Enforce `--max-frames` (default `60`, hard cap `300`) and `--frame-stride`.
- **Two-speed CPU pipeline:**
  - *Fast per-frame loop (every sampled frame, skipping Harris/oversharpening):* Luma diff, `tracker_mask` shimmer variance, duplicate-frame check, and `160×90` block-SAD motion magnitude (~25–45 ms/frame on 1 CPU core at 720p -> ~1.5–2.7 s for 60 frames).
  - *Keyframe deep pass (2–4 selected keyframes: start, peak-motion, peak-shimmer):* Reuses the existing `spatial`, `sharpness`, and `photometric` analyzers only on selected keyframes.
- **Temporal confidence rules:** 1 frame -> `0.0 / Low` (unmeasurable); `>= 3` sequential frames -> up to `Medium` for shimmer/stability; `>= 10` frames + real `ffprobe` PTS/FPS metadata + lossless/high-bitrate capture -> eligible for `High`.

## 7. Resource Consumption & Benchmarks (v1.2 vs v2.0.0)

Real apples-to-apples subprocess benchmarks (`os.wait4` wall time + peak RSS `ru_maxrss` + `tracemalloc`) executed on identical deterministic `360p–4K` synthetic PNG scenes (AMD Ryzen 3 3200G 4C/4T, Python 3.15.3, NumPy 2.5.4, Pillow 12.3.0, fresh `-B` subprocesses).

### 7.1 Before (v1.2) vs After (v2.0.0) — Default CLI (`--analysis-width 1280`)
*(1080p / 1440p / 4K inputs downscaled to `1280×720` analysis canvas.)*

| Resolution | Single Basic (`--no-overlay`) | Single Maps (`heatmap+zoom`) | Single + Extra Maps | A/B Basic | A/B Maps | A/B Extra Maps | `tracemalloc` Peak (Single / A/B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `640×360` | `0.565s -> 0.387s` (**1.46×**) \| `66.9 -> 62.1 MB` (-7.2%) | `0.604s -> 0.557s` (**1.08×**) \| `66.8 -> 64.3 MB` (-3.8%) | `0.741s -> 0.575s` (**1.29×**) \| `66.9 -> 64.8 MB` (-3.2%) | `0.621s -> 0.532s` (**1.17×**) \| `70.0 -> 65.9 MB` (-5.8%) | `0.767s -> 0.735s` (**1.04×**) \| `70.2 -> 69.7 MB` (-0.7%) | `0.971s -> 0.927s` (**1.05×**) \| `70.3 -> 70.1 MB` (-0.2%) | `20.5 -> 22.0 MB` (+7.2%) / `23.1 -> 24.1 MB` (+4.0%) |
| `1280×720` | `0.934s -> 0.782s` (**1.19×**) \| `131.7 -> 109.6 MB` (-16.8%) | `1.165s -> 0.977s` (**1.19×**) \| `133.8 -> 112.1 MB` (-16.2%) | `1.443s -> 1.245s` (**1.16×**) \| `131.0 -> 112.0 MB` (-14.6%) | `1.575s -> 1.265s` (**1.25×**) \| `143.0 -> 140.5 MB` (-1.7%) | `1.883s -> 1.575s` (**1.19×**) \| `143.1 -> 144.9 MB` (+1.2%) | `2.589s -> 2.220s` (**1.17×**) \| `143.5 -> 148.2 MB` (+3.3%) | `79.2 -> 65.8 MB` (-17.0%) / `86.4 -> 88.4 MB` (+2.3%) |
| `1920×1080` | `1.048s -> 0.689s` (**1.52×**) \| `138.2 -> 115.4 MB` (-16.5%) | `1.283s -> 0.879s` (**1.46×**) \| `141.0 -> 117.8 MB` (-16.5%) | `1.462s -> 1.199s` (**1.22×**) \| `138.0 -> 117.7 MB` (-14.7%) | `1.708s -> 1.418s` (**1.20×**) \| `158.2 -> 144.4 MB` (-8.7%) | `2.049s -> 1.780s` (**1.15×**) \| `158.4 -> 153.8 MB` (-2.9%) | `2.899s -> 2.510s` (**1.15×**) \| `158.3 -> 153.7 MB` (-2.9%) | `79.2 -> 63.7 MB` (-19.6%) / `86.4 -> 88.4 MB` (+2.3%) |
| `2560×1440` | `1.043s -> 0.687s` (**1.52×**) \| `146.0 -> 119.2 MB` (-18.4%) | `1.095s -> 0.892s` (**1.23×**) \| `145.8 -> 121.9 MB` (-16.4%) | `1.375s -> 1.152s` (**1.19×**) \| `145.8 -> 121.8 MB` (-16.5%) | `1.534s -> 1.250s` (**1.23×**) \| `171.1 -> 154.2 MB` (-9.9%) | `1.975s -> 1.612s` (**1.23×**) \| `171.3 -> 159.9 MB` (-6.7%) | `2.570s -> 2.266s` (**1.13×**) \| `171.4 -> 162.5 MB` (-5.2%) | `79.2 -> 61.5 MB` (-22.4%) / `86.4 -> 88.4 MB` (+2.3%) |
| `3840×2160` | `1.084s -> 0.733s` (**1.48×**) \| `163.6 -> 135.3 MB` (-17.3%) | `1.231s -> 0.950s` (**1.30×**) \| `163.5 -> 137.8 MB` (-15.7%) | `1.623s -> 1.238s` (**1.31×**) \| `163.5 -> 138.2 MB` (-15.5%) | `1.727s -> 1.335s` (**1.29×**) \| `206.5 -> 169.8 MB` (-17.8%) | `2.083s -> 1.715s` (**1.22×**) \| `206.3 -> 174.5 MB` (-15.4%) | `2.740s -> 2.360s` (**1.16×**) \| `206.3 -> 178.1 MB` (-13.7%) | `79.2 -> 60.1 MB` (-24.2%) / `86.4 -> 88.4 MB` (+2.3%) |

*(With `--auto-trim-bars` on default basic: `1080p` `1.093s -> 0.692s` [**1.58×**, RSS `138.3 -> 115.6 MB`]; `4K` `1.341s -> 0.775s` [**1.73×**, RSS `163.5 -> 147.8 MB`].)*

### 7.2 Before (v1.2) vs After (v2.0.0) — Native Resolution (`--analysis-width 0`)
| Resolution | Single Basic | Single Maps | Single + Extra Maps | A/B Basic | A/B Maps | A/B Extra Maps (v2.0.0) | `tracemalloc` Peak (Single / A/B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1920×1080` | `1.652s -> 1.118s` (**1.48×**) \| `238.2 -> 179.7 MB` (**-24.5%**) | `1.909s -> 1.394s` (**1.37×**) \| `238.2 -> 181.6 MB` (-23.8%) | `2.587s -> 1.978s` (**1.31×**) \| `238.1 -> 181.3 MB` (-23.8%) | `3.036s -> 2.203s` (**1.38×**) \| `265.7 -> 221.6 MB` (-16.6%) | `3.540s -> 2.854s` (**1.24×**) \| `260.2 -> 226.6 MB` (-12.9%) | `4.178s` \| `234.8 MB` | `177.0 -> 130.5 MB` (-26.3%) / `191.9 -> 166.6 MB` (-13.2%) |
| `2560×1440` | `2.407s -> 1.609s` (**1.50×**) \| `389.0 -> 275.4 MB` (**-29.2%**) | `2.837s -> 2.133s` (**1.33×**) \| `389.1 -> 277.7 MB` (-28.6%) | `3.819s -> 3.080s` (**1.24×**) \| `389.1 -> 278.0 MB` (-28.6%) | `4.517s -> 3.531s` (**1.28×**) \| `435.1 -> 373.8 MB` (-14.1%) | `5.321s -> 4.454s` (**1.19×**) \| `435.1 -> 378.6 MB` (-13.0%) | `6.811s` \| `392.6 MB` | `313.9 -> 221.0 MB` (-29.6%) / `339.5 -> 308.1 MB` (-9.3%) |
| `3840×2160` | `4.843s -> 3.057s` (**1.58×**) \| `830.8 -> 572.0 MB` (**-31.2%**, -259 MB) | `5.766s -> 4.064s` (**1.42×**) \| `831.0 -> 574.7 MB` (-30.8%) | `8.134s -> 6.342s` (**1.28×**) \| `830.9 -> 574.4 MB` (-30.9%) | `9.452s -> 7.088s` (**1.33×**) \| `918.6 -> 765.3 MB` (-16.7%, -153 MB) | `11.371s -> 9.158s` (**1.24×**) \| `918.7 -> 765.1 MB` (-16.7%) | `14.223s` \| `796.7 MB` | `705.0 -> 480.7 MB` (**-31.8%**) / `761.4 -> 660.9 MB` (-13.2%) |

**Honest Trade-Off Note:** Every tested configuration is **1.04×–1.73× faster** than v1.2 even while computing substantially more diagnostics (directional edge-normal oversharpening, Immerkaer noise + coherence, ROI saliency, pure-NumPy `SSIM-lite`, native 3× zoom, and 5-layer structured diagnostics). On 720p-capped A/B (`--analysis-width 1280`), `tracemalloc` peak increases slightly by `+2.0 MB` (`+2.3%`: `86.4 -> 88.4 MB`) due to `SSIM-lite` + reference luma retention (with `1280×720` A/B Maps/Extra RSS at `+1.2%`/`+3.3%`), and at `360p` single basic `tracemalloc` is `+1.5 MB` (`20.5 -> 22.0 MB`) from v2.0 package/diagnostic structures while process RSS still dropped `-7.2%`. At `1080p–4K` native, v2.0.0 cuts peak RSS by **24.5%–31.2%** single and **14.1%–16.7%** A/B.

### 7.3 Per-Module Resource Consumption (`--analyzers`, `--no-overlay`)
| Analyzer Module | `1280×720` Wall / RSS / `tracemalloc` Peak | `3840×2160` Native Wall / RSS / `tracemalloc` Peak |
| --- | ---: | ---: |
| `photometric` | `0.304s` \| `60.4 MB` \| `18.38 MB` | `0.628s` \| `254.8 MB` \| `159.00 MB` |
| `roi` | `0.320s` \| `76.1 MB` \| `34.62 MB` | `0.721s` \| `359.9 MB` \| `288.57 MB` |
| `sharpness` | `0.431s` \| `108.5 MB` \| `64.86 MB` | `1.323s` \| `548.4 MB` \| `472.81 MB` |
| `spatial` | `0.481s` \| `98.2 MB` \| `53.58 MB` | `1.811s` \| `572.1 MB` \| `475.45 MB` |
| `all` (single) | `0.661s` \| `109.6 MB` \| `65.75 MB` | `3.034s` \| `572.1 MB` \| `480.73 MB` |
| `fidelity` (A/B) | `0.439s` \| `117.1 MB` \| `71.56 MB` | `1.682s` \| `629.9 MB` \| `517.48 MB` |
| `all` (A/B) | `1.223s` \| `140.2 MB` \| `88.37 MB` | `7.011s` \| `765.3 MB` \| `660.86 MB` |

### 7.4 Map Generation Cost (`--maps`, Per Map Call)
| Map | `1280×720` Native | `1920×1080` Native | `3840×2160` Default (`1280w`) | `3840×2160` Native | v1.2 -> v2.0 4K Native `tracemalloc` Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| `zoom_check` (native 3×) | `15.6 ms` (`+0.28 MB`) | `15.6 ms` (`+0.28 MB`) | `14.1 ms` (`+0.28 MB`) | `15.3 ms` (`+0.28 MB`) | `+0.25 -> +0.28 MB` (crops true native pixels) |
| `binary_entropy` | `27.6 ms` (`+1.76 MB`) | `53.3 ms` (`+3.96 MB`) | `22.1 ms` (`+1.76 MB`) | `200.0 ms` (`+15.82 MB`) | `+79.10 -> +15.82 MB` (**-80% RAM**) |
| `roi` (new v2.0) | `104.8 ms` (`+0.26 MB`) | `220.7 ms` (`+0.26 MB`) | `114.9 ms` (`+0.26 MB`) | `836.0 ms` (`+0.26 MB`) | N/A (new) |
| `keypoints` | `106.7 ms` (`+0.26 MB`) | `219.9 ms` (`+0.26 MB`) | `112.6 ms` (`+0.26 MB`) | `824.8 ms` (`+0.26 MB`) | `+0.28 -> +0.26 MB` |
| `diff` (A/B) | `110.0 ms` (`+7.03 MB`) | `255.6 ms` (`+15.82 MB`) | `118.6 ms` (`+7.03 MB`) | `862.5 ms` (`+63.28 MB`) | `+340.14 -> +63.28 MB` (**-81% RAM**) |
| `heatmap` | `142.1 ms` (`+2.88 MB`) | `265.7 ms` (`+2.88 MB`) | `151.3 ms` (`+2.88 MB`) | `937.8 ms` (`+2.88 MB`) | `+3.02 -> +2.88 MB` |
| `light_flow` | `141.1 ms` (`+2.89 MB`) | `315.7 ms` (`+6.19 MB`) | `121.7 ms` (`+2.89 MB`) | `1,157.0 ms` (`+23.99 MB`) | `+340.14 -> +23.99 MB` (**-93% RAM**) |

*(Remaining `~825–1,157 ms` on full 4K native maps is dominated by Pillow zlib PNG encoding of `6–11 MB` 4K RGB outputs; 256-entry uint8 LUT rendering eliminated `80%–93%` of Python array allocations.)*
