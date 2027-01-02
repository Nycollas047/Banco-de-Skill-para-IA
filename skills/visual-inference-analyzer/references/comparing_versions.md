# Comparing versions of a game or shader

Added for repository issue 2. Tested on synthetic material only; no rule here is calibrated.

## Folders and reports

`--compare-dirs BEFORE AFTER` matches files by name without extension and runs the normal two-image analysis
on each pair (`all,tone,chroma,vignette`). With `--out-dir` it writes `compare.md`, `compare.json` and, per
scene, `report.json` plus the `before_after` and `diff` PNGs. `--crop`, `--exclude-rect`, `--style`,
`--auto-align`, `--source-lossy`, `--foliage` and `--same-camera` apply to every scene.

`--diff-reports OLD NEW` builds the same table from two `--report` files, matching images by position.
It does not check that both show the same shot.

Alerts whose severity changed are listed apart (`P1 → P0`), and so are notes about the comparison itself
(`FID-*`). `--same-camera-only cena1,cena3` vouches for the camera in those scenes only; a vouched pair that is
still `not_matched` gets a warning, because it may be another instant.

`--noise-dir DIR` takes a second capture of the BEFORE version (same file names, any subset). The table gains the
change that version shows against itself and says whether each difference is above it. Up to 2x the noise counts as
within it, because one repeat is one draw; that factor is a choice, not a calibration. Alerts that come and go
between the two captures are listed as unstable. A repeat that does not match the first picture is reported.

`--target-dir DIR` takes pictures of the look wanted. The report gives the OKLCH hue distance of both versions to it.
A new `SCN-SUNSET-COOL` in a scene that got closer is moved to `explained_alerts`: the reference wins over the rule.

`--jobs N` analyzes N pairs at a time in separate processes and writes the same single report. Each process needs its
own memory (see performance.md); 3 processes took 52 s against 95 s for 21 pairs on a 4-core machine running a game.

## Traps found on real captures (5.6.0)

- **A vignette that moves.** Two captures of one shader in The End had 20% and 29% of total black. The centre was
  equal and the corners 33% darker: the border shade had changed between the captures. `FID-BORDER` now says so.
  It cannot tell the game's vignette from one edited in the shader.
- **Small spots of a foreign color.** Raw blue rain splashes, 0.5% of an olive scene, moved no average. `COL-STRAY`
  lists where to look. Stained glass and glowing blocks raise it as well.
- **Scenery that did not load.** A patch of 3% of the screen or more that lost (or gained) its detail is now named
  with its box. Fog, light that crushed the area and a removed object look the same, so it asks you to check. A chunk
  replaced by other detailed scenery is not noticed.
- **Loading screen or menu captured by mistake.** `IMG-FLAT` flags a picture that is 80% one color. A night sky or a
  wall seen up close can raise it too.

A difference is left blank when the pair is `not_matched` or `insufficient_data`.

## Testing a game under Proton (Linux, Steam Deck)

Per version to compare (for example two Proton versions), same scene, same settings, same resolution:

1. `mkdir -p ~/mangologs`, then in the game's Steam launch options:
   `MANGOHUD_CONFIG="output_folder=/home/USER/mangologs" PROTON_LOG=1 mangohud %command%`
2. Leave `log_interval` unset. A log written every N ms is not one row per frame, and VIA refuses it.
3. `Shift_L+F2` starts and stops the frametime log. Walk the same route each time.
4. Capture PNG (in Steam: In-Game, "save an uncompressed copy"; the default JPEG hides detail). Hide the overlay
   (`Shift_R+F12`) or leave it out with `--exclude-rect`. Same file name for the same scene in both folders.
5. Compare the pictures with `--compare-dirs old/ new/ --out-dir out/`, and each log with
   `--fps-csv log.csv --answer`.
6. `PROTON_LOG=1` writes `~/steam-APPID.log`, which the Proton developers read; VIA does not read it.

VIA cannot say which layer (Proton, DXVK, VKD3D-Proton, driver or game) caused a difference. Not tried on a
machine running Proton; the log parser is tested with files in the MangoHud format.

## Home recipe: a new shader or graphics setting

1. Pick 4 to 6 places (day, dusk, night, cave, rain, water). Fix world seed, position, camera, time and weather.
2. Capture PNG with the old version **twice** (folders `old/` and `old2/`), then once with the new one (`new/`), with
   the same file names. Hide the HUD or use `--exclude-rect`.
3. Record 3 frametime logs per version over the same route (`logs_old/`, `logs_new/`). With Minecraft Java, F3 numbers
   are not a log: use MangoHud, PresentMon or CapFrameX.
4. Run:
   `--compare-dirs old/ new/ --noise-dir old2/ --same-camera --fps-compare logs_old/ logs_new/ --out-dir out/`
5. Read the budget block first, then *Onde mudou* and the `before_after` pictures. **Open the pictures.**
6. Look closer with `--zoom-at x,y` (up to 6 points) and `--maps banding` on a single picture.
7. Change one thing at a time. Keep the old version.

## Frame times between versions

`--fps-compare OLD NEW`: each side is one log or a folder of runs (`*_summary.csv` is skipped). It reports median,
P95, P99, average FPS, 1% low, stutters per minute and uneven pacing, as the median of the runs. "Outside the range of
the runs" means no run of one side reaches the other; it needs three runs a side, and
the report says how often equal versions would do the same by luck (10% with three, 3% with four, under 1% with five).
With two runs on one side it asks for more. With one run a side the variation is unknown and the table says so. A `.json` with the same keys (also `gpu_p50_ms`,
`cpu_p50_ms`) is accepted as a run and marked as declared. It runs alone or with `--compare-dirs`; the budget block
needs `--noise-dir` too.

## Video scenes

`--compare-segments scenes.json --video old.mp4 --compare-video new.mp4 --out-dir out/`, with
`{"cave": {"before": [12, 14, 16], "after": [40, 42, 44]}}` (seconds). Gives median, lowest and highest per scene and
`segments_frames.png`: **check that every frame belongs to its scene** before quoting a figure. Ranges that overlap
support no conclusion. Video frames carry compression. `--scan --thumbnails` gives 24 frames across a video, with
times, to choose them (it reads at most the scan limit; a longer file needs `--video-start`).

## What the simulated cuts showed

Automated tests apply, to one synthetic scene: render scale 77% and 50%, 50% plus sharpening, grain, median 5x5,
brightness +10%, 5 bits per channel, blur of half the frame, lifted shadows and an identical control. Each moves at
least one figure. **A median 5x5 (strong denoise) raised no alert**: only the pair figures show it. So no new alert
does not mean no loss. Thresholds were not checked with people.

## What the caller declares

| Option | Declares | Effect | Never does |
|---|---|---|---|
| `--same-camera` | the camera did not move | whole-frame color, tone and vignette changes are computed for a `not_matched` pair | release SSIM, per-pixel color or detail-loss conclusions; VIA does not check the camera |
| `--scene day\|sunset\|night\|cave\|underwater\|rain` | what the scene should be | `PHO-FLAT` drops to P2 at night, in caves, under water and in rain; a sunset that is cool on average, or muted with under 15% of its color between red and yellow, raises `SCN-SUNSET-COOL` (in a pair, not for a second image as warm and saturated as the first) | remove an alert; `PHO-CRUSH` keeps its severity |
| `--foliage` | leaf cutouts or pixel textures are in frame | a halo alert that sits mostly in dense texture becomes a P2 check | tell real sharpening apart from cutouts |
| `--gpu-passes file.json` | GPU time per pass | a table of milliseconds next to the comparison | measure cost, or assign a visual change to a pass |

With `--compare-dirs`, `--scene` also takes a JSON file such as `{"dia": "day", "caverna": "cave"}`.

`--foliage` needs care: in 14 real game captures the dense share was 40 to 93 percent, so it lowers most halo
alerts, including a real one. Compare with sharpening off when that is possible. A single frame could not
separate the two cases (a sharpened test scene showed almost no overshoot on its clean edges).

## GPU passes file

```json
{"reference": {"terrain": 3.85, "shadows": 1.5},
 "candidate": {"terrain": 3.90, "shadows": 2.4},
 "scenes": {"cave": {"reference": {"shadows": 1.2}, "candidate": {"shadows": 1.9}}}}
```

"One effect costs 1 ms and barely changes the picture" holds only when that effect alone was changed.

## Vignette

`--analyzers all,vignette` reports median corner brightness over median centre brightness. Dark content or HUD
in a corner reads the same as a vignette; use the change between two captures of the same shot.

## Automatic areas

`--auto-regions` reports brightness and saturation for color areas found on the reference and applied at the
same pixels to both. They are not sky, water or vegetation recognition. To name entities, edit a file from
`--propose-regions` and pass it to `--regions` on a single pair.

## Capture checklist

Same for both sides: `time_of_day`, `weather`, `ground_wetness`, `camera_position`, `hud`, `game_vignette`,
`exposure_settled` (wait for auto exposure), `resolution`, `graphics_preset`, `shader`, `shader_preset`,
`world_seed`. Put them in a JSON file per image and pass `--capture-meta a.json --capture-meta b.json`: changed
variables are listed. With `--compare-dirs` the two files describe the BEFORE and AFTER folders.
