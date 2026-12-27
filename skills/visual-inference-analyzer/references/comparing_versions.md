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

A difference is left blank when the pair is `not_matched` or `insufficient_data`.

## What the caller declares

| Option | Declares | Effect | Never does |
|---|---|---|---|
| `--same-camera` | the camera did not move | whole-frame color, tone and vignette changes are computed for a `not_matched` pair | release SSIM, per-pixel color or detail-loss conclusions; VIA does not check the camera |
| `--scene day\|sunset\|night\|cave\|underwater\|rain` | what the scene should be | `PHO-FLAT` drops to P2 at night, in caves, under water and in rain; a cool or washed-out sunset raises `SCN-SUNSET-COOL` | remove an alert; `PHO-CRUSH` keeps its severity |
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
`exposure_settled` (wait for auto exposure), `resolution`, `graphics_preset`. Put them in a JSON file per image
and pass `--capture-meta a.json --capture-meta b.json`: changed variables are listed.
