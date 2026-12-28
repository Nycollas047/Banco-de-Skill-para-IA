#!/usr/bin/env python3
"""Does VIA still give the right answer when the answer is known?

Usage: python3 scripts/self_check.py
Draws small scenes, changes one thing at a time and checks what the tool concludes. Exit code 1 means:
do not base a code change on this copy. Passing means these cases are right, not that every game is.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
W, H = 960, 540


def leaves() -> np.ndarray:
    rng = np.random.default_rng(1)
    image = Image.new("RGB", (W, H), (70, 90, 60))
    draw = ImageDraw.Draw(image)
    for _ in range(5200):
        x, y, a, size = rng.integers(0, W), rng.integers(0, H), rng.uniform(0, 6.28), rng.uniform(5, 22)
        c = int(rng.uniform(-45, 60))
        draw.line((x, y, x + size * np.cos(a), y + size * np.sin(a)), fill=(80 + c, 115 + c, 60 + c), width=int(rng.integers(1, 4)))
    return np.asarray(image).astype(np.float32)


def spot(cx: float, cy: float, rx: float, ry: float) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W]
    return np.clip((1.3 - np.hypot((x - cx) / rx, (y - cy) / ry)) / 0.6, 0, 1)[..., None]


def main() -> int:
    base = leaves()
    rows = np.arange(H, dtype=np.float32)[:, None, None]
    haze = np.clip(0.9 - rows / H, 0, 1) * 0.7
    blurred = np.asarray(Image.fromarray(base.astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
    small = Image.fromarray(base.astype(np.uint8)).resize((W // 2, H // 2), Image.Resampling.BOX)
    far = np.asarray(Image.fromarray(base.astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32)
    grain = base * 0 + 110 + 30 * rows / H
    grain[H // 2 :, : W // 2] += np.random.default_rng(3).normal(0, 18, (H - H // 2, W // 2, 1))
    pairs = {
        "half brightness": (base * 0.5, "none"), "brighter": (base * 1.2, "none"),
        "contact shadow added": (base * (1 - 0.6 * spot(480, 400, 90, 26)), "none"), "haze": (base * (1 - haze) + 185 * haze, "none"),
        "blur": (blurred, "less"), "half resolution": (np.asarray(small.resize((W, H), Image.Resampling.BICUBIC)), "less"),
        "blurred background": (np.where(rows < H * 0.45, far, base), "less"), "blur and dark": (blurred * 0.7, "less"),
    }
    results: list[tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory() as folder:
        def save(name: str, data: np.ndarray) -> str:
            path = str(Path(folder) / f"{name}.png")
            Image.fromarray(np.clip(data, 0, 255).astype(np.uint8)).save(path)
            return path

        def tool(script: str, *args: str) -> dict:
            done = subprocess.run([sys.executable, str(HERE / script), *args], capture_output=True, text=True)
            try:
                return json.loads(done.stdout)
            except ValueError:
                return {"failed": (done.stdout + done.stderr)[-200:]}

        reference = save("reference", base)
        for index, (name, (data, wanted)) in enumerate(pairs.items()):
            answer = tool("analyze_visual_inference.py", reference, save(f"c{index}", data), "--same-camera", "--no-overlay",
                          "--analyzers", "all,edge,frequency", "--answer", "--verify", "detail_loss")
            got = next((c.get("direction", {}).get("img2") for c in answer.get("claims", [])), None)
            results.append((f"detail after: {name}", got == wanted, f"expected {wanted}, got {got}"))

        def alerts(path: str) -> dict[str, str]:
            report = tool("analyze_visual_inference.py", path, "--json", "--no-overlay")
            found = report.get("results", [{}])[0].get("diagnostics", {}).get("probable_diagnoses", [])
            return {d["id"]: d["severity"] for d in found}

        noisy, foggy = alerts(save("grain", grain)), alerts(save("fog", base * 0.2 + 150))
        results.append(("noise in a quarter of the frame is seen", "SHP-NOISE-LOCAL" in noisy, str(noisy)))
        results.append(("leaves are not called noise", "SHP-NOISE-LOCAL" not in alerts(reference), ""))
        results.append(("fog is not a P1 fault", foggy.get("PHO-FLAT") != "P1", str(foggy)))

        for name, shade, wanted in (("no shadow", 0.0, "no_darkening"), ("contact shadow", 0.45, "darker_at_the_feet")):
            picture = save(name.replace(" ", "_"), base * (1 - shade * spot(480, 366, 48, 15)))
            got = tool("scene_tools.py", "contact", picture, "--feet", "50,66.7", "--width", "8.3").get("state")
            results.append((f"feet with {name}", got == wanted, f"expected {wanted}, got {got}"))

        lod = tool("scene_tools.py", "lod", "--triangles", "1000", "--area", "12.566", "--fov", "90", "--height", "1000", "--distances", "10")
        size = lod.get("levels", [{}])[0].get("px_per_visible_triangle", 0)
        # Unit sphere at 10 units, 50 px per unit: silhouette pi * 50^2 px through 500 triangles.
        results.append(("triangle size of a sphere", abs(size - 15.71) < 0.05, f"expected 15.71, got {size}"))

        # Three boxes under a camera that looks 40 degrees down with a focal length of one picture width.
        tilt, turn, focal, centre = np.radians(40), np.radians(30), 960.0, np.array([W / 2, H / 2])
        view = np.array([[1, 0, 0], [0, np.cos(tilt), -np.sin(tilt)], [0, np.sin(tilt), np.cos(tilt)]]) @ np.array(
            [[np.cos(turn), 0, -np.sin(turn)], [0, 1, 0], [np.sin(turn), 0, np.cos(turn)]])
        eye = -np.linalg.inv(view) @ np.array([0, 0, 10.0])

        def project(p):
            q = view @ (np.array(p, float) - eye)
            return q[:2] / q[2] * focal + centre

        picture = Image.new("RGB", (W, H), (120, 140, 110))
        pen, lines = ImageDraw.Draw(picture), {"x": [], "z": [], "up": []}
        for x, z, shade in ((-3.4, 1.0, 200), (1.6, 0.6, 230), (-2.2, -2.4, 60)):
            c = {(i, j, k): project((x + 1.6 * i, -1.3 * j, z + 1.5 * k)) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
            for face, tone in (([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], 0.7), ([(1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)], 0.45),
                               ([(0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)], 1.0)):
                pen.polygon([tuple(c[v]) for v in face], fill=(int(shade * tone), int(90 * tone), int(80 * tone)))
            for group, ends in (("x", [((0, 1, 0), (1, 1, 0)), ((0, 0, 0), (1, 0, 0))]), ("z", [((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1))]),
                                ("up", [((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0))])):
                for a, b in ends:
                    p, q = c[a] * 0.9 + c[b] * 0.1 + 1.5, c[a] * 0.1 + c[b] * 0.9 - 1.0
                    lines[group].append([p[0] / W * 100, p[1] / H * 100, q[0] / W * 100, q[1] / H * 100])
        picture.save(str(Path(folder) / "boxes.png"))
        marks = Path(folder) / "marks.json"
        marks.write_text(json.dumps({"lines": lines}))
        camera = tool("perspective.py", str(Path(folder) / "boxes.png"), str(marks)).get("camera", {})
        good = abs(camera.get("looks_down_deg", 0) - 40) < 3 and abs(camera.get("focal_in_picture_widths", 0) - 1) < 0.1
        results.append(("camera behind three drawn boxes", good, f"expected 40 deg and 1.0, got {camera}"))
        save("empty", base * 0 + 120)
        blank = tool("perspective.py", str(Path(folder) / "empty.png"), str(marks))
        results.append(("no perspective from an empty picture", all(d["state"] == "unknown" for d in blank.get("directions", {"x": {"state": ""}}).values()), ""))

    from via.analyzers.color import analyze_color
    from via.analyzers.pixel_grid import analyze_pixel_grid
    from via.input_quality import BLOCK_GRID_SUPPORT, block_grid

    ramp = np.linspace(40, 62, 400)[:, None, None].repeat(640, axis=1).repeat(3, axis=2)
    noise = np.random.default_rng(1).uniform(-0.5, 0.5, (400, 640, 1))
    plain, dithered = (analyze_color(np.rint(v).astype(np.uint8)) for v in (ramp, ramp + noise))
    results.append(("steps in a plain gradient", plain["banding_detected"], str(plain["banding_staircase_pct"])))
    results.append(("no steps once it is dithered", not dithered["banding_detected"], str(dithered["banding_staircase_pct"])))
    y, x = np.mgrid[0:512, 0:512]
    support = block_grid((200 + ((x // 32 + y // 32) % 2) * 6).astype(np.float32))[1]
    results.append(("walls on the 8 px grid are not compression", support < BLOCK_GRID_SUPPORT, str(support)))
    art = np.random.default_rng(0).integers(0, 4, (60, 80, 1)).repeat(3, axis=2).astype(np.uint8) * 60
    grid = analyze_pixel_grid(np.repeat(np.repeat(art, 4, 0), 4, 1))
    results.append(("4x pixel art", (grid["state"], grid["pixel_size"]) == ("one_grid", 4), str(grid["state"])))

    for name, ok, note in results:
        print(f"{'ok  ' if ok else 'FAIL'} {name}" + ("" if ok else f"  ({note})"))
    failed = sum(not ok for _, ok, _ in results)
    print(f"{len(results) - failed} of {len(results)} known answers right.")
    if failed:
        print("Do not change a project because of the failed measurements above.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
