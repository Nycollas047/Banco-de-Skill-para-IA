"""PNG views of a frame sequence: timeline, where outliers happen, motion arrows and the worst frames."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from via.analyzers.edge import detect_edges
from via.analyzers.spatial import (
    GRID_ALPHA,
    GRID_BASE_LEVEL,
    TIERS,
    compute_spatial_grid,
    detect_interest_points,
)
from via.core import FeatureCache
from via.render import BLOWN_FROM, CRUSHED_BELOW, _LIGHT_FLOW_LUT, clipping_colors, edge_strength_overlay, load_font
from via.visualization import colormaps
from via.visualization.maps import ADDED_RGB, LOST_RGB, _BACKGROUND, _footer, _save

_TEXT = (203, 213, 225)


def render_timeline(result: dict[str, Any], means: list[float], out_path: Path) -> Path:
    """Three fixed-axis panels over the frame index; repeated frames are marked on top."""
    width, panel, left = 900, 110, 56
    font = load_font(11)
    series = [
        ("changed pixels %", [row["changed_pct"] for row in result["transitions"]], 0, ADDED_RGB),
        ("temporal outliers %", [row["outlier_pct"] or 0.0 for row in result["frames"]], 1, LOST_RGB),
        ("mean luma 0-255", means, 0, (240, 228, 66)),
    ]
    img = Image.new("RGB", (width, panel * 3 + 8), _BACKGROUND)
    draw = ImageDraw.Draw(img)
    count = max(2, result["frame_count"])
    plot = width - left - 10
    for index, (label, values, offset, color) in enumerate(series):
        top = index * panel + 16
        height = panel - 26
        if index == 2:
            low, high = 0.0, 255.0
        else:
            low, high = 0.0, max(1.0, float(np.ceil(max(values, default=0.0))))
        draw.rectangle((left, top, left + plot, top + height), outline=(71, 85, 105))
        draw.text((left + 4, top - 14), label, fill=color, font=font)
        draw.text((6, top - 4), f"{high:g}", fill=_TEXT, font=font)
        draw.text((6, top + height - 8), f"{low:g}", fill=_TEXT, font=font)
        points = [
            (left + (offset + i) / (count - 1) * plot, top + height - (v - low) / (high - low) * height)
            for i, v in enumerate(values)
        ]
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
    for i, row in enumerate(result["transitions"]):
        if row["probable_cut"]:
            x = left + (i + 0.5) / (count - 1) * plot
            draw.line((x, 16, x, 3 * panel), fill=(204, 121, 167), width=1)
        if row["duplicate"]:
            x = left + i / (count - 1) * plot
            draw.line((x, 16, x, 22), fill=(248, 250, 252), width=2)
    notes = [
        f"x = frame index, 0 to {count - 1}. Upper white ticks = repeated frame, pink line = probable cut. Panel scales: the first two adapt "
        "to the maximum shown at their left, luma is fixed.",
    ]
    return _save(_footer(img, notes), "Sequence timeline", out_path)


def render_outlier_frequency(frequency: np.ndarray, base_rgb: np.ndarray, out_path: Path, *, colormap: str) -> Path:
    """Screen positions colored by how often they were temporal outliers, over a dimmed frame."""
    base = (base_rgb.mean(axis=2, keepdims=True) * 0.35).repeat(3, axis=2)
    colored = colormaps.apply(frequency, colormap, 0.0, 0.5).astype(np.float32)
    weight = np.clip(np.nan_to_num(frequency) / 0.05, 0.0, 1.0)[..., None]
    img = Image.fromarray((base * (1 - weight) + colored * weight).astype(np.uint8))
    notes = [
        "Color = fraction of analyzed frames in which that screen position was a temporal outlier. Gray = "
        "dimmed peak frame, shown where the fraction is near zero.",
        f"Colormap {colormap}, fixed range 0..0.5, values above are clipped. Positions are on screen: with a "
        "moving camera one object leaves a trail here.",
    ]
    scale = (colormaps.lut(colormap), "0", "0.5+")
    return _save(_footer(img, notes, scale=scale), "Where temporal outliers happen", out_path)


def render_flow(fastest: dict[str, Any], out_path: Path) -> Path:
    """Arrows of the tracked points for the transition with the fastest motion."""
    img = Image.fromarray((fastest["rgb"] * 0.6).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    speed = max(float(fastest["speed"]), 1e-3)
    gain = max(1.0, min(8.0, 14.0 / speed))
    for (x, y), (dx, dy), ok in zip(fastest["points"], fastest["flow"], fastest["ok"]):
        if not ok:
            draw.point((float(x), float(y)), fill=(148, 163, 184))
            continue
        end = (float(x + dx * gain), float(y + dy * gain))
        draw.line((float(x), float(y), *end), fill=ADDED_RGB, width=1)
        draw.ellipse((end[0] - 1.5, end[1] - 1.5, end[0] + 1.5, end[1] + 1.5), fill=LOST_RGB)
    notes = [
        f"{fastest['from']} to {fastest['to']}. Line from each grid point, dot at its end, length x{gain:.1f}. "
        "Gray dot without line = not tracked (flat area or failed round trip).",
    ]
    return _save(_footer(img, notes), "Optical flow (sparse)", out_path)


def render_evidence_frames(peak: dict[str, Any], out_path: Path) -> Path:
    """The frame with most outliers between its neighbours, and a copy with the outliers painted."""
    marked = peak["frames"][1].copy()
    marked[peak["mask"]] = (255, 0, 255)
    tiles = [*peak["frames"], marked]
    labels = [*peak["names"], f"{peak['names'][1]} outliers"]
    h, w = marked.shape[:2]
    canvas = Image.new("RGB", (w * 2 + 6, h * 2 + 6), (255, 255, 255))
    font = load_font(12)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        image = Image.fromarray(tile)
        draw = ImageDraw.Draw(image)
        box = draw.textbbox((6, 4), label, font=font)
        draw.rectangle((box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3), fill=_BACKGROUND)
        draw.text((6, 4), label, fill=(248, 250, 252), font=font)
        canvas.paste(image, ((index % 2) * (w + 6), (index // 2) * (h + 6)))
    notes = [
        "Previous, current and next frame, then the current one with temporal outliers in magenta. Look at the "
        "frames before naming a cause.",
    ]
    return _save(_footer(canvas, notes), "Peak outlier frame and neighbours", out_path)


def render_ghost(peak: dict[str, Any], out_path: Path) -> Path:
    """The frame with most trail-like pixels, and a copy with them painted."""
    marked = peak["rgb"].copy()
    marked[peak["mask"]] = (255, 0, 255)
    h, w = marked.shape[:2]
    canvas = Image.new("RGB", (w * 2 + 6, h), (255, 255, 255))
    canvas.paste(Image.fromarray(peak["rgb"]), (0, 0))
    canvas.paste(Image.fromarray(marked), (w + 6, 0))
    notes = [
        f"{peak['frame']}: in magenta, pixels that mix the old position of moving content with the uncovered "
        "background. A candidate only: motion blur, transparency and particles look the same.",
    ]
    return _save(_footer(canvas, notes), "Trail candidate", out_path)


# --- Side-by-side panel: the frame on the left, one map of it on the right ----------------------------
# Every scale is fixed for the whole clip, so a change of colour is a change in the picture.

PANEL_VIEWS = {
    "light_flow": ("Brilho em cores falsas", "azul = escuro, vermelho = claro. É brilho da imagem, não temperatura.", "brilho médio (0..255)"),
    "binary_entropy": ("Preto e branco", "branco = acima do corte, que é o mesmo no clipe inteiro.", "% de pixels claros"),
    "sharpness": ("Força local das bordas", "azul = fraca, vermelho = forte. Área lisa é fraca, não necessariamente borrada.", "força média (%)"),
    "keypoints": ("Pontos de interesse", "cantos achados pelo detector de Harris em cada quadro.", "pontos"),
    "heatmap": ("Densidade de detalhe", "cada célula pela quantidade de detalhe, em faixas fixas.", "% de pixels com detalhe"),
    "edges": ("Bordas", "linhas finas onde o brilho muda, com limiares fixos.", "% de pixels de borda"),
    "clipping": ("Estouro e preto esmagado", "azul = preto abaixo de 8, vermelho = branco a partir de 248.", "% esmagado | % estourado"),
}
_PANEL_BG = (15, 23, 42)


def panel_view(name: str, rgb: np.ndarray, *, cut: int, grid: tuple[int, int]) -> tuple[np.ndarray, list[float]]:
    """The map of one frame and the number or numbers it stands for."""
    cache = FeatureCache(rgb)
    if name == "light_flow":
        return _LIGHT_FLOW_LUT[cache.luma_u8], [float(cache.luma_u8.mean())]
    if name == "binary_entropy":
        bright = cache.luma_u8 > cut
        view = np.repeat((bright.view(np.uint8) * np.uint8(255))[..., None], 3, axis=2)
        return view, [float(bright.mean() * 100.0)]
    if name == "sharpness":
        view, score, _block = edge_strength_overlay(cache.luma_f32)
        return np.asarray(view), [float(score.mean() * 100.0)]
    if name == "keypoints":
        count, points = detect_interest_points(cache.luma_f32)
        base = Image.fromarray(np.repeat(cache.luma_u8[..., None], 3, axis=2))
        draw = ImageDraw.Draw(base)
        for x, y, _strength in points[:4000]:
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], outline=(34, 197, 94))
        return np.asarray(base), [float(count)]
    if name == "heatmap":
        _metrics, cells, _warnings = compute_spatial_grid(cache.tracker_mask, *grid, need_cells_matrix=True)
        colors = dict(TIERS)
        view = np.repeat(cache.luma_u8[..., None], 3, axis=2).astype(np.float32) * GRID_BASE_LEVEL
        keep = 1.0 - GRID_ALPHA / 255.0
        for row in cells:
            for cell in row:
                x0, y0, x1, y1 = cell["box"]
                view[y0:y1, x0:x1] = view[y0:y1, x0:x1] * keep + np.array(colors[cell["tier"]], dtype=np.float32) * (1.0 - keep)
                view[y0, x0:x1] = 255.0
                view[y0:y1, x0] = 255.0
        return view.astype(np.uint8), [float(cache.tracker_mask.mean() * 100.0)]
    if name == "edges":
        edges = detect_edges(cache.luma_f32)["edges"]
        view = np.repeat((edges.view(np.uint8) * np.uint8(255))[..., None], 3, axis=2)
        return view, [float(edges.mean() * 100.0)]
    luma = cache.luma_u8
    return clipping_colors(luma), [float((luma < CRUSHED_BELOW).mean() * 100.0), float((luma >= BLOWN_FROM).mean() * 100.0)]


REGION_COLORS = ((250, 204, 21), (244, 114, 182), (74, 222, 128), (56, 189, 248), (251, 146, 60), (248, 250, 252))
_GRAPH_HEIGHT = 130


class RegionGraph:
    """Mean brightness of fixed regions over the whole window, drawn once; each frame only moves the cursor.

    With a second window (``other``), each region has a solid line (window 1) and a dotted one (window 2).
    """

    def __init__(self, regions: list[dict], seconds: list[float], width: int, font, other: list[dict] | None = None,
                 title: str = "brilho médio de cada região (0..255), no trecho inteiro") -> None:
        self.regions, self.font, self.other = regions, font, other
        self.left, self.right, self.plot_top = 34, width - 8, 34
        self.bottom = self.plot_top + _GRAPH_HEIGHT
        self.image = Image.new("RGB", (width, self.bottom + 18), _PANEL_BG)
        draw = ImageDraw.Draw(self.image)
        draw.text((8, 2), title, fill=(203, 213, 225), font=font)
        x = 8
        for place, (region, color) in enumerate(zip(regions, REGION_COLORS)):
            label = f"{region['letter']} {region['name']}"
            if other is not None:
                one, two = ([v for v in side["values"] if v is not None] for side in (region, other[place]))
                if one and two:
                    label += f": {np.mean(one):.0f} e {np.mean(two):.0f}"
            draw.text((x, 17), label, fill=color, font=font)
            x += int(draw.textlength(label, font=font)) + 16
        for level in (0, 64, 128, 192, 255):
            y = self._y(level)
            draw.line((self.left, y, self.right, y), fill=(51, 65, 85))
            draw.text((6, y - 6), str(level), fill=(148, 163, 184), font=font)
        self.first, self.span = seconds[0], max(seconds[-1] - seconds[0], 1e-6)
        for region, color in zip(regions, REGION_COLORS):
            run: list[tuple[float, float]] = []
            for t, value in [*zip(seconds, region["values"]), (seconds[-1], None)]:
                if value is not None:
                    run.append((self._x(t), self._y(value)))
                    continue
                if len(run) > 1:
                    draw.line(run, fill=color, width=2)
                run = []
        for region, color in zip(other or [], REGION_COLORS):  # dashed: short strokes along the same curve
            xs = [self._x(t) for t, v in zip(seconds, region["values"]) if v is not None]
            ys = [self._y(v) for v in region["values"] if v is not None]
            for start in range(int(xs[0]), int(xs[-1]), 14) if len(xs) > 1 else ():
                points = np.arange(start, min(start + 8, xs[-1]) + 1)
                draw.line(list(zip(points.tolist(), np.interp(points, xs, ys).tolist())), fill=color, width=2)
        draw.text((self.left, self.bottom + 3), f"{seconds[0]:.1f} s", fill=(148, 163, 184), font=font)
        draw.text((self.right - 44, self.bottom + 3), f"{seconds[-1]:.1f} s", fill=(148, 163, 184), font=font)

    def _x(self, seconds: float) -> float:
        return self.left + (seconds - self.first) / self.span * (self.right - self.left)

    def _y(self, value: float) -> float:
        return self.bottom - value / 255.0 * _GRAPH_HEIGHT

    def at(self, seconds: float, index: int) -> Image.Image:
        image = self.image.copy()
        draw = ImageDraw.Draw(image)
        x = self._x(seconds)
        draw.line((x, self.plot_top, x, self.bottom), fill=(248, 250, 252))
        for region, color in zip([*self.regions, *(self.other or [])], [*REGION_COLORS[: len(self.regions)], *REGION_COLORS]):
            value = region["values"][index]
            if value is not None:
                draw.ellipse((x - 3, self._y(value) - 3, x + 3, self._y(value) + 3), fill=color)
        return image

    def outline(self, draw: ImageDraw.ImageDraw, index: int, top: int) -> None:
        """The regions that count at this frame, on the original picture."""
        for region, color in zip(self.regions, REGION_COLORS):
            if region["values"][index] is None:
                continue
            points = [(x, y + top) for x, y in region["points"]]
            draw.line([*points, points[0]], fill=color, width=2)
            x, y = points[0]
            draw.rectangle((x, y - 14, x + 11, y - 1), fill=_PANEL_BG)
            draw.text((x + 2, y - 14), region["letter"], fill=color, font=self.font)


class PanelCanvas:
    """Title, legend and labels drawn once; each frame only pastes the two pictures and writes its numbers."""

    def __init__(self, name: str, size: tuple[int, int], regions: list[dict] | None = None, seconds: list[float] | None = None) -> None:
        title, note, self.unit = PANEL_VIEWS[name]
        width, height = size
        self.gap, self.top = 8, 40
        total = width * 2 + self.gap
        self.font, self.small = load_font(14), load_font(11)
        lines = textwrap.wrap(note, max(20, (total - 16) // 7))
        legend_top = self.top + height + 23
        self.note_top = legend_top + (31 if name == "light_flow" else 18 if name in ("sharpness", "heatmap") else 1)
        full = self.note_top + 15 * len(lines) + 6
        self.graph = RegionGraph(regions, seconds, total, self.small) if regions else None
        self.graph_top = full
        if self.graph:
            full += self.graph.image.height
        self.size = (total + total % 2, full + full % 2)  # yuv420p needs even sides
        self.base = Image.new("RGB", self.size, _PANEL_BG)
        draw = ImageDraw.Draw(self.base)
        draw.text((8, 4), title, fill=(248, 250, 252), font=self.font)
        draw.text((8, 23), "original", fill=(148, 163, 184), font=self.small)
        draw.text((width + self.gap + 8, 23), "mapa", fill=(148, 163, 184), font=self.small)
        if name in ("light_flow", "sharpness"):
            ramp = _LIGHT_FLOW_LUT[np.linspace(0, 255, max(2, min(256, total - 150))).astype(np.uint8)]
            low, high = ("escuro 0", "255 claro") if name == "light_flow" else ("fraca", "forte")
            left = 16 + int(draw.textlength(low, font=self.small))
            draw.text((8, legend_top), low, fill=(203, 213, 225), font=self.small)
            self.base.paste(Image.fromarray(np.repeat(ramp[None], 11, axis=0)), (left, legend_top + 1))
            draw.text((left + ramp.shape[0] + 8, legend_top), high, fill=(203, 213, 225), font=self.small)
            if name == "light_flow":  # the colour is read as a number: mark where the quarters fall
                for value in (64, 128, 192):
                    x = left + round(value / 255 * (ramp.shape[0] - 1))
                    draw.line((x, legend_top + 1, x, legend_top + 11), fill=(248, 250, 252))
                    draw.text((x - 8, legend_top + 13), str(value), fill=(148, 163, 184), font=self.small)
        if name == "heatmap":
            x, step = 8, max(1, (total - 16) // len(TIERS))
            for label, color in TIERS:
                draw.rectangle((x, legend_top + 1, x + 10, legend_top + 11), fill=color)
                draw.text((x + 14, legend_top), label if step >= 90 else "", fill=(203, 213, 225), font=self.small)
                x += step
            if step < 90:
                draw.text((x + 4, legend_top), "verde = muito, branco = quase nada", fill=(203, 213, 225), font=self.small)
        for row, line in enumerate(lines):
            draw.text((8, self.note_top + 15 * row), line, fill=(203, 213, 225), font=self.small)
        self.caption_top = self.top + height + 5

    def frame(self, original: np.ndarray, view: np.ndarray, seconds: float, index: int, values: list[float]) -> Image.Image:
        image = self.base.copy()
        image.paste(Image.fromarray(original), (0, self.top))
        image.paste(Image.fromarray(view), (original.shape[1] + self.gap, self.top))
        shown = " | ".join(f"{value:.1f}" for value in values)
        if self.graph:
            image.paste(self.graph.at(seconds, index), (0, self.graph_top))
            self.graph.outline(ImageDraw.Draw(image), index, self.top)
        ImageDraw.Draw(image).text(
            (8, self.caption_top), f"t = {seconds:.2f} s  quadro {index}  {self.unit}: {shown}", fill=(248, 250, 252), font=self.small
        )
        return image


class CompareCanvas:
    """Two windows side by side: the frames on top, the same map of each below, one graph for both."""

    def __init__(self, name: str, size: tuple[int, int], labels: tuple[str, str], regions: list[dict] | None,
                 other: list[dict] | None, seconds: list[float]) -> None:
        title, note, self.unit = PANEL_VIEWS[name]
        width, height = size
        self.width, self.gap, self.top = width, 8, 40
        self.map_top = self.top + height + 6
        total = width * 2 + self.gap
        self.font, self.small = load_font(14), load_font(11)
        self.caption_top = self.map_top + height + 5
        legend_top = self.caption_top + 18
        lines = textwrap.wrap(note, max(20, (total - 16) // 7))
        note_top = legend_top + (31 if name == "light_flow" else 1)
        full = note_top + 15 * len(lines) + 6
        self.graph = (
            RegionGraph(regions, seconds, total, self.small, other,
                        "brilho médio por região (0..255): linha cheia = trecho 1, tracejada = trecho 2")
            if regions else None
        )
        self.graph_top = full
        if self.graph:
            full += self.graph.image.height
        self.size = (total + total % 2, full + full % 2)
        self.base = Image.new("RGB", self.size, _PANEL_BG)
        draw = ImageDraw.Draw(self.base)
        draw.text((8, 4), f"{title}: comparação", fill=(248, 250, 252), font=self.font)
        for side, label in enumerate(labels):
            draw.text((side * (width + self.gap) + 8, 23), label, fill=(148, 163, 184), font=self.small)
        if name == "light_flow":
            ramp = _LIGHT_FLOW_LUT[np.linspace(0, 255, max(2, min(256, total - 150))).astype(np.uint8)]
            left = 16 + int(draw.textlength("escuro 0", font=self.small))
            draw.text((8, legend_top), "escuro 0", fill=(203, 213, 225), font=self.small)
            self.base.paste(Image.fromarray(np.repeat(ramp[None], 11, axis=0)), (left, legend_top + 1))
            draw.text((left + ramp.shape[0] + 8, legend_top), "255 claro", fill=(203, 213, 225), font=self.small)
            for value in (64, 128, 192):
                x = left + round(value / 255 * (ramp.shape[0] - 1))
                draw.line((x, legend_top + 1, x, legend_top + 11), fill=(248, 250, 252))
                draw.text((x - 8, legend_top + 13), str(value), fill=(148, 163, 184), font=self.small)
        for row, line in enumerate(lines):
            draw.text((8, note_top + 15 * row), line, fill=(203, 213, 225), font=self.small)

    def frame(self, originals: tuple[np.ndarray, np.ndarray], views: tuple[np.ndarray, np.ndarray], seconds: float,
              index: int, values: tuple[list[float], list[float]]) -> Image.Image:
        image = self.base.copy()
        for side, (original, view) in enumerate(zip(originals, views)):
            x = side * (self.width + self.gap)
            image.paste(Image.fromarray(original), (x, self.top))
            image.paste(Image.fromarray(view), (x, self.map_top))
        if self.graph:
            image.paste(self.graph.at(seconds, index), (0, self.graph_top))
            draw = ImageDraw.Draw(image)
            self.graph.outline(draw, index, self.top)
            shifted = [{**r, "points": [(x + self.width + self.gap, y) for x, y in r["points"]]} for r in self.graph.other or []]
            keep, self.graph.regions = self.graph.regions, shifted
            self.graph.outline(draw, index, self.top)
            self.graph.regions = keep
        draw = ImageDraw.Draw(image)
        for side, numbers in enumerate(values):
            shown = " | ".join(f"{value:.1f}" for value in numbers)
            draw.text((side * (self.width + self.gap) + 8, self.caption_top), f"{self.unit}: {shown}",
                      fill=(248, 250, 252), font=self.small)
        return image


_SHEET_LIMIT = 48


def scan_sheet(thumbs: list[tuple[int, float, np.ndarray]], clock, title: str | None = None) -> Image.Image:
    """One small frame per still stretch, numbered as in the summary (the first 48)."""
    thumbs = thumbs[:_SHEET_LIMIT]
    height, width = thumbs[0][2].shape[:2]
    columns = min(4, len(thumbs))
    rows = (len(thumbs) + columns - 1) // columns
    # Without this line the sheet reads as a list of problems; a menu or a logo stands still and is in it.
    title = title or "Trechos com a imagem parada: onde olhar, sem defeito apontado"
    top = 22
    sheet = Image.new("RGB", (max(columns * (width + 8), int(ImageDraw.Draw(Image.new("RGB", (1, 1))).textlength(title)) + 8),
                              top + rows * (height + 22)), _PANEL_BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 5), title, fill=(226, 232, 240))
    for place, (number, start, rgb) in enumerate(thumbs):
        x, y = place % columns * (width + 8) + 4, top + place // columns * (height + 22)
        draw.text((x, y + 5), f"{number}.  {clock(start)}", fill=(226, 232, 240))
        sheet.paste(Image.fromarray(rgb), (x, y + 20))
    return sheet


def scan_timeline_svg(result: dict, clock) -> str:
    """Brightness along the whole video, with cuts, still stretches and dark or pulsing parts."""
    times, values = result["timeline"]["times_s"], result["timeline"]["mean_luma_0_255"]
    first, last = times[0], max(result["source"]["end_s"], times[0] + 1e-3)
    left, width, top, height = 46, 1140, 40, 160

    def x(t: float) -> float:
        return left + (t - first) / (last - first) * width

    def y(v: float) -> float:
        return top + height - v / 255.0 * height

    def block(a: float, b: float, top_y: float, tall: float, colour: str, opacity: str = "1") -> str:
        return (f'<rect x="{x(a):.1f}" y="{top_y}" width="{max(x(b) - x(a), 1.5):.1f}" height="{tall}" '
                f'fill="{colour}" fill-opacity="{opacity}"/>')

    def text(tx: float, ty: float, value: str, size: int = 12, colour: str = "#94a3b8", anchor: str = "start") -> str:
        return (f'<text x="{tx:.1f}" y="{ty}" font-family="sans-serif" font-size="{size}" fill="{colour}" '
                f'text-anchor="{anchor}">{value}</text>')

    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 290" width="1200" height="290">',
           '<rect width="1200" height="290" fill="#0f172a"/>',
           text(left, 24, "Brilho médio da imagem ao longo do vídeo (0 a 255)", 15, "#e2e8f0")]
    for level in (0, 64, 128, 192, 255):
        out.append(f'<line x1="{left}" y1="{y(level):.1f}" x2="{left + width}" y2="{y(level):.1f}" stroke="#334155"/>')
        out.append(text(left - 6, y(level) + 4, str(level), anchor="end"))
    out += [block(a, b, top, height, "#64748b", "0.35") for a, b in result["dark_s"]]
    out += [f'<line x1="{x(t):.1f}" y1="{top}" x2="{x(t):.1f}" y2="{top + height}" stroke="#f472b6" stroke-width="0.7" '
            'stroke-opacity="0.7"/>' for t in result["cuts_s"]]
    points = " ".join(f"{x(t):.1f},{y(v):.1f}" for t, v in zip(times, values))
    out.append(f'<polyline points="{points}" fill="none" stroke="#facc15" stroke-width="1.5"/>')
    for item in result["still_stretches"]:
        out.append(block(item["start_s"], item["end_s"], 208, 14, "#34d399"))
        if x(item["end_s"]) - x(item["start_s"]) >= 14:
            out.append(text((x(item["start_s"]) + x(item["end_s"])) / 2, 219, str(item["id"]), 11, "#0f172a", "middle"))
    out += [block(a, b, 226, 8, "#f87171") for a, b in result["pulsing_s"]]
    out += [block(t, t, 226, 8, "#f87171") for t in result["flashes_s"]]
    for k in range(7):
        t = first + (last - first) * k / 6
        out.append(text(x(t), 252, clock(t), anchor=("start", "middle", "end")[(k > 0) + (k == 6)]))
    out.append(text(left, 276, "verde: câmera parada (número da folha) · rosa: corte provável · cinza: tela escura · "
                                "vermelho: clarão ou brilho pulsando", 12, "#cbd5e1"))
    out.append("</svg>")
    return "\n".join(out)
