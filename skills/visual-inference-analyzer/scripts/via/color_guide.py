"""Turn a mood, a base color or a reference picture into light colors a shader can use.

The surroundings stay in neighbouring hues; a contrasting hue is kept for the focus. Both come from a study
of color pairs (Schloss & Palmer 2011): harmony rose with hue similarity, and contrast helped only the
figure. Emotional notes say whether a study or only a convention backs them. Nothing here was tested with
players, and no color "causes" a feeling: context, culture and story weigh as much.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from via.analyzers import harmony as hm
from via.art_direction import MOODS

Text = tuple[str, str]
ROLES = ("shadows", "midtones", "highlights", "accent")
_STEP = 30.0
_COOL_POLE, _WARM_POLE = 270.0, 85.0  # painters' habit: shadows drift to blue, lights to yellow

# hue: used only when nothing else gives one. shadow, light: a mood may set its own, else neighbours of the
# main hue. chroma: dark, middle, bright. Values are starting points, looked at on one shader test.
_MOODS: dict[str, dict[str, Any]] = {
    "somber": {"hue": 250.0, "shadow": 250.0, "light": None, "chroma": (0.020, 0.022, 0.030), "accent": 65.0},
    "cold": {"hue": 245.0, "shadow": 260.0, "light": None, "chroma": (0.035, 0.035, 0.030), "accent": 60.0},
    "tense": {"hue": 25.0, "shadow": None, "light": None, "chroma": (0.040, 0.055, 0.070), "accent": 195.0},
    "dramatic": {"hue": 265.0, "shadow": 275.0, "light": 60.0, "chroma": (0.045, 0.040, 0.075), "accent": 60.0},
    "dreamy": {"hue": 300.0, "shadow": 285.0, "light": None, "chroma": (0.035, 0.040, 0.040), "accent": 90.0},
    "melancholic": {"hue": 265.0, "shadow": 265.0, "light": 35.0, "chroma": (0.022, 0.025, 0.035), "accent": 60.0},
    "cozy": {"hue": 60.0, "shadow": None, "light": None, "chroma": (0.035, 0.050, 0.070), "accent": 240.0},
    "open": {"hue": 150.0, "shadow": None, "light": None, "chroma": (0.040, 0.060, 0.070), "accent": 60.0},
}
# (backing, Portuguese, English). "study" = measured with people; see references/color_guide.md.
_WHY: dict[str, tuple[tuple[str, str, str], ...]] = {
    "somber": (("study", "cor menos saturada foi ligada a menos agitação, e cor escura a menos prazer", "less saturated color went with lower arousal, and dark color with less pleasure"),
               ("study", "as palavras \"cinza\" e \"preto\" foram ligadas a tristeza em 30 países", "the words \"gray\" and \"black\" were linked to sadness across 30 nations")),
    "cold": (("study", "azul gerou menos agitação que vermelho", "blue raised arousal less than red"),
             ("convention", "azul como frio e isolamento é costume de pintura e cinema", "blue as cold and isolation is a habit of painting and film")),
    "tense": (("study", "vermelho e cor mais saturada geraram mais agitação", "red and more saturated color raised arousal more"),
              ("study", "a palavra \"vermelho\" foi ligada a raiva e também a amor: a cena decide", "the word \"red\" was linked to anger and also to love: the scene decides")),
    "dramatic": (("convention", "luz quente contra sombra fria é costume de pintura e cinema", "warm light against cool shadow is a habit of painting and film"),),
    "dreamy": (("convention", "violeta como sonho é costume; foi a cor em que os países mais discordaram", "violet as dream is a habit; it was the color nations disagreed on most"),),
    "melancholic": (("study", "a palavra \"cinza\" foi ligada a tristeza e decepção em 30 países", "the word \"gray\" was linked to sadness and disappointment across 30 nations"),
                    ("study", "cor menos saturada foi ligada a menos agitação", "less saturated color went with lower arousal")),
    "cozy": (("study", "as palavras \"laranja\" e \"amarelo\" foram ligadas a alegria em 30 países", "the words \"orange\" and \"yellow\" were linked to joy across 30 nations"),
             ("convention", "âmbar como abrigo é costume, ligado a fogo e lâmpada", "amber as shelter is a habit, tied to fire and lamps")),
    "open": (("study", "cor clara e saturada foi ligada a mais prazer", "bright, saturated color went with more pleasure"),),
}
_NAMES: tuple[tuple[float, Text], ...] = (
    (15, ("rosa", "pink")), (45, ("vermelho-coral", "coral red")), (75, ("laranja", "orange")), (110, ("amarelo", "yellow")),
    (135, ("verde-amarelado", "yellow green")), (165, ("verde", "green")), (210, ("verde-azulado", "teal")),
    (240, ("azul-claro", "sky blue")), (280, ("azul", "blue")), (320, ("violeta", "violet")), (345, ("magenta", "magenta")), (361, ("rosa", "pink")),
)


_GRAY = "the picture is almost gray: give --base-color, --mood or a reference"
_REASONS_PT = {_GRAY: "a imagem é quase cinza. Informe --base-color, --mood ou uma imagem de referência"}


def hue_name(hue: float, lang: str = "pt") -> str:
    return next(name[1 if lang == "en" else 0] for top, name in _NAMES if hue % 360.0 < top)


def _towards(hue: float, pole: float, step: float) -> float:
    gap = (pole - hue + 180.0) % 360.0 - 180.0
    return (hue + float(np.clip(gap, -step, step))) % 360.0


def _role(name: str, hue: float, chroma: float, lightness: float) -> dict[str, Any]:
    linear = hm.lch_to_linear(lightness, chroma, hue)
    luminance = max(float(linear @ hm.LUMA), 1e-6)
    encoded = (hm.to_encoded(linear) * 255).round().astype(int)
    return {
        "role": name, "hue": round(hue % 360.0, 1), "chroma": round(chroma, 4),
        "hex": "#" + "".join(f"{v:02x}" for v in encoded),
        "tint_linear": [round(float(v), 4) for v in linear / luminance],
    }


def build_plan(
    current: dict[str, Any] | None, reference: dict[str, Any] | None, *, mood: str | None, base: tuple[float, float] | None
) -> dict[str, Any]:
    """Colors for the dark, middle and bright areas plus an accent. Brightness is left to the caller."""
    levels = {"shadows": 0.25, "midtones": 0.45, "highlights": 0.72}
    if current:
        levels = {k: float(np.clip(v["lightness"], 0.12, 0.9)) for k, v in current["tones"].items()}
    if reference:
        source, roles = "reference", []
        main = reference["families"][0]["hue"] if reference["families"] else None
        for name in ("shadows", "midtones", "highlights"):
            tone = reference["tones"][name]
            roles.append(_role(name, tone["hue"] if tone["hue"] is not None else main or 0.0, tone["chroma"], levels[name]))
        others = [f for f in reference["families"][1:] if hm.hue_gap(f["hue"], main) > 60] if main is not None else []
        # A hue already given to shadow or light is a theme of the scene, not an accent.
        others = [f for f in others if all(hm.hue_gap(f["hue"], r["hue"]) > 40 for r in roles)]
        accent = others[0]["hue"] if others else None
        chroma = max(0.10, 1.5 * reference["chroma_mean"])
    else:
        rule = _MOODS[mood] if mood else {"hue": None, "shadow": None, "light": None, "chroma": (0.030, 0.035, 0.050), "accent": None}
        measured = current["families"][0]["hue"] if current and current["families"] else None
        if base is not None:
            source, hue = "base_color", base[0]
        elif measured is not None:
            source, hue = "image", measured  # the place already has a color: the mood works around it
        else:
            source, hue = "mood", rule["hue"]
        if hue is None:
            return {"status": "insufficient_data", "reason": _GRAY}
        shadow = rule["shadow"] if rule["shadow"] is not None else _towards(hue, _COOL_POLE, _STEP)
        light = rule["light"] if rule["light"] is not None else _towards(hue, _WARM_POLE, _STEP) if hm.hue_gap(hue, _WARM_POLE) <= 90 else hue
        hues = (shadow, hue, light)
        roles = [_role(n, h, c, levels[n]) for n, h, c in zip(("shadows", "midtones", "highlights"), hues, rule["chroma"])]
        accent = rule["accent"]
        if accent is None or hm.hue_gap(accent, hue) < 90:
            accent = (hue + 180.0) % 360.0
        chroma = 0.13
    if accent is not None:
        roles.append(_role("accent", accent, chroma, 0.75))
    return {"status": "ok", "source": source, "roles": roles}


DOMINANT_PCT = 55.0


def smooth_top(rgb: np.ndarray) -> np.ndarray:
    """Smooth area that hangs from the top edge, column by column: a sky, most of the time. VIA does not know what it is."""
    from PIL import Image

    height, width = rgb.shape[:2]
    small = np.asarray(Image.fromarray(rgb).resize((max(8, min(320, width)), max(8, round(height * min(320, width) / width))),
                                                   Image.Resampling.BOX), dtype=np.float32)
    down = np.abs(np.diff(small, axis=0, prepend=small[:1])).max(axis=2)
    side = np.abs(np.diff(small, axis=1, prepend=small[:, :1])).max(axis=2)
    open_sky = np.logical_and.accumulate(np.maximum(down, side) <= 6.0, axis=0)
    return np.asarray(Image.fromarray(open_sky.astype(np.uint8) * 255).resize((width, height), Image.Resampling.NEAREST)) > 0


def findings(current: dict[str, Any], reference: dict[str, Any] | None, *, sky_pct: float | None = None) -> list[dict[str, Any]]:
    """Color facts worth acting on, each with its figures."""
    rows: list[dict[str, Any]] = []
    if not reference and current["families"] and current["families"][0]["share_pct"] >= DOMINANT_PCT:
        rows.append({"id": "dominant", "hue": current["families"][0]["hue"], "yours_pct": current["families"][0]["share_pct"],
                     "smooth_top_pct": sky_pct})
    if reference:
        for family in reference["families"]:
            have = hm.family_share(current, family["hue"])
            if family["share_pct"] >= 15 and have < 0.35 * family["share_pct"]:
                rows.append({"id": "missing", "hue": family["hue"], "target_pct": family["share_pct"], "yours_pct": round(have, 1)})
        for family in current["families"]:
            want = hm.family_share(reference, family["hue"])
            if family["share_pct"] >= 40 and want < 0.6 * family["share_pct"]:
                rows.append({"id": "excess", "hue": family["hue"], "target_pct": round(want, 1), "yours_pct": family["share_pct"]})
        if not rows and current["families"] and reference["families"]:
            # The 30 degree windows overlap, so a turned hue can pass both tests above.
            mine, wanted_hue = current["families"][0]["hue"], reference["families"][0]["hue"]
            if hm.hue_gap(mine, wanted_hue) >= 15:
                rows.append({"id": "turned", "hue": mine, "target_hue": wanted_hue, "gap_deg": round(hm.hue_gap(mine, wanted_hue))})
    dark, bright = current["tones"]["shadows"], current["tones"]["highlights"]
    if current["families"] and dark["hue"] is not None and bright["hue"] is not None and hm.hue_gap(dark["hue"], bright["hue"]) < 20:
        wanted = True
        if reference:
            a, b = reference["tones"]["shadows"]["hue"], reference["tones"]["highlights"]["hue"]
            wanted = a is not None and b is not None and hm.hue_gap(a, b) >= 40
        if wanted:
            rows.append({"id": "same_tint", "shadow_hue": dark["hue"], "light_hue": bright["hue"]})
    if current["crushed_pct"] >= 5:
        rows.append({"id": "crushed", "yours_pct": current["crushed_pct"]})
    return rows


def preview(small: np.ndarray, valid: np.ndarray, plan: dict[str, Any], current: dict[str, Any]) -> np.ndarray:
    """The picture tinted as planned by dark, middle and bright area. Luminance and the accent are kept."""
    linear = hm.to_linear(small.astype(np.float64))
    lch = hm.linear_to_lch(linear)
    light, accent = lch[..., 0], hm.accent_mask(lch, valid, current["families"])
    # Fire, lamps and other emitters keep their color too: an ambient or sky tint does not reach them.
    source = np.clip((light - current["tones"]["highlights"]["lightness"] - 0.15) / 0.08, 0.0, 1.0)
    accent = np.maximum(accent, source)
    gain = np.zeros_like(linear)
    for role, weight in zip(plan["roles"], hm.tone_weights(light, valid)):
        mean = np.maximum(np.array(current["tones"][role["role"]]["mean_linear"]), 1e-5)
        change = np.array(role["tint_linear"]) / (mean / float(mean @ hm.LUMA))
        gain += weight[..., None] * np.log(np.clip(change, 0.25, 4.0))
    tinted = linear * np.exp(gain * (1.0 - accent[..., None]))
    before, after = linear @ hm.LUMA, tinted @ hm.LUMA
    tinted *= (before / np.maximum(after, 1e-9))[..., None]
    # A channel above 1 would clip and shift the hue: pull it towards gray of the same luminance.
    peak = tinted.max(axis=-1)
    mix = np.where(peak > 1.0, (1.0 - before) / np.maximum(peak - before, 1e-9), 1.0)
    return hm.to_encoded(before[..., None] + mix[..., None] * (tinted - before[..., None]))


_SCHEMES = {
    "gray": ("quase sem cor", "almost no color"), "one_family": ("uma família de cor só", "a single color family"),
    "analogous": ("cores análogas", "analogous colors"), "wide": ("duas famílias afastadas", "two distant families"),
    "opposed": ("duas famílias opostas", "two opposed families"),
}
_ROLE_WORDS: dict[str, tuple[Text, Text]] = {
    "shadows": (("Sombras", "Shadows"), ("luz ambiente, céu de cima, névoa na sombra", "ambient light, upper sky, haze in shadow")),
    "midtones": (("Tons médios", "Midtones"), ("névoa, horizonte, luz de preenchimento", "haze, horizon, fill light")),
    "highlights": (("Áreas claras", "Bright areas"), ("sol ou lua, brilho das nuvens", "sun or moon, cloud highlights")),
    "accent": (("Acento", "Accent"), ("só no foco: tocha, janela, magia, personagem", "focus only: torch, window, magic, character")),
}


def markdown(result: dict[str, Any], *, lang: str = "pt") -> str:
    i = 1 if lang == "en" else 0

    def t(pt: str, en: str) -> str:
        return en if i else pt

    plan, mood = result["plan"], result["declared_mood"]
    lines = [f"# {t('Guia de cores', 'Color guide')}", ""]
    if plan["status"] != "ok":
        return "\n".join(lines + [t("Não deu para montar: ", "Could not build it: ") + t(_REASONS_PT.get(plan["reason"], plan["reason"]), plan["reason"])]) + "\n"
    for key, title in (("current", t("Sua imagem", "Your picture")), ("reference", t("Referência", "Reference"))):
        data = result[key]
        if data:
            parts = ", ".join(f"{hue_name(f['hue'], lang)} {f['share_pct']:.0f}%" for f in data["families"]) or t("sem cor dominante", "no dominant color")
            lines.append(f"- **{title}**: {_SCHEMES[data['scheme']][i]} ({parts})")
    if result.get("distance_deg") is not None:
        lines.append(t(f"- **Distância de cor**: {result['distance_deg']:.0f}° até a referência (0° é igual; 180° é o oposto).",
                       f"- **Color distance**: {result['distance_deg']:.0f}° from the reference (0° is equal; 180° is opposite)."))
    if result["findings"]:
        lines += ["", f"## {t('O que ajustar', 'What to adjust')}", ""]
    for row in result["findings"]:
        if row["id"] == "missing":
            name = hue_name(row["hue"], lang)
            lines.append(t(f"- **Falta {name}**: {row['target_pct']:.0f}% da cor na referência, {row['yours_pct']:.0f}% na sua.",
                           f"- **{name.capitalize()} is missing**: {row['target_pct']:.0f}% of the color in the reference, {row['yours_pct']:.0f}% in yours."))
        elif row["id"] == "excess":
            name = hue_name(row["hue"], lang)
            lines.append(t(f"- **{name.capitalize()} demais**: {row['yours_pct']:.0f}% da cor na sua, {row['target_pct']:.0f}% na referência.",
                           f"- **Too much {name}**: {row['yours_pct']:.0f}% of the color in yours, {row['target_pct']:.0f}% in the reference."))
        elif row["id"] == "dominant":
            name, top = hue_name(row["hue"], lang), row["smooth_top_pct"] or 0.0
            lines.append(t(f"- **{name.capitalize()} já domina** ({row['yours_pct']:.0f}% da cor): não some mais dela. Ganhe contraste com a cor do acento no foco.",
                           f"- **{name.capitalize()} already dominates** ({row['yours_pct']:.0f}% of the color): add no more of it. Get contrast from the accent on the focus."))
            if top >= 10.0:
                lines.append(t(f"- **{top:.0f}% da tela é uma área lisa presa ao topo**, provavelmente céu, e pesa nessa conta. Rode de novo com `--ignore-sky` para ler só o cenário.",
                               f"- **{top:.0f}% of the frame is a smooth area joined to the top**, probably sky, and it weighs on this reading. Run again with `--ignore-sky` to read the scenery alone."))
        elif row["id"] == "turned":
            a, b = hue_name(row["hue"], lang), hue_name(row["target_hue"], lang)
            lines.append(t(f"- **Cor principal girada**: a sua é {a} ({row['hue']:.0f}°), a da referência é {b} ({row['target_hue']:.0f}°). Faltam {row['gap_deg']}°.",
                           f"- **Main color is turned**: yours is {a} ({row['hue']:.0f}°), the reference is {b} ({row['target_hue']:.0f}°). {row['gap_deg']}° to go."))
        elif row["id"] == "stray":
            name, where = hue_name(row["hue"], lang), "; ".join(f"x {p['x_pct']}% y {p['y_pct']}%" for p in row["places"])
            lines.append(t(f"- **Pontinhos de cor estranha à cena** ({name}, {row['area_pct']:.2f}% da imagem): olhe em {where}. Pode ser proposital (fogo, item, vidro) ou efeito sem tratamento de cor.",
                           f"- **Small spots of a foreign color** ({name}, {row['area_pct']:.2f}% of the picture): look at {where}. They may be meant (fire, item, glass) or an effect that skips the grading."))
        elif row["id"] == "same_tint":
            lines.append(t(f"- **Sombra e luz têm a mesma cor** ({hue_name(row['light_hue'], lang)}): a cena vira um filtro só. Dê à sombra a cor da tabela.",
                           f"- **Shadow and light share one color** ({hue_name(row['light_hue'], lang)}): the scene reads as one filter. Give the shadow its color from the table."))
        else:
            lines.append(t(f"- **{row['yours_pct']:.0f}% da imagem está quase preta**: cor não aparece ali. Suba a sombra primeiro, em outro passo.",
                           f"- **{row['yours_pct']:.0f}% of the picture is nearly black**: color cannot show there. Lift the shadows first, as a separate step."))
    if any(row["id"] in ("missing", "excess") for row in result["findings"]):
        lines += ["", t("As porcentagens desta lista contam até 30° para cada lado de uma cor. Cores vizinhas se sobrepõem: não some.",
                        "The shares in this list count up to 30° on each side of a color. Neighbouring colors overlap: do not add them.")]
    lines += ["", f"## {t('Cores para usar', 'Colors to use')}", "",
              f"| {t('Onde', 'Where')} | {t('Cor', 'Color')} | Hex | {t('Valor para o shader (linear, brilho 1)', 'Shader value (linear, luminance 1)')} | {t('Aplicar em', 'Apply to')} |", "|---|---|---|---|---|"]
    for role in plan["roles"]:
        title, place = _ROLE_WORDS[role["role"]]
        value = ", ".join(f"{v:.3f}" for v in role["tint_linear"])
        lines.append(f"| {title[i]} | {hue_name(role['hue'], lang)} | `{role['hex']}` | `vec3({value})` | {place[i]} |")
    if len(plan["roles"]) == 3:
        lines += ["", t("Sem acento extra: na referência o contraste já está entre as áreas acima, ou não há cor oposta.",
                        "No extra accent: in the reference the contrast already lies between the areas above, or there is no opposed color.")]
    lines += ["", t("Troque só a cor e mantenha o brilho que a luz já tem:", "Change only the color and keep the brightness the light already has:"), "",
              "```", t("nova = valor_da_tabela * dot(cor_antiga, vec3(0.2126, 0.7152, 0.0722))", "new = table_value * dot(old_color, vec3(0.2126, 0.7152, 0.0722))"), "```", ""]
    if len(plan["roles"]) > 3:
        lines += [t("Use o acento em até 10% da tela. O limite é costume de composição, não medida.", "Keep the accent under 10% of the screen. That limit is a composition habit, not a measurement."), ""]
    if mood:
        lines += [f"## {t('Por que combina com', 'Why it suits')} \"{MOODS[mood][i]}\"", ""]
        words = {"study": t("estudo", "study"), "convention": t("costume", "habit")}
        lines += [f"- ({words[kind]}) {(pt, en)[i]}." for kind, pt, en in _WHY[mood]]
        if plan["source"] == "reference":
            lines.append(t("- As cores acima vieram da referência, não do clima.", "- The colors above came from the reference, not from the mood."))
        lines.append("")
    lines += [f"## {t('Como conferir', 'How to check')}", "",
              t("1. Mude uma luz por vez e recapture a mesma câmera.", "1. Change one light at a time and capture the same camera again."),
              t("2. Rode de novo: a cor que faltava deve subir e a área quase preta não pode crescer.", "2. Run again: the missing color should rise and the nearly black area must not grow."),
              t("3. Teste em dia, noite, chuva e caverna. Uma cor boa numa cena pode estragar outra.", "3. Test day, night, rain and cave. A color that works in one scene can ruin another."), "",
              t("Cor não garante emoção: cultura, história e contexto pesam. Os estudos usaram cores isoladas ou nomes de cores, não jogos.",
                "Color does not guarantee an emotion: culture, story and context weigh in. The studies used isolated colors or color names, not games.")]
    return "\n".join(lines) + "\n"
