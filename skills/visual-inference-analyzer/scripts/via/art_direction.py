"""Read a measured look as art direction, and turn it into options a developer can pick from.

Three kinds of statement are kept apart in every entry:

* ``difference``: B (a version the caller likes) moved this figure, so the option copies that move;
* ``measured``: a figure of this frame falls outside what 14 captures of released games showed;
* ``option``: a creative idea. Nothing measured says it is needed, or that the game lacks it already.

Traits and moods are rules set on those same 14 captures and read by one AI model, not by people. The
studio's intention is never measured: it enters only as the mood the caller declares.
"""

from __future__ import annotations

from typing import Any, Callable

from via.core import ValidationError

# Lowest and highest value over 14 captures of released games, HUD left out. Orientation, not a target.
RANGES = {
    "black_floor": (0.041, 0.301), "light_range_stops": (1.0, 3.47), "accent_pct": (0.05, 10.0),
    "plain_tiles_pct": (0.0, 50.4), "contrast_fine": (0.028, 0.083), "chroma_mean": (2.1, 33.4),
}
MIN_CHANGE_E76 = 2.5  # two compressed video frames of the same version already differed by 1.4 to 1.8

MOODS = {
    "somber": ("sombrio", "somber"), "cold": ("frio e isolado", "cold and lonely"),
    "tense": ("tenso", "tense"), "dramatic": ("dramático", "dramatic"),
    "dreamy": ("onírico, enevoado", "dreamy, hazy"), "melancholic": ("melancólico", "melancholic"),
    "cozy": ("acolhedor", "cozy"), "open": ("aberto e vivo", "open and lively"),
}
_ALIASES = {
    "sombrio": "somber", "frio": "cold", "tenso": "tense", "dramatico": "dramatic", "dramático": "dramatic",
    "onirico": "dreamy", "onírico": "dreamy", "melancolico": "melancholic", "melancólico": "melancholic",
    "acolhedor": "cozy", "aberto": "open",
}
# trait -> values a mood usually shows; the first one is essential. A convention of picture making, not a law.
_MOOD_TRAITS: dict[str, dict[str, tuple[str, ...]]] = {
    "somber": {"key": ("low",), "saturation": ("muted",), "temperature": ("neutral", "warm")},
    "cold": {"temperature": ("cool",), "key": ("low",), "saturation": ("muted", "medium")},
    "tense": {"light": ("hard",), "key": ("low",), "saturation": ("muted", "medium")},
    "dramatic": {"light": ("hard",), "temperature": ("split",), "key": ("mid", "low")},
    "dreamy": {"blacks": ("lifted",), "light": ("soft", "medium"), "key": ("mid", "high")},
    "melancholic": {"blacks": ("lifted",), "saturation": ("muted", "medium"), "key": ("mid",)},
    "cozy": {"temperature": ("warm",), "light": ("soft", "medium"), "saturation": ("medium",)},
    "open": {"key": ("mid", "high"), "saturation": ("medium", "vivid"), "light": ("soft", "medium"), "blacks": ("normal", "lifted")},
}
_TRAIT_WORDS = {
    ("key", "low"): ("imagem escura", "dark picture"), ("key", "mid"): ("brilho médio", "medium brightness"),
    ("key", "high"): ("imagem clara", "bright picture"),
    ("temperature", "cool"): ("cor fria", "cool color"), ("temperature", "warm"): ("cor quente", "warm color"),
    ("temperature", "green"): ("domínio de verde", "mostly green"), ("temperature", "neutral"): ("cor neutra", "neutral color"),
    ("temperature", "split"): ("quente e frio em contraste", "warm against cool"),
    ("light", "soft"): ("luz uniforme", "even light"), ("light", "medium"): ("contraste de luz médio", "medium light contrast"),
    ("light", "hard"): ("claro e escuro bem separados", "strong light and dark areas"),
    ("saturation", "muted"): ("cor apagada", "muted color"), ("saturation", "medium"): ("cor moderada", "moderate color"),
    ("saturation", "vivid"): ("cor viva", "vivid color"),
    ("blacks", "deep"): ("pretos fechados", "deep blacks"), ("blacks", "normal"): ("pretos normais", "ordinary blacks"),
    ("blacks", "lifted"): ("pretos levantados, como névoa", "lifted blacks, like haze"),
}
_ZONE_WORDS = {
    "top": ("em cima", "top"), "middle": ("no meio", "middle"), "bottom": ("embaixo", "bottom"),
    "left": ("à esquerda", "left"), "centre": ("no centro", "centre"), "right": ("à direita", "right"),
}


def parse_mood(text: str) -> str:
    name = text.strip().lower()
    name = _ALIASES.get(name, name)
    if name not in MOODS:
        raise ValidationError("bad_mood", f"--mood must be one of: {', '.join(MOODS)} (or sombrio, frio, tenso, dramatico, onirico, melancolico, acolhedor, aberto).")
    return name


def traits(look: dict[str, Any]) -> dict[str, str]:
    """Name each figure by the band it falls in."""
    import math

    chroma = math.hypot(look["tint_a"], look["warmth_b"])
    hue = math.degrees(math.atan2(look["warmth_b"], look["tint_a"])) % 360
    if look["warm_area_pct"] >= 10 and look["cool_area_pct"] >= 10 and min(look["warm_area_pct"], look["cool_area_pct"]) >= 0.4 * max(look["warm_area_pct"], look["cool_area_pct"]):
        temperature = "split"
    elif chroma < 1.5:
        temperature = "neutral"
    else:
        temperature = "warm" if hue < 105 or hue >= 330 else "green" if hue < 170 else "cool" if hue < 300 else "neutral"
    return {
        "key": "low" if look["key"] < 0.2 else "high" if look["key"] > 0.6 else "mid",
        "temperature": temperature,
        "light": "soft" if look["light_range_stops"] < 1.7 else "hard" if look["light_range_stops"] > 3.0 else "medium",
        "saturation": "muted" if look["chroma_mean"] < 5 else "vivid" if look["chroma_mean"] > 28 else "medium",
        "blacks": "deep" if look["black_floor"] < 0.04 else "lifted" if look["black_floor"] > 0.15 else "normal",
    }


def mood_cues(found: dict[str, str]) -> list[dict[str, Any]]:
    """Moods whose usual traits are mostly present, best match first. Hypotheses only."""
    rows = []
    for mood, wanted in _MOOD_TRAITS.items():
        hits = [k for k, values in wanted.items() if found[k] in values]
        if next(iter(wanted)) in hits and len(hits) >= 2 and len(hits) / len(wanted) >= 0.66:
            rows.append({"mood": mood, "matched": hits, "missing": [k for k in wanted if k not in hits], "share": round(len(hits) / len(wanted), 2)})
    return sorted(rows, key=lambda r: (-r["share"], -len(r["matched"])))[:3]


def zone_name(zone: str, lang: str) -> str:
    row, col = zone.split("_")
    index = 0 if lang != "en" else 1
    return f"{_ZONE_WORDS[row][index]}, {_ZONE_WORDS[col][index]}" if index == 0 else f"{row} {col}"


Text = tuple[str, str]
Trigger = Callable[[dict[str, Any]], "tuple[str, Text, list[str]] | None"]
CATALOG: list[dict[str, Any]] = []


def _entry(ident: str, kind: str, title: Text, how: Text, expect: Text, check: Text, risk: Text) -> Callable[[Trigger], Trigger]:
    def register(trigger: Trigger) -> Trigger:
        CATALOG.append({"id": ident, "kind": kind, "title": title, "how": how, "expect": expect, "check": check, "risk": risk, "trigger": trigger})
        return trigger
    return register


def _change(c: dict[str, Any]) -> dict[str, Any] | None:
    return c["change"]


@_entry(
    "LIGHT-HIGHLIGHTS", "light", ("Segurar as áreas claras", "Hold back the bright areas"),
    ("Baixe a intensidade da luz que atinge só as superfícies claras, ou use uma curva que comprima apenas os tons altos. Não abaixe a exposição geral.",
     "Lower the light that hits only the bright surfaces, or use a curve that compresses just the high tones. Leave overall exposure alone."),
    ("Neve, pedra clara e metal mostram textura em vez de uma mancha; as sombras ficam onde estavam.",
     "Snow, pale stone and metal show texture instead of a patch; shadows stay where they were."),
    ("a distância entre claro e escuro diminui (look.light_range_stops) e os pretos quase não mudam (look.black_floor)", "the distance between light and dark shrinks (look.light_range_stops) and blacks barely move (look.black_floor)"),
    ("Demais, a cena perde o ponto de luz que guia o olhar.", "Too much and the scene loses the light that leads the eye."),
)
def _highlights(c: dict[str, Any]) -> Any:
    change = _change(c)
    if change and change["tones"]["highlights"]["lightness"] <= -3:
        high, low = change["tones"]["highlights"]["lightness"], change["tones"]["shadows"]["lightness"]
        return "difference", (f"em B o terço mais claro mudou {high:+.1f} L* e o mais escuro {low:+.1f}",
                              f"in B the brightest third moved {high:+.1f} L* and the darkest {low:+.1f}"), ["look_change.highlights_lightness", "look_change.shadows_lightness"]
    value = c["look"]["light_range_stops"]
    if not change and value > RANGES["light_range_stops"][1]:
        return "measured", (f"as áreas claras e escuras estão a {value:.1f} stops; nas 14 capturas de referência o máximo foi {RANGES['light_range_stops'][1]:.1f}",
                            f"bright and dark areas are {value:.1f} stops apart; the 14 reference captures reached {RANGES['light_range_stops'][1]:.1f}"), ["look.light_range_stops"]
    return None


@_entry(
    "LIGHT-GROUNDING", "light", ("Sombra de contato", "Contact shadow"),
    ("Escureça onde objeto e chão se encontram: sombra de contato, oclusão ambiente mais forte de perto ou um decalque suave sob os pés.",
     "Darken where object and ground meet: contact shadows, stronger close-range ambient occlusion, or a soft decal under the feet."),
    ("O personagem parece pesar no chão. Ao andar, a sombra acompanha o pé e clareia quando ele levanta.",
     "The character seems to have weight. While walking, the shadow follows the foot and fades when it lifts."),
    ("compare antes e depois: a área do chão escurece mais que a média (look_change.zone_*)", "compare before and after: the ground darkens more than the average (look_change.zone_*)"),
    ("Um contorno escuro em volta de tudo é sinal de oclusão exagerada.", "A dark outline around everything means the occlusion is overdone."),
)
def _grounding(c: dict[str, Any]) -> Any:
    change = _change(c)
    if not change:
        return "option", ("uma imagem só não diz se já existe sombra de contato; olhe os pés e a base dos objetos",
                          "one picture does not say whether contact shadows exist; look at feet and object bases"), []
    zones = {k: v for k, v in change["zone_stops"].items() if v is not None}
    if not zones:
        return None
    mean = sum(zones.values()) / len(zones)
    name = min(zones, key=zones.get)
    if name.startswith("bottom") and zones[name] - mean <= -0.15:
        return "difference", (f"a área {zone_name(name, 'pt')} escureceu {zones[name]:+.2f} stop, contra {mean:+.2f} na média; aumento de sombra no chão é uma explicação possível",
                              f"the {zone_name(name, 'en')} area moved {zones[name]:+.2f} stop against {mean:+.2f} on average; more shadow on the ground is one possible cause"), [f"look_change.zone_{name}"]
    return None


@_entry(
    "LIGHT-BOUNCE", "light", ("Luz de rebatimento", "Bounce light"),
    ("Ponha uma luz fraca vindo da superfície iluminada mais próxima, com a cor dela (chão quente devolve luz quente), sem brilho especular e sem sombra. Com GI ou probes, confira se elas alcançam essa área.",
     "Add a weak light coming from the nearest lit surface, in its color (a warm floor returns warm light), with no specular and no shadow. With GI or probes, check that they reach this area."),
    ("O lado escuro do personagem ganha forma e um pouco da cor do ambiente. A cena continua escura.",
     "The dark side of the character gains shape and a little of the surrounding color. The scene stays dark."),
    ("os pretos sobem pouco (look.black_floor) e o brilho geral quase não muda (look.key)", "blacks rise slightly (look.black_floor) and overall brightness barely moves (look.key)"),
    ("Forte demais, some a sombra e a imagem fica lavada.", "Too strong and the shadows go, leaving a washed-out picture."),
)
def _bounce(c: dict[str, Any]) -> Any:
    change, look = _change(c), c["look"]
    if change and change["tones"]["shadows"]["blue_yellow"] >= 0.8 and look["warmth_b"] < 3 and change["tones"]["shadows"]["lightness"] > -2:
        moved = change["tones"]["shadows"]
        return "difference", (f"em B as sombras ficaram mais quentes ({moved['blue_yellow']:+.1f} no eixo azul-amarelo) e quase no mesmo brilho ({moved['lightness']:+.1f} L*)",
                              f"in B the shadows turned warmer ({moved['blue_yellow']:+.1f} on blue-yellow) at nearly the same brightness ({moved['lightness']:+.1f} L*)"), ["look_change.shadows_blue_yellow", "look_change.shadows_lightness"]
    if look["black_floor"] < RANGES["black_floor"][0]:
        return "measured", (f"os 5% mais escuros estão em {look['black_floor']:.3f}; nas 14 capturas de referência o mínimo foi {RANGES['black_floor'][0]:.3f}",
                            f"the darkest 5% sit at {look['black_floor']:.3f}; the lowest of the 14 reference captures was {RANGES['black_floor'][0]:.3f}"), ["look.black_floor"]
    return None


@_entry(
    "LIGHT-TEMPERATURE", "light", ("Cor da luz nas áreas claras", "Light color in the bright areas"),
    ("Ajuste a cor da luz principal, ou corrija só os tons altos. Decida se ela deve se aproximar da cor das sombras (cena unida) ou se afastar (cena com contraste de cor).",
     "Adjust the key light color, or grade only the high tones. Decide whether it should move closer to the shadow color (a unified scene) or away from it (a scene with color contrast)."),
    ("Dá para sentir de onde vem a luz mesmo sem ver a fonte.", "You can feel where the light comes from without seeing its source."),
    ("a cor das áreas claras vai para o lado escolhido em relação às sombras (look.tone_split_b)", "the bright areas move to the chosen side relative to the shadows (look.tone_split_b)"),
    ("Dois tons fortes viram efeito de filtro.", "Two strong tints look like a filter."),
)
def _temperature(c: dict[str, Any]) -> Any:
    change, look = _change(c), c["look"]
    if change:
        value = change["tones"]["highlights"]["blue_yellow"]
        if abs(value) >= 1.5:
            word = ("mais quentes", "warmer") if value > 0 else ("mais frias", "cooler")
            return "difference", (f"em B as áreas claras ficaram {word[0]} ({value:+.1f} no eixo azul-amarelo)", f"in B the bright areas turned {word[1]} ({value:+.1f} on blue-yellow)"), ["look_change.highlights_blue_yellow"]
        return None
    if abs(look["tone_split_b"]) < 1.0 and c["mood"] not in ("somber",):
        return "option", (f"claros e escuros têm quase a mesma cor (diferença {look['tone_split_b']:+.1f}); pode ser escolha de estilo",
                          f"light and dark areas share almost one color (difference {look['tone_split_b']:+.1f}); it may be a style choice"), ["look.tone_split_b"]
    return None


@_entry(
    "LIGHT-POOLS", "light", ("Criar ilhas de luz", "Create pools of light"),
    ("Baixe a luz ambiente e acenda poucos pontos motivados (janela, tocha, poste) onde o jogador deve ir.",
     "Lower the ambient light and place a few motivated sources (window, torch, lamp) where the player should go."),
    ("O caminho aparece pela luz, sem seta na tela.", "The path reads through light, with no arrow on screen."),
    ("a distância entre claro e escuro aumenta (look.light_range_stops)", "the distance between light and dark grows (look.light_range_stops)"),
    ("Pode esconder inimigo ou obstáculo: teste jogando.", "It can hide an enemy or obstacle: test it in play."),
)
def _pools(c: dict[str, Any]) -> Any:
    value = c["look"]["light_range_stops"]
    if _change(c) is None and value < 1.7 and c["mood"] not in ("dreamy", "melancholic"):
        basis = "measured" if value < RANGES["light_range_stops"][0] or c["mood"] in ("dramatic", "tense") else "option"
        return basis, (f"a luz é uniforme ({value:.1f} stop entre áreas claras e escuras)", f"the light is even ({value:.1f} stops between bright and dark areas)"), ["look.light_range_stops"]
    return None


@_entry(
    "LIGHT-RIM", "light", ("Luz de recorte no personagem", "Rim light on the character"),
    ("Luz fina vinda de trás e de lado, só no personagem, com a cor de uma fonte da cena. Alternativa: clarear ou escurecer o fundo atrás dele.",
     "A thin light from behind and to the side, on the character only, in the color of a source in the scene. Or lighten or darken what is behind."),
    ("A silhueta se lê num relance, inclusive em movimento.", "The silhouette reads at a glance, also in motion."),
    ("com --subject, a diferença de brilho para o entorno aumenta (subject.luma_delta)", "with --subject, the brightness difference to the surroundings grows (subject.luma_delta)"),
    ("Contorno igual em todo o corpo parece recortado e colado.", "An even outline all round looks cut out and pasted."),
)
def _rim(c: dict[str, Any]) -> Any:
    subject = c["subject"]
    if subject and subject.get("measurable"):
        if abs(subject["luma_delta"]) < 0.08 and subject["color_delta_e76"] < 10:
            return "measured", (f"o personagem indicado quase se mistura ao entorno (brilho {subject['luma_delta']:+.3f}, cor {subject['color_delta_e76']:.1f})",
                                f"the declared subject nearly merges with its surroundings (brightness {subject['luma_delta']:+.3f}, color {subject['color_delta_e76']:.1f})"), ["subject.luma_delta", "subject.color_delta_e76"]
        return None
    return None


@_entry(
    "MATERIAL-RESPONSE", "material", ("Dar resposta de luz ao material", "Give materials a light response"),
    ("Varie a rugosidade na textura (gasto, oleoso, úmido) e revise a normal; metal reflete mais nas quinas gastas. Mude o material antes de aumentar nitidez.",
     "Vary roughness in the texture (worn, oily, damp) and review the normal map; metal reflects more on worn edges. Change the material before raising sharpness."),
    ("Ao girar a câmera, o brilho corre pela superfície e muda de forma, em vez de ficar parado.",
     "As the camera turns, the highlight travels over the surface and changes shape instead of staying put."),
    ("o contraste nas superfícies sobe (look.contrast_medium) sem alerta de halo novo", "contrast on surfaces rises (look.contrast_medium) with no new halo alert"),
    ("Brilho em tudo parece plástico molhado.", "Shine everywhere looks like wet plastic."),
)
def _material(c: dict[str, Any]) -> Any:
    change, look = _change(c), c["look"]
    if change:
        value = change["contrast_ratio"]["medium"]
        if value >= 1.08:
            return "difference", (f"em B o contraste dentro das superfícies é {value:.2f}× o de A; luz, sombra e textura podem causar isso",
                                  f"in B contrast within surfaces is {value:.2f}× that of A; light, shadow and texture can all cause it"), ["look_change.contrast_medium_ratio"]
        return None
    if look["accent_pct"] < 0.3:
        return "option", (f"há poucos pontos de brilho ({look['accent_pct']:.2f}% da imagem)", f"there are few bright accents ({look['accent_pct']:.2f}% of the picture)"), ["look.accent_pct"]
    return None


@_entry(
    "MATERIAL-TEXTURE", "material", ("Textura em áreas lisas", "Texture in plain areas"),
    ("Acrescente variação grande antes da miúda: manchas, desgaste, sujeira perto do chão. Detalhe fino só onde a câmera chega perto.",
     "Add large variation before small: stains, wear, dirt near the ground. Fine detail only where the camera gets close."),
    ("Chão e parede deixam de parecer uma cor só, sem competir com o personagem.", "Floor and wall stop reading as one color, without competing with the character."),
    ("a parte lisa da imagem diminui (look.plain_tiles_pct)", "the plain part of the picture shrinks (look.plain_tiles_pct)"),
    ("Céu, água, névoa e arte estilizada são lisos de propósito.", "Sky, water, fog and stylised art are plain on purpose."),
)
def _texture(c: dict[str, Any]) -> Any:
    value = c["look"]["plain_tiles_pct"]
    if value is not None and value >= 25:
        return "option", (f"{value:.0f}% da imagem quase não tem variação; veja se é céu, água ou névoa antes de mexer",
                          f"{value:.0f}% of the picture has almost no variation; check whether it is sky, water or fog first"), ["look.plain_tiles_pct"]
    return None


@_entry(
    "MATERIAL-WET", "material", ("Umidade", "Wetness"),
    ("Escureça a cor base e baixe a rugosidade só em poças, juntas e bordas, seguindo o relevo.",
     "Darken the base color and lower roughness only in puddles, joints and edges, following the relief."),
    ("O chão devolve as luzes da cena em reflexos quebrados que se mexem com a câmera.", "The ground returns the lights of the scene in broken reflections that move with the camera."),
    ("surgem mais pontos de brilho (look.accent_pct); veja se estão no chão", "more bright accents appear (look.accent_pct); check that they are on the ground"),
    ("Só cabe se o lugar for úmido na história.", "It only fits if the place is damp in the story."),
)
def _wet(c: dict[str, Any]) -> Any:
    if c["mood"] in ("cold", "tense", "somber") and c["traits"]["key"] == "low":
        return "option", ("combina com o clima indicado e com uma cena escura", "it suits the declared mood and a dark scene"), []
    return None


@_entry(
    "MOTION-FLICKER", "animation", ("Oscilação da luz do fogo", "Fire light flicker"),
    ("Varie intensidade e posição da luz com ruído suave, poucas vezes por segundo, junto com a chama. A sombra se mexe pouco.",
     "Vary the light's intensity and position with smooth noise, a few times a second, in step with the flame. Shadows move slightly."),
    ("As áreas quentes respiram e o brilho no metal acompanha a chama.", "Warm areas breathe and highlights on metal follow the flame."),
    ("grave um vídeo com câmera parada e veja o ritmo de luminância", "record a video with a still camera and read the luminance rhythm"),
    ("Evite piscar forte ou rápido: incomoda e pode ser perigoso para quem tem epilepsia fotossensível.",
     "Avoid strong or fast flashing: it is unpleasant and can be dangerous for people with photosensitive epilepsy."),
)
def _flicker(c: dict[str, Any]) -> Any:
    value = c["look"]["warm_pool_pct"]
    if value >= 0.5 and c["traits"]["key"] == "low":
        return "option", (f"há uma área clara e quente numa cena escura ({value:.1f}% da imagem), que pode ser fogo; um quadro parado não mostra se ela já oscila",
                          f"there is a bright warm area in a dark scene ({value:.1f}% of the picture) that may be fire; a still does not show whether it already flickers"), ["look.warm_pool_pct"]
    return None


@_entry(
    "MOTION-AIR", "animation", ("Vida no ar", "Life in the air"),
    ("Poucas partículas lentas e iluminadas pela cena: brasa, poeira, neve, pólen. Mais perto da luz, quase nada diante do rosto.",
     "A few slow particles lit by the scene: embers, dust, snow, pollen. More near the light, almost none over the face."),
    ("O feixe de luz ganha volume e a cena não parece congelada quando o jogador para.", "The light beam gains volume and the scene does not look frozen when the player stops."),
    ("confira em vídeo; em imagem parada, compare a legibilidade do personagem", "check in video; in a still, compare how well the character reads"),
    ("Com upscaling temporal, partícula rápida pode deixar rastro.", "With temporal upscaling, fast particles can leave trails."),
)
def _air(c: dict[str, Any]) -> Any:
    if c["mood"] in ("somber", "cold", "dreamy", "melancholic", "cozy"):
        return "option", ("reforça o clima indicado; a imagem não mostra se já existe", "it supports the declared mood; the picture does not show whether it exists already"), []
    return None


@_entry(
    "MOTION-SECONDARY", "animation", ("Movimento secundário", "Secondary motion"),
    ("Pano, cabelo, folhagem e correntes reagem com um pequeno atraso ao corpo e ao vento, todos com a mesma direção de vento.",
     "Cloth, hair, foliage and chains react to body and wind with a small delay, all sharing one wind direction."),
    ("Ao parar de andar, a capa ainda assenta por um instante.", "When the character stops, the cape settles a moment later."),
    ("confira em vídeo, olhando paradas e viradas", "check in video, watching stops and turns"),
    ("Tudo balançando igual denuncia o efeito.", "Everything swaying alike gives the effect away."),
)
def _secondary(c: dict[str, Any]) -> Any:
    return "option", ("uma imagem parada não mostra movimento; vale só se ainda não existir", "a still shows no motion; only useful if it is missing"), []


@_entry(
    "COMP-DEPTH", "composition", ("Profundidade por névoa", "Depth through haze"),
    ("Névoa leve por distância, com a cor do céu ou da luz, separando frente, meio e fundo.",
     "Light distance haze in the color of the sky or light, separating foreground, middle and background."),
    ("O fundo recua e o personagem fica como a parte de maior contraste.", "The background recedes and the character keeps the strongest contrast."),
    ("os pretos sobem (look.black_floor) e o personagem não perde contraste", "blacks rise (look.black_floor) and the character keeps its contrast"),
    ("Névoa igual em tudo só apaga a imagem.", "Even haze over everything just fades the picture."),
)
def _depth(c: dict[str, Any]) -> Any:
    if c["mood"] in ("dreamy", "melancholic", "cold") and c["traits"]["blacks"] != "lifted" and not _change(c):
        return "option", ("o clima indicado costuma usar pretos levantados, e aqui eles não estão", "the declared mood often uses lifted blacks, which are absent here"), ["look.black_floor"]
    return None


@_entry(
    "COMP-FOCUS", "composition", ("Um ponto de atenção principal", "One main point of attention"),
    ("Baixe contraste, brilho ou cor dos pontos que competem e deixe o maior contraste onde a ação acontece.",
     "Lower contrast, brightness or color of the competing spots and keep the strongest contrast where the action is."),
    ("O olhar cai primeiro no lugar certo e depois percorre a cena.", "The eye lands on the right place first and then travels."),
    ("há menos pontos rivais (look.rival_count)", "there are fewer rival spots (look.rival_count)"),
    ("Cena de exploração pode querer vários pontos de interesse.", "An exploration scene may want several points of interest."),
)
def _focus(c: dict[str, Any]) -> Any:
    look, subject = c["look"], c["subject"]
    if subject and subject.get("measurable") and look["focus_x_pct"] is not None:
        x, y, w, h = subject["box_pct"]
        if not (x - w / 4 <= look["focus_x_pct"] <= x + 1.25 * w and y - h / 4 <= look["focus_y_pct"] <= y + 1.25 * h):
            return "measured", (f"o maior contraste está em ({look['focus_x_pct']:.0f}%, {look['focus_y_pct']:.0f}%), fora do personagem indicado",
                                f"the strongest contrast is at ({look['focus_x_pct']:.0f}%, {look['focus_y_pct']:.0f}%), away from the declared subject"), ["look.focus_x_pct", "look.focus_y_pct"]
        return None
    if (look["rival_count"] or 0) >= 3:
        return "option", (f"{look['rival_count']} outros pontos têm contraste parecido com o principal; indique o personagem com --subject para saber se atrapalham",
                          f"{look['rival_count']} other spots rival the main one in contrast; declare the character with --subject to know whether they compete"), ["look.rival_count"]
    return None


_ORDER = {"difference": 0, "measured": 1, "option": 2}
_LIMIT = 8


def build(look: dict[str, Any], change: dict[str, Any] | None, *, mood: str | None, subject: dict[str, Any] | None) -> dict[str, Any]:
    """Traits, mood hypotheses and options for one frame, plus what moved towards B when there is one."""
    if not look.get("measurable"):
        return {"status": "insufficient_data", "reason": look.get("reason"), "suggestions": []}
    found = traits(look)
    cues = mood_cues(found)
    usable = change if change and change.get("measurable") and change["change_e76"] >= MIN_CHANGE_E76 else None
    context = {"look": look, "change": usable, "mood": mood, "traits": found, "subject": subject}
    rows = []
    for entry in CATALOG:
        hit = entry["trigger"](context)
        if hit:
            basis, why, evidence = hit
            rows.append({k: v for k, v in entry.items() if k != "trigger"} | {"basis": basis, "why": why, "evidence": evidence})
    rows.sort(key=lambda r: _ORDER[r["basis"]])
    # Keep the first of every kind, so a long list of lights never hides motion or composition.
    first = {r["kind"]: r["id"] for r in reversed(rows)}
    rest = [r["id"] for r in rows if r["id"] not in first.values()]
    chosen = set(first.values()) | set(rest[: max(0, _LIMIT - len(first))])
    rows = [r for r in rows if r["id"] in chosen]
    result: dict[str, Any] = {
        "status": "ok", "traits": found, "mood_hypotheses": cues, "declared_mood": mood, "suggestions": rows,
        "routes": {
            "A": [r["id"] for r in rows if r["kind"] == "light"],
            "B": [r["id"] for r in rows if r["kind"] in ("light", "material")],
            "C": [r["id"] for r in rows],
        },
        "calibration": "ranges and trait limits come from 14 game captures read by one AI model; no human panel",
    }
    if mood:
        wanted = _MOOD_TRAITS[mood]
        result["mood_fit"] = {
            "supports": [k for k, v in wanted.items() if found[k] in v],
            "against": [k for k, v in wanted.items() if found[k] not in v],
        }
    if change is not None:
        result["change"] = change
        if change.get("measurable") and usable is None:
            result["change_note"] = "too_small"
    return result


def _words(found: dict[str, str], keys: Any, index: int) -> str:
    return ", ".join(_TRAIT_WORDS[(k, found[k])][index] for k in keys)


_KINDS = {"light": ("Luz", "Light"), "material": ("Material e textura", "Material and texture"),
          "animation": ("Animação", "Animation"), "composition": ("Composição", "Composition")}
_BASIS = {"difference": ("diferença entre A e B", "difference between A and B"), "measured": ("medido nesta imagem", "measured in this picture"),
          "option": ("ideia, não é defeito", "idea, not a defect")}


def markdown(result: dict[str, Any], *, name: str, lang: str = "pt", refused: str | None = None) -> str:
    i = 1 if lang == "en" else 0
    t: Callable[[str, str], str] = lambda pt, en: en if i else pt
    lines = [f"# {t('Leitura de arte e sugestões', 'Art reading and suggestions')}: {name}", ""]
    if result["status"] != "ok":
        return "\n".join(lines + [t("Não deu para medir: ", "Could not measure: ") + str(result.get("reason"))]) + "\n"
    found = result["traits"]
    lines += [f"## {t('O que a imagem mostra', 'What the picture shows')}", "", _words(found, found, i).capitalize() + ".", ""]
    if result["declared_mood"]:
        fit = result["mood_fit"]
        lines.append(t("Clima que você indicou: ", "Mood you declared: ") + f"**{MOODS[result['declared_mood']][i]}**.")
        if fit["supports"]:
            lines.append(f"- {t('A favor', 'Supports it')}: {_words(found, fit['supports'], i)}")
        if fit["against"]:
            lines.append(f"- {t('Foge do costume', 'Unusual for it')}: {_words(found, fit['against'], i)}")
    elif result["mood_hypotheses"]:
        lines.append(t("Climas possíveis (hipótese, confira no olho): ", "Possible moods (hypothesis, check by eye): ") + ", ".join(MOODS[m["mood"]][i] for m in result["mood_hypotheses"]) + ".")
        lines.append(t("A intenção do estúdio não dá para medir. Se você sabe qual é, informe com `--mood`.", "The studio's intention cannot be measured. If you know it, pass `--mood`."))
    else:
        lines.append(t("Nenhum clima se destacou pelas regras.", "No mood stood out by the rules."))
    lines.append("")
    change = result.get("change")
    if refused:
        lines += [f"> {t('A e B não foram comparados: ', 'A and B were not compared: ')}{refused}", ""]
    elif change and change.get("measurable"):
        lines += [f"## {t('Do que é feita a mudança de A para B', 'What the change from A to B is made of')}", ""]
        if result.get("change_note"):
            lines += [t("A mudança é pequena demais para separar de compressão de vídeo; ela não gerou sugestões.", "The change is too small to tell from video compression; it produced no suggestions."), ""]
        lines += [
            f"| {t('Parte', 'Part')} | {t('Quanto da mudança', 'Share of the change')} | {t('Como reproduzir', 'How to reproduce')} |", "|---|---|---|",
            f"| {t('Cor e tom, na imagem toda', 'Color and tone, whole frame')} | {change['grade_share_pct']:.0f}% | {t('correção de cor (LUT)', 'color grade (LUT)')} |",
            f"| {t('Luz suave por área', 'Smooth light by area')} | {change['light_share_pct']:.0f}% | {t('luzes, preenchimento, oclusão', 'lights, fill, occlusion')} |",
            f"| {t('O que sobra', 'What is left')} | {change['remaining_share_pct']:.0f}% | {t('material, sombra fina, reflexo; inclui compressão e movimento', 'material, fine shadow, reflection; includes compression and motion')} |", "",
            t("A segunda linha é um teto: foi lida da própria imagem B.", "The second row is a ceiling: it was read off image B itself."), "",
        ]
    lines += [f"## {t('Sugestões para você escolher', 'Suggestions to choose from')}", ""]
    for number, row in enumerate(result["suggestions"], start=1):
        lines += [
            f"### {number}. {row['title'][i]} ({_KINDS[row['kind']][i].lower()})", "",
            f"- **{t('Por quê', 'Why')}** ({_BASIS[row['basis']][i]}): {row['why'][i]}.",
            f"- **{t('Como fazer', 'How')}**: {row['how'][i]}",
            f"- **{t('Comportamento esperado', 'Expected behaviour')}**: {row['expect'][i]}",
            f"- **{t('Como conferir', 'How to check')}**: {row['check'][i]}.",
            f"- **{t('Cuidado', 'Watch out')}**: {row['risk'][i]}", "",
        ]
    number = {row["id"]: n for n, row in enumerate(result["suggestions"], start=1)}
    names = {"A": t("Só luz", "Light only"), "B": t("Luz e material", "Light and material"), "C": t("Tudo", "Everything")}
    lines += [f"## {t('Três caminhos', 'Three routes')}", ""]
    shown: list[list[str]] = []
    for key, ids in result["routes"].items():
        if ids and ids not in shown:
            shown.append(ids)
            lines.append(f"- **{key}. {names[key]}**: {', '.join(str(number[x]) for x in ids)}")
    lines += ["", t(
        "A escolha é sua. Aplique uma por vez, com a mesma câmera, e compare antes e depois. O custo em FPS só dá para saber medindo no jogo.",
        "The choice is yours. Apply one at a time with the same camera and compare before and after. FPS cost can only be known by measuring in the game."),
        t("Base das faixas: 14 capturas de jogos lidas por um modelo de IA, sem painel de pessoas.", "Ranges come from 14 game captures read by one AI model, with no human panel.")]
    return "\n".join(lines) + "\n"
