#!/usr/bin/env python3
"""Contas de tela a partir de data/screens.json. Só usa a biblioteca padrão.

  python screens.py list
  python screens.py show steam-deck-oled
  python screens.py text --screen ayn-thor-top --px 16 [--distance-cm 35]
  python screens.py equivalent --px 12 --from steam-deck-oled --to ayn-thor-top [--by angle]
  python screens.py fit --base 1920x1080 --to steam-deck-oled [--text-px 18]
  python screens.py audit --base 1920x1080 --px 10 17 31 [--to steam-deck-lcd tv-1080p-55]
  python screens.py round wear-small [--line-top 20 --line-height 14]
  python screens.py table > ../references/screens.md
  python screens.py validate
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "screens.json"
CONFIDENCE = ("fabricante", "terceiros", "exemplo")


def load(path=DATA):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def device(data, ident):
    for d in data["devices"]:
        if d["id"] == ident:
            return d
    known = ", ".join(d["id"] for d in data["devices"])
    raise SystemExit(f"Tela desconhecida: {ident}. Conhecidas: {known}")


def ppi(d):
    return math.hypot(d["width"], d["height"]) / d["diagonal_in"]


def aspect(width, height):
    g = math.gcd(width, height)
    a, b = width // g, height // g
    if (a, b) == (8, 5):
        return "16:10"
    exact = f"{a}:{b}"
    return exact if a <= 32 else f"{exact} ({width / height:.2f}:1)"


def size_mm(d):
    return d["width"] / ppi(d) * 25.4, d["height"] / ppi(d) * 25.4


def px_to_mm(d, px):
    return px / ppi(d) * 25.4


def arcmin(mm, distance_cm):
    """Ângulo que o objeto ocupa no olho, em minutos de arco."""
    return math.degrees(2 * math.atan(mm / (2 * distance_cm * 10))) * 60


def text_rule(data, ident, d):
    """(mínimo, recomendado, extrapolado) em px para a tela, pela regra pedida."""
    rule = data["text_rules"][ident]
    if "px_per_100_dpi" in rule:
        return math.ceil(rule["px_per_100_dpi"] * ppi(d) / 100), None, False
    table = {int(k): v for k, v in rule["by_height"].items()}
    if d["height"] in table:
        low, good = table[d["height"]]
        return low, good, False
    near = min(table, key=lambda h: abs(h - d["height"]))
    low, good = table[near]
    factor = d["height"] / near
    return math.ceil(low * factor), None if good is None else math.ceil(good * factor), True


def check_text(data, d, px, distance_cm=None):
    distance = distance_cm or d["distance_cm"]
    mm = px_to_mm(d, px)
    checks = []
    for ident in d["text_rules"]:
        low, good, extrapolated = text_rule(data, ident, d)
        status = "abaixo do mínimo" if px < low else "atende o mínimo"
        if good and px >= good:
            status = "atende o recomendado"
        checks.append(dict(rule=ident, min_px=low, recommended_px=good, extrapolated=extrapolated, status=status))
    result = dict(px=px, mm=round(mm, 2), arcmin=round(arcmin(mm, distance), 1), distance_cm=distance, checks=checks)
    if not checks:
        result["note"] = "Sem regra oficial para esta tela. Compare com outra tela usando 'equivalent'."
    return result


def equivalent(data, px, source, target, by="size"):
    """Quantos px na tela de destino dão o mesmo tamanho físico ('size') ou o mesmo ângulo ('angle')."""
    a, b = device(data, source), device(data, target)
    mm = px_to_mm(a, px)
    if by == "angle":
        mm *= b["distance_cm"] / a["distance_cm"]
    return mm / 25.4 * ppi(b)


def fit(base, target):
    bw, bh = base
    w, h = target
    s = min(w / bw, h / bh)
    fill = max(w / bw, h / bh)
    return dict(
        fit_scale=s,
        bars_px=(round((w - bw * s) / 2, 1), round((h - bh * s) / 2, 1)),
        fill_scale=fill,
        fill_cropped=1 - (w * h) / (bw * fill * bh * fill),
        expand_canvas=(round(w / s), round(h / s)),
        integer_scale=math.floor(s + 1e-9),
    )


def audit(data, base, sizes, targets=None):
    """Alturas medidas na tela de origem, levadas a cada alvo pela escala que cabe inteira (fit)."""
    targets = targets or [d["id"] for d in data["devices"] if d["text_rules"]]
    result = []
    for ident in targets:
        d = device(data, ident)
        scale = fit(base, (d["width"], d["height"]))["fit_scale"]
        draw = []
        for rule in d["text_rules"]:
            low, good, extrapolated = text_rule(data, rule, d)
            # folga para o erro de ponto flutuante: 12 / (2/3) precisa dar 18, não 19
            draw.append(dict(rule=rule, min_px=math.ceil(low / scale - 1e-9),
                             recommended_px=None if good is None else math.ceil(good / scale - 1e-9),
                             extrapolated=extrapolated))
        texts = []
        for px in sizes:
            shown = round(px * scale, 2)
            checks = check_text(data, d, shown)["checks"]
            texts.append(dict(base_px=px, screen_px=shown, status={c["rule"]: c["status"] for c in checks}))
        entry = dict(screen=ident, scale=round(scale, 4), draw_at_least_in_base=draw, texts=texts)
        if not draw:
            entry["note"] = "Sem regra oficial para esta tela."
        result.append(entry)
    return result


def round_area(diameter, line_top=None, line_height=0):
    side = diameter / math.sqrt(2)
    result = dict(diameter=diameter, square_side=side, inset=(diameter - side) / 2)
    if line_top is not None:
        def chord(y):
            return 2 * math.sqrt(max(0.0, y * (diameter - y)))
        result["line_width"] = min(chord(line_top), chord(line_top + line_height))
    return result


def table(data):
    lines = [
        "# Telas documentadas",
        "",
        f"Gerado por `scripts/screens.py table` a partir de `data/screens.json`. Conferido em {data['checked']}.",
        "Não edite à mão: mude o JSON e gere de novo.",
        "",
        "| id | Tela | Resolução | Proporção | Pol. | PPI | Área visível (mm) | Painel | Hz | Texto mín./rec. (px) | Fonte |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for d in data["devices"]:
        w, h = size_mm(d)
        mins = []
        for ident in d["text_rules"]:
            low, good, extrapolated = text_rule(data, ident, d)
            mins.append(f"{low}/{good or '–'}{'*' if extrapolated else ''}")
        lines.append(
            f"| `{d['id']}` | {d['name']} | {d['width']}×{d['height']} | {aspect(d['width'], d['height'])} | "
            f"{d['diagonal_in']:g} | {ppi(d):.0f} | {w:.0f}×{h:.0f} | {d['panel']} | {d['refresh_hz'] or '–'} | "
            f"{', '.join(mins) or 'sem regra'} | {d['confidence']} |"
        )
    lines += ["", "`*` = calculado por proporção da altura; a regra não cita essa resolução.", "",
              "**Fonte:** `fabricante` = página oficial; `terceiros` = imprensa ou loja, confira antes de decidir algo caro; "
              "`exemplo` = classe de tela genérica, não um produto.", "", "## Observações e links", ""]
    for d in data["devices"]:
        if d["sources"] or d["note"]:
            links = " ".join(f"[{i}]({u})" for i, u in enumerate(d["sources"], 1))
            lines.append(f"- `{d['id']}`: {d['note']} {links}".rstrip().replace("  ", " "))
    lines += ["", "## Regras de texto usadas", "", "| id | Regra | O que é medido | Fonte |", "| --- | --- | --- | --- |"]
    for ident, rule in data["text_rules"].items():
        lines.append(f"| `{ident}` | {rule['name']} | {rule['measure']} | [link]({rule['source']}) |")
    lines += ["", "## Telas redondas (unidade lógica)", "", "| id | Tela | Diâmetro | Observação |", "| --- | --- | --- | --- |"]
    for r in data["round_screens"]:
        lines.append(f"| `{r['id']}` | {r['name']} | {r['diameter']} {r['unit']} | {r['note']} [fonte]({r['source']}) |")
    return "\n".join(lines) + "\n"


def validate(data):
    errors, seen = [], set()
    for d in data["devices"]:
        ident = d.get("id", "?")
        if ident in seen:
            errors.append(f"{ident}: id repetido")
        seen.add(ident)
        for key in ("width", "height", "diagonal_in", "distance_cm"):
            if not isinstance(d.get(key), (int, float)) or d[key] <= 0:
                errors.append(f"{ident}: {key} precisa ser um número positivo")
        if d.get("confidence") not in CONFIDENCE:
            errors.append(f"{ident}: confidence deve ser um de {CONFIDENCE}")
        if d.get("confidence") != "exemplo" and not d.get("sources"):
            errors.append(f"{ident}: produto real precisa de fonte")
        errors += [f"{ident}: fonte sem https: {u}" for u in d.get("sources", []) if not u.startswith("https://")]
        errors += [f"{ident}: regra desconhecida: {r}" for r in d.get("text_rules", []) if r not in data["text_rules"]]
    return errors


def parse_resolution(data, value):
    match = re.fullmatch(r"(\d+)x(\d+)", value)
    if match:
        w, h = int(match[1]), int(match[2])
        if w and h:
            return (w, h), None
        raise SystemExit("A resolução precisa ser maior que zero.")
    d = device(data, value)
    return (d["width"], d["height"]), d


def positive(value):
    number = float(value)
    if not (number > 0 and math.isfinite(number)):
        raise argparse.ArgumentTypeError("use um número maior que zero")
    return number


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("show").add_argument("screen")
    p = sub.add_parser("text")
    p.add_argument("--screen", required=True)
    p.add_argument("--px", type=positive, required=True)
    p.add_argument("--distance-cm", type=positive)
    p = sub.add_parser("equivalent")
    p.add_argument("--px", type=positive, required=True)
    p.add_argument("--from", dest="source", required=True)
    p.add_argument("--to", dest="target", required=True)
    p.add_argument("--by", choices=("size", "angle"), default="size")
    p = sub.add_parser("fit")
    p.add_argument("--base", default="1920x1080")
    p.add_argument("--to", dest="target", required=True)
    p.add_argument("--text-px", type=positive)
    p = sub.add_parser("audit")
    p.add_argument("--base", default="1920x1080")
    p.add_argument("--px", type=positive, nargs="+", required=True)
    p.add_argument("--to", dest="targets", nargs="+")
    p = sub.add_parser("round")
    p.add_argument("screen", help="id de tela redonda ou diâmetro")
    p.add_argument("--line-top", type=float)
    p.add_argument("--line-height", type=float, default=0)
    sub.add_parser("table")
    sub.add_parser("validate")
    args = parser.parse_args(argv)
    data = load()

    def show(value):
        print(json.dumps(value, ensure_ascii=False, indent=2))

    if args.cmd == "list":
        for d in data["devices"]:
            print(f"{d['id']:18} {d['width']}x{d['height']}  {d['diagonal_in']:g} pol.  {d['name']}")
        for r in data["round_screens"]:
            print(f"{r['id']:18} {r['diameter']} {r['unit']} (redonda)  {r['name']}")
    elif args.cmd == "show":
        d = device(data, args.screen)
        rules = {r: dict(zip(("min_px", "recommended_px", "extrapolated"), text_rule(data, r, d))) for r in d["text_rules"]}
        show({**d, "aspect": aspect(d["width"], d["height"]), "ppi": round(ppi(d), 1),
              "visible_mm": [round(v, 1) for v in size_mm(d)], "text_rules": rules})
    elif args.cmd == "text":
        show(check_text(data, device(data, args.screen), args.px, args.distance_cm))
    elif args.cmd == "equivalent":
        value = equivalent(data, args.px, args.source, args.target, args.by)
        show(dict(px=args.px, source=args.source, target=args.target, by=args.by, target_px=round(value, 1)))
    elif args.cmd == "fit":
        base, _ = parse_resolution(data, args.base)
        target, d = parse_resolution(data, args.target)
        result = fit(base, target)
        if args.text_px:
            scaled = args.text_px * result["fit_scale"]
            result["text"] = check_text(data, d, round(scaled, 2)) if d else dict(px=round(scaled, 2))
        show(result)
    elif args.cmd == "audit":
        base, _ = parse_resolution(data, args.base)
        show(audit(data, base, args.px, args.targets))
    elif args.cmd == "round":
        named = {r["id"]: r["diameter"] for r in data["round_screens"]}
        diameter = named[args.screen] if args.screen in named else positive(args.screen)
        show({k: round(v, 1) for k, v in round_area(diameter, args.line_top, args.line_height).items()})
    elif args.cmd == "table":
        sys.stdout.write(table(data))
    elif args.cmd == "validate":
        errors = validate(data)
        print("\n".join(errors) if errors else f"ok: {len(data['devices'])} telas")
        return 1 if errors else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
