#!/usr/bin/env python3
"""Mostra como uma captura ficaria em outra tela, reduzida por inteiro e com barras. Precisa do Pillow.

  python preview.py captura.png --to steam-deck-lcd --out deck.png
  python preview.py captura.png --to steam-deck-lcd --out canto.png --crop 0 810 120 190 --zoom 6

A imagem é só reescalada. Um jogo que redesenha o HUD na resolução do aparelho vai ficar diferente.
"""
import argparse
import json
import sys
from pathlib import Path

import screens


def simulate(image, width, height):
    from PIL import Image

    scale = screens.fit(image.size, (width, height))["fit_scale"]
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    offset = ((width - size[0]) // 2, (height - size[1]) // 2)
    canvas = Image.new("RGB", (width, height))
    canvas.paste(image.convert("RGB").resize(size, Image.LANCZOS), offset)
    return canvas, scale, offset


def crop_box(box, scale, offset):
    """Região dada em px da captura original, convertida para px da simulação."""
    x, y, w, h = box
    return (int(x * scale) + offset[0], int(y * scale) + offset[1],
            int((x + w) * scale) + offset[0], int((y + h) * scale) + offset[1])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image")
    parser.add_argument("--to", dest="target", required=True, help="id da tela ou LARGURAxALTURA")
    parser.add_argument("--out", required=True)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), help="região, em px da captura")
    parser.add_argument("--zoom", type=int, default=1, help="amplia o resultado sem suavizar")
    args = parser.parse_args(argv)
    try:
        from PIL import Image
    except ImportError:
        raise SystemExit("Falta o Pillow: pip install pillow")
    if Path(args.out).resolve() == Path(args.image).resolve():
        raise SystemExit("--out não pode ser a própria captura.")
    if args.zoom < 1:
        raise SystemExit("--zoom precisa ser 1 ou mais.")
    (width, height), _ = screens.parse_resolution(screens.load(), args.target)
    with Image.open(args.image) as image:
        if args.crop:
            x, y, w, h = args.crop
            if min(x, y) < 0 or min(w, h) <= 0 or x + w > image.width or y + h > image.height:
                raise SystemExit(f"--crop fora da captura ({image.width}x{image.height}).")
        result, scale, offset = simulate(image, width, height)
    if args.crop:
        result = result.crop(crop_box(args.crop, scale, offset))
    if args.zoom > 1:
        result = result.resize((result.width * args.zoom, result.height * args.zoom), Image.NEAREST)
    result.save(args.out)
    print(json.dumps(dict(scale=round(scale, 4), offset_px=offset, saved=list(result.size), out=args.out),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
