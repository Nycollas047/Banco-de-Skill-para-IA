"""Caixas de pessoas de um quadro, prontas para a marca "pessoas" da tomada (chão de multidão).

    python marcar_pessoas.py VIDEO --t 10.1 --modelos modelos --saida DIR

Roda o detector em blocos (gente pequena some no quadro inteiro), deixa só quem parece em pé e inteiro, desenha
as caixas numeradas para conferir a olho e imprime as marcas em %. Apague da lista quem estiver cortado,
sentado, agachado ou escondido atrás de outra pessoa.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import io
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from detector import DetectorYolox, iou

EM_PE = 1.8          # altura ÷ largura mínima
MENOR_PX = 30


def inteiras(detector, imagem, lado=240):
    """Caixas de blocos sobrepostos, sem as cortadas pela borda do bloco ou do quadro."""
    larg, alt = imagem.size
    lado = min(lado, larg, alt)
    xs = sorted({*range(0, larg - lado + 1, lado // 2), larg - lado})
    ys = sorted({*range(0, alt - lado + 1, lado // 2), alt - lado})
    achados = []
    for x in xs:
        for y in ys:
            for nota, c in detector.caixas(imagem.crop((x, y, x + lado, y + lado))):
                c = c + [x, y, x, y]
                if c[0] <= x + 2 or c[2] >= x + lado - 2 or c[1] <= y + 2 or c[3] >= y + lado - 2:
                    continue
                if (c[3] - c[1]) / max(c[2] - c[0], 1) >= EM_PE and c[3] - c[1] >= MENOR_PX:
                    achados.append((nota, c))
    ficam = []
    for nota, c in sorted(achados, key=lambda a: -a[0]):
        if all(iou(c, o) < 0.3 for o in ficam):
            ficam.append(c)
    return ficam


def main(argv=None):
    a = argparse.ArgumentParser(description="Caixas de pessoas para calibrar o chão de uma multidão.")
    a.add_argument("video")
    a.add_argument("--t", type=float, required=True, help="instante, em segundos (o mesmo quadro_s da tomada)")
    a.add_argument("--modelos", default="modelos")
    a.add_argument("--saida", required=True)
    args = a.parse_args(argv)
    png = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(args.t), "-i", args.video, "-frames:v", "1",
                          "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True).stdout
    imagem = Image.open(io.BytesIO(png)).convert("RGB")
    caixas = inteiras(DetectorYolox(args.modelos), imagem)
    desenho = ImageDraw.Draw(imagem)
    marcas = []
    for i, c in enumerate(caixas):
        desenho.rectangle(list(c), outline=(0, 255, 0))
        desenho.text((c[0], c[1] - 10), str(i), fill=(255, 255, 0))
        marcas.append([round(float(v) * 100 / imagem.size[j % 2], 2) for j, v in enumerate(c)])
    Path(args.saida).mkdir(parents=True, exist_ok=True)
    destino = Path(args.saida) / f"pessoas_{args.t:g}.png"
    imagem.resize((imagem.width * 2, imagem.height * 2), Image.LANCZOS).save(destino)
    print(json.dumps(marcas, separators=(",", ":")))
    print(f"{len(marcas)} caixas; confira em {destino}")


if __name__ == "__main__":
    main()
