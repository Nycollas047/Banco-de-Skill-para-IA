"""Quanto uma reta do mundo sai curva no quadro: mede a distorção de lente que sobrou no vídeo.

  python lente.py QUADRO.png "x1,y1,x2,y2" ["x1,y1,x2,y2" ...]

Cada reta é marcada a olho pelas duas pontas. O programa procura a borda perto dela e mede a flecha (quanto o meio
se afasta da reta entre as pontas). Vale para as retas escolhidas; borda que não é reta no mundo engana a medida.
Perspectiva de grande-angular (esticar nas bordas) não curva retas e não aparece aqui.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import sys

import numpy as np
from PIL import Image


def flecha(cinza, p0, p1, busca=5, amostras=80):
    """(flecha em px, comprimento em px, resíduo em px, pontos usados) ou None se não houver borda bastante."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    comp = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / comp
    n = np.array([-u[1], u[0]])
    h, w = cinza.shape
    desvios = np.arange(-busca - 1, busca + 2, dtype=float)
    ts, ds, sinais = [], [], []
    for t in np.linspace(0, comp, amostras):
        pts = p0 + u * t + np.outer(desvios, n)
        x, y = pts[:, 0], pts[:, 1]
        if x.min() < 0 or y.min() < 0 or x.max() > w - 2 or y.max() > h - 2:
            continue
        xi, yi = x.astype(int), y.astype(int)
        fx, fy = x - xi, y - yi
        v = (cinza[yi, xi] * (1 - fx) * (1 - fy) + cinza[yi, xi + 1] * fx * (1 - fy)
             + cinza[yi + 1, xi] * (1 - fx) * fy + cinza[yi + 1, xi + 1] * fx * fy)
        g = np.gradient(v)
        i = int(np.argmax(np.abs(g[1:-1]))) + 1
        if abs(g[i]) < 4:
            continue
        a, b, c = np.abs(g[i - 1:i + 2])
        sub = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0.0
        ts.append(t)
        ds.append(desvios[i] + sub)
        sinais.append(np.sign(g[i]))
    if len(ts) < amostras // 3:
        return None
    ts, ds, sinais = map(np.array, (ts, ds, sinais))
    usar = sinais == np.sign(sinais.sum() or 1)                # a mesma borda: claro→escuro num sentido só
    for _ in range(4):
        curva = np.polyfit(ts[usar], ds[usar], 2)
        erro = ds - np.polyval(curva, ts)
        limite = max(3 * 1.48 * float(np.median(np.abs(erro[usar]))), 0.4)
        usar = (np.abs(erro) <= limite) & (sinais == np.sign(sinais.sum() or 1))
        if usar.sum() < amostras // 4:
            return None
    alcance = float(ts[usar].max() - ts[usar].min())
    return (float(abs(curva[0]) * alcance ** 2 / 4), alcance,
            float(np.sqrt(np.mean((ds[usar] - np.polyval(curva, ts[usar])) ** 2))), int(usar.sum()))


if __name__ == "__main__":
    cinza = np.asarray(Image.open(sys.argv[1]).convert("L"), np.float32)
    for texto in sys.argv[2:]:
        x1, y1, x2, y2 = map(float, texto.split(","))
        r = flecha(cinza, (x1, y1), (x2, y2))
        print(texto, "sem borda bastante" if r is None else
              f"flecha {r[0]:.1f} px em {r[1]:.0f} px ({100 * r[0] / r[1]:.2f}%), resíduo {r[2]:.2f} px, {r[3]} pontos"
              + ("" if r[2] <= 0.5 else "  << borda incerta, não use: confira as pontas"))
