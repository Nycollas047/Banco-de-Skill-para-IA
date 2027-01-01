"""Prévia do mod sem abrir o jogo: relê o .mcaddon e desenha cada animação. Cores aproximadas, sem a textura.

    python previa_mod.py ARQUIVO.mcaddon SAIDA.mp4
"""
import json
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw

import clipe as cl
import minecraft as mc
import saida

CORES = {"cabeca": (96, 150, 80), "mandibula": (84, 134, 70), "corpo": (40, 140, 140),
         "braco": (50, 155, 150), "antebraco": (96, 150, 80), "coxa": (74, 62, 150), "canela": (86, 76, 150)}
DENTRO = (40, 10, 14)
FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))


def ler(caminho):
    """{nome da animação: animação} do pacote de recursos."""
    with zipfile.ZipFile(caminho) as z:
        nome = next(n for n in z.namelist() if n.endswith("via_zumbi.animation.json"))
        return {k: mc.por_quadro(v) for k, v in json.loads(z.read(nome))["animations"].items() if "raiz" in v["bones"]}


def desenhar(pose, piscada=0.0, yaw=0.0, tamanho=(240, 400), escala=10.0, olhar=(0.0, 0.0), cores=None,
             vista=None, fundo=None, meio=None, rosto=None):
    """Imagem da pose (rotações, deslocamento) vista com a câmera girada `yaw` graus em volta dela.

    `rosto` = vetor de curvas do clipe, ou as peças já calculadas (`minecraft.partes_do_rosto`); sem ele, rosto neutro."""
    w, h = tamanho
    im = fundo or Image.new("RGB", tamanho, (24, 26, 32))
    mx, my = meio or (w / 2, h - 30)
    d = ImageDraw.Draw(im)
    c, s = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
    v = np.array([[-c, 0, s], [0, 1, 0], [-s, 0, -c]])
    v = v if vista is None else vista
    P, lista = mc.montar(*pose), []
    testa = (mc.cantos(P, "cabeca")[[0, 2, 4, 6]] @ v.T)[:, 2].mean()          # profundidade da face da frente
    if vista is None:
        d.line((8, h - 30, w - 8, h - 30), fill=(90, 95, 105))
    for n in mc.OSSOS:
        if not mc.OSSOS[n][2] or n in mc.OLHOS:
            continue
        p = mc.cantos(P, n)
        q = p @ v.T
        for f in FACES:
            a = q[list(f)]
            nn = np.cross(a[1] - a[0], a[2] - a[0])
            nn = nn / max(np.linalg.norm(nn), 1e-9)
            nn = nn * np.sign(nn @ (a.mean(0) - q.mean(0)) or 1)
            if nn[2] <= 0.01:
                continue
            local = P[n][0].T @ v.T @ nn
            cor = DENTRO if (n == "cabeca" and local[1] < -0.9) or (n == "mandibula" and local[1] > 0.9) else (cores or {}).get(n, CORES[n.split("_")[0]])
            luz = 0.5 + 0.4 * nn[2] + 0.15 * max(nn[1], 0)
            lista.append((a[:, 2].mean(), a, tuple(int(min(255, x * luz)) for x in cor), n))
    partes = rosto if isinstance(rosto, dict) else mc.partes_do_rosto(np.zeros(len(cl.CURVAS)) if rosto is None else rosto)
    frente = (P["cabeca"][0] @ (0, 0, -1.0)) @ v.T
    if frente[2] > 0.05:                                                  # as peças são finas e coladas no rosto: entram por ordem, não por profundidade
        ordem = ("dentes", "palpebra", "branco", "olho", "barra")
        for n, cor, c in mc.caixas_do_rosto(P, partes):
            if n in (*mc.BRANCOS, *mc.OLHOS) and piscada > 0:
                eixo, meio_ = P["cabeca"][0], c.mean(0)
                c = ((c - meio_) @ eixo * (1, 1 - 0.95 * piscada, 1)) @ eixo.T + meio_
            if n in mc.OLHOS:
                c = c + P["cabeca"][0] @ (olhar[0] * 0.5, olhar[1] * 0.3, 0)
            if n.startswith("dentes") and abs((P["cabeca"][0].T @ P["mandibula"][0])[2, 1]) < 0.05:
                continue                                                  # boca fechada: estão dentro da outra metade
            i = next(k for k, o in enumerate(ordem) if n.startswith(o))
            tom = (cores or {}).get("cabeca", CORES["cabeca"]) if cor == "pele" else mc.PALETA[cor]
            lista.append((testa + 0.1 + 0.05 * i, (c @ v.T)[[0, 2, 6, 4]], tuple(int(x * (0.5 + 0.5 * frente[2])) for x in tom), "rosto"))
    for _, a, cor, n in sorted(lista, key=lambda t: t[0]):
        d.polygon([(mx + x * escala, my - y * escala) for x, y, _ in a], fill=cor,
                  outline=None if n == "rosto" else (12, 14, 16))
    return im


def gravar(pacote, destino, segundos=6.0):
    """Uma coluna por animação, de frente em cima e de lado embaixo. Devolve os nomes."""
    todas = ler(pacote)
    itens = []
    for nome, a in todas.items():
        tempos = [float(t) for t in a["bones"]["raiz"]["position"]]
        itens.append((nome.removeprefix("animation.via."), mc.ler_animacao(a), a["animation_length"], tempos, mc.ler_rosto(a)))

    def quadro(k):
        t = Image.new("RGB", (240 * len(itens), 800), (24, 26, 32))
        for i, (nome, poses, dura, tempos, rostos) in enumerate(itens):
            agora = (k / 30) % dura
            j = int(np.searchsorted(tempos, agora, "right") - 1)
            fecha = float((k / 30) % 3.7 < 0.14)
            for r, yaw in enumerate((0, 75)):
                t.paste(desenhar(poses[j], fecha, yaw, rosto=rostos[j]), (240 * i, 400 * r))
            ImageDraw.Draw(t).text((240 * i + 6, 4), nome, fill=(235, 235, 240), font=saida.fonte(13, True))
        return t
    saida.gravar_video(destino, quadro, int(30 * segundos), 30)
    return [i[0] for i in itens]


if __name__ == "__main__":
    gravar(sys.argv[1], sys.argv[2])
