"""Mede o erro da direção da cabeça com resposta conhecida: o personagem gira a cabeça de um jeito sabido, filmado por uma câmera simulada.

    python prova_de_cabeca.py --saida PASTA [--modelos modelos] [--careca]

Câmera em pé, a 428 px por metro, como nos vídeos de celular em que a pessoa aparece inteira. Com cabelo, porque careca lisa engana os modelos.
As vistas 0, 45 e 90 (sementes 1 a 3) são as de ajuste; as outras só conferem.
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import clipe as cl
import malha
import mao3d
import medidas as md
import saida

W, H, FPS, PX_M, LONGE = 720, 1280, 30, 428.0, 5.0
VISTAS = {1: 90, 2: 0, 3: 45, 4: -90, 5: 60, 6: -120, 7: 90, 8: 15}
AJUSTE = (1, 2, 3)


def movimento(semente, quadros=90):
    r, t = np.random.default_rng(semente), np.arange(quadros) / FPS
    v = np.zeros((quadros, len(cl.CURVAS)))
    for a, alto in (("gira", 60), ("inclina", 30), ("tomba", 20)):
        v[:, cl.COLUNA["cabeca", a]] = alto * np.sin(2 * np.pi * (t * r.uniform(0.3, 0.55) + r.random()))
    for l in "de":
        v[:, cl.COLUNA[f"braco_{l}", "abre"]] = 12
    v[:, cl.COLUNA["coluna", "inclina"]] = 10 * np.sin(2 * np.pi * (t * 0.25 + r.random()))
    return v


def verdade(c, v, virado):
    """(F, 3, 3) da cabeça no eixo da câmera, no mesmo combinado de cabeca.py (identidade = de frente para a câmera)."""
    import corpo3d
    D = np.diag((1.0, -1, -1))
    g = malha.girar_em((0, 1.0, 0), np.radians(virado))
    return np.stack([D @ g @ c.posar(x)[0][corpo3d.N["head"]] @ D for x in v])


def _cabelo(c):
    """(vértices com cabelo, quanto crescem em metros): couro cabeludo do personagem em repouso."""
    import corpo3d
    p = c.v - c.T0[corpo3d.N["head"]] if hasattr(c, "T0") else c.v - c.posar(np.zeros(len(cl.CURVAS)))[1][corpo3d.N["head"]]
    topo = p[:, 1].max()
    x, y, z = p.T
    tem = (y > topo - 0.085) | ((z < 0.005) & (y > topo - 0.19) & (y > 0))
    tem &= ~((np.abs(x) > 0.066) & (y < topo - 0.095))                                     # orelha de fora
    sobe = 0.02 + 0.014 * np.sin(x * 210) * np.sin(y * 190 + 1) * np.sin(z * 230 + 2)
    return tem, np.where(tem, sobe, 0)


def _quadro(a):
    corpo, v, virado, cabelo = a
    import corpo3d
    c, f = corpo3d.carregar(corpo), PX_M * LONGE
    p = c.deformar(v)
    quads = [(m, q) for l in c.pecas.values() for m, q in l]
    todos = np.vstack([q for _, q in quads])
    tri = np.vstack([mao3d.triangulos(q) for _, q in quads])
    cor = np.vstack([np.repeat(np.array(c.cores[m], float)[None], len(mao3d.triangulos(q)), 0) for m, q in quads])
    if cabelo:
        tem, sobe = _cabelo(c)
        p = p + mao3d.normais(p, todos) * sobe[:, None] * _lado(c, p, todos)
        pinta = tem[tri].all(1)
        cor[pinta] = np.array((52, 42, 36)) * np.random.default_rng(3).uniform(0.6, 1.5, (pinta.sum(), 1))
    p = p @ malha.girar_em((0, 1.0, 0), np.radians(virado)).T
    cam = np.column_stack((p[:, 0], 1.0 - p[:, 1], LONGE - p[:, 2]))
    tela = cam[:, :2] / cam[:, 2:] * f + (W / 2, H / 2)
    i, j, k = (tela[tri[:, n]] for n in range(3))
    vira = (j[:, 0] - i[:, 0]) * (k[:, 1] - i[:, 1]) - (j[:, 1] - i[:, 1]) * (k[:, 0] - i[:, 0]) < 0
    tri, cor = tri[vira], cor[vira]
    _, N, dono = mao3d.rasterizar(tela, cam[:, 2] * f, mao3d.normais(cam, todos), tri, (W, H))
    manchas = (np.random.default_rng(2).random((20, 12)) * 60 + 90).astype(np.uint8)
    im = np.repeat(np.asarray(Image.fromarray(manchas).resize((W, H), Image.BICUBIC)).astype(float)[..., None], 3, 2)
    im[int(H / 2 + f / 9):] *= 0.75
    m = dono >= 0
    im[m] = cor[dono[m]] * (0.45 + 0.6 * np.clip(N[m] @ md.unit((-0.4, -0.7, -0.6)), 0, 1))[:, None]
    return np.clip(im, 0, 255).astype(np.uint8)


def _lado(c, p, quads):
    """+1 ou -1: o sinal que faz as normais apontarem para fora."""
    n = mao3d.normais(p, quads)
    return np.sign(((p - p.mean(0)) * n).sum(1).mean())


def filmar(modelos, semente, destino, cabelo=True):
    with Pool() as p:
        q = p.map(_quadro, [(str(modelos), x, VISTAS[semente], cabelo) for x in movimento(semente)], 4)
    saida.gravar_video(destino, lambda i: Image.fromarray(q[i]), len(q), FPS)


def erro(R, T, eixo=2):
    """Graus entre as direções (2 = nariz, 1 = topo), quadro a quadro."""
    return np.degrees(np.arccos(np.clip((R[:, :, eixo] * T[:, :, eixo]).sum(1), -1, 1)))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--saida", required=True)
    a.add_argument("--modelos", default="modelos")
    a.add_argument("--careca", action="store_true")
    a = a.parse_args()
    import cabeca as cb
    import capturar
    import corpo3d
    import minecraft as mc
    c, vira = corpo3d.carregar(a.modelos), np.diag((-1.0, -1, 1))
    tudo = []
    for s, virado in VISTAS.items():
        d = Path(a.saida) / f"c{s}"
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "captura.npz").exists():
            filmar(a.modelos, s, d / "filme.mp4", not a.careca)
            capturar.trecho(d / "filme.mp4", 0, 3, d, a.modelos, com_rosto=True)
        z = np.load(d / "captura.npz")
        T = verdade(c, movimento(s)[:len(z["pesos"])], virado)
        peito = np.stack([vira @ r["corpo"] @ vira for r in mc.rotacoes(z["pontos33"])])
        R, como, _ = cb.pelo_video(z["pontos_px"], z["tamanho"], peito, z["pesos"][:, 0] > 0, (z["cabeca_rede"], z["cabeca_duvida"]) if "cabeca_rede" in z.files else None, FPS)[:3]
        vira_real = np.abs(np.degrees(np.arctan2(cb.olhar(T)[:, 0], -cb.olhar(T)[:, 2])))
        tudo.append((s in AJUSTE, vira_real, erro(R, T)))
        n, t = erro(R, T), erro(R, T, 1)
        print(f"vista {virado:5d}°  {'ajuste ' if s in AJUSTE else 'confere'}  nariz {np.median(n):5.1f}° (90%: {np.percentile(n, 90):5.1f})  topo {np.median(t):5.1f}°", flush=True)
    for nome, qual in (("ajuste", True), ("confere", False)):
        g, e = (np.concatenate([x[j] for x in tudo if x[0] == qual]) for j in (1, 2))
        for texto, a0, a1 in (("de frente a 60°", 0, 60), ("perfil, 60 a 100°", 60, 100), ("rosto escondido, mais de 100°", 100, 181)):
            m = (g >= a0) & (g < a1)
            print(f"{nome:8s} {texto:30s} nariz {np.median(e[m]):5.1f}° (90%: {np.percentile(e[m], 90):5.1f}) em {m.sum()} quadros")


if __name__ == "__main__":
    main()
