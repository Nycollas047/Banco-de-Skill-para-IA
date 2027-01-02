"""Prova de captura com resposta exata: um movimento conhecido é filmado por uma câmera simulada e passa pela captura de verdade.

    python prova_de_captura.py --saida S [--vistas 0,45,90,180] [--movimentos andar_normal,personagem.glb:walk]
                                         [--roupa larga|manto] [--luz escura|contraluz]

Sai a tabela de erro em graus (quadril e joelho) de cada vista: a captura crua, com --marcha e com o andar medido de lado (`--andar`).
Sem `--roupa` e `--luz`, o manequim é liso e bem iluminado. Roupa e luz ruim são de mentira (vestir.py): acerto aqui é necessário, não suficiente.
Vista: 0 vem para a câmera, 90 vai para a direita da tela, 180 vai embora. Leva cerca de 1 minuto por vista em 2 núcleos.
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

import clipe as cl
import malha
import mao3d
import medidas as md
import minecraft as mc
import saida

AQUI, W, H, FPS, LENTE = Path(__file__).parent, 1280, 720, 30, 0.72
ANGULOS = (("perna_d", "frente"), ("perna_e", "frente"), ("joelho_d", "dobra"), ("joelho_e", "dobra"))
PONTOS = {23: "coxa_e", 24: "coxa_d", 25: "canela_e", 26: "canela_d", 27: "pe_e", 28: "pe_d", 11: "braco_e", 12: "braco_d", 13: "antebraco_e",
          14: "antebraco_d", 15: "mao_e", 16: "mao_d", 31: "ponta_e", 32: "ponta_d"}


def movimento(nome):
    """(curvas de um ciclo, duração) de um clipe do banco, ou de `arquivo.glb:animacao`."""
    if ".glb" not in nome:
        c = cl.ler(AQUI / "banco" / f"{nome}.json")
        n = int(round(c["duracao_s"] * FPS))
        return cl.avaliar(c, np.arange(n) * c["duracao_s"] / n), c["duracao_s"]
    import acabamento
    arquivo, _, qual = nome.rpartition(":")
    a = acabamento.Animacao(arquivo, qual)
    P = a.mundo()[1]
    frente, lado = a.frente(P)
    q, x = P @ np.stack((lado, (0, -1.0, 0), -frente)).T, np.zeros((len(P), 33, 3))
    for i, o in PONTOS.items():
        x[:, i] = q[:, a.osso.get(o, a.osso[o.replace("ponta", "pe")])]
    cabeca, w = q[:, a.osso["cabeca"]], 0.2 * np.linalg.norm(x[:, 11] - x[:, 12], axis=1, keepdims=True)
    x[:, 7], x[:, 8], x[:, 0] = cabeca + (1, 0, 0) * w, cabeca - (1, 0, 0) * w, cabeca + np.array((0, 0.03, -1.5)) * w
    return cl.de_rotacoes(mc.rotacoes(x))[:-1], a.dura


def curvas(ciclo, t):
    v, d = ciclo
    x, y = np.arange(len(v) + 1) * d / len(v), np.vstack((v, v[:1]))
    return np.column_stack([np.interp(t % d, x, y[:, i]) for i in range(y.shape[1])])


def _inteiros(quads):
    """Quais dos 2n triângulos de `mao3d.triangulos` ele manteve (os vazios saem)."""
    t = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    return (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])


def _quadro(a):
    corpo, v, virado, t, anda, antes, roupa, luz = a
    import corpo3d
    c, f = corpo3d.carregar(corpo), LENTE * W
    g = malha.girar_em((0, 1.0, 0), np.radians(virado))
    quads = [(m, q) for l in c.pecas.values() for m, q in l]
    cores = [np.repeat(np.array(c.cores[m], float)[None], len(q), 0) for m, q in quads]
    p = c.deformar(v)
    if roupa:
        import vestir
        p, extra, cores[0], cor = vestir.vestir(c, v, antes, roupa)
        quads, cores = quads + [("roupa", extra)], cores + [cor]
    p = p @ g.T + g @ (0, 0, 1.0) * anda * (t - 1.5)
    cam = np.column_stack((p[:, 0], 1.0 - p[:, 1], 5.0 - p[:, 2]))
    tela = cam[:, :2] / cam[:, 2:] * f + (W / 2, H / 2)
    tri = np.vstack([mao3d.triangulos(q) for _, q in quads])
    cor = np.vstack([np.vstack((x, x))[_inteiros(q)] for (_, q), x in zip(quads, cores)])
    a, b, d = (tela[tri[:, i]] for i in range(3))
    vira = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]) < 0
    tri, cor = tri[vira], cor[vira]
    _, N, dono = mao3d.rasterizar(tela, cam[:, 2] * f, mao3d.normais(cam, np.vstack([q for _, q in quads])), tri, (W, H))
    manchas = (np.random.default_rng(2).random((12, 20)) * 60 + 90).astype(np.uint8)
    im = np.repeat(np.asarray(Image.fromarray(manchas).resize((W, H), Image.BICUBIC)).astype(float)[..., None], 3, 2)
    im[int(H / 2 + f / 9):] *= 0.75
    m = dono >= 0
    im[m] = cor[dono[m]] * (0.45 + 0.6 * np.clip(N[m] @ md.unit((-0.4, -0.7, -0.6)), 0, 1))[:, None]
    im = np.clip(im, 0, 255).astype(np.uint8)
    if luz:
        import vestir
        im = vestir.iluminar_mal(im, luz, int(t * FPS))
    return im


def filmar(ciclo, virado, destino, modelos, dura=3.0, anda=1.0, roupa=None, luz=None):
    t = np.arange(int(dura * FPS)) / FPS
    with Pool() as p:
        q = p.map(_quadro, [(str(modelos), v, virado, x, anda, w, roupa, luz) for v, x, w in zip(curvas(ciclo, t), t, curvas(ciclo, t - 0.07))], 4)
    saida.gravar_video(destino, lambda i: Image.fromarray(q[i]), len(q), FPS)


def erro(z, ciclo, **modo):
    """{"quadril", "joelho"}: erro médio em graus; "perna_certa": quadros em que a perna da frente é a da frente."""
    v = cl.de_captura(z, "x", "x", ["x"], desviar=False, **modo)[2]
    c = curvas(ciclo, np.arange(len(v)) / FPS)
    e = [np.abs(v[:, cl.COLUNA[a]] - c[:, cl.COLUNA[a]]).mean() for a in ANGULOS]
    certo, tem = (x[:, cl.COLUNA[ANGULOS[0]]] - x[:, cl.COLUNA[ANGULOS[1]]] for x in (c, v))
    claro = np.abs(certo) > 15
    return {"quadril": round(float(np.mean(e[:2])), 1), "joelho": round(float(np.mean(e[2:])), 1),
            "perna_certa": round(float((np.sign(certo) == np.sign(tem))[claro].mean()), 2)}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--saida", required=True)
    a.add_argument("--vistas", default="90,0,45,180")
    a.add_argument("--movimentos", default="andar_normal")
    a.add_argument("--modelos", default=str(AQUI / "modelos"))
    a.add_argument("--roupa", choices=("larga", "manto"))
    a.add_argument("--luz", choices=("escura", "contraluz"))
    a = a.parse_args()
    import capturar
    import marcha
    tudo = {}
    for nome in a.movimentos.split(","):
        ciclo, andar = movimento(nome), None
        for virado in sorted((int(v) for v in a.vistas.split(",")), key=lambda v: abs(abs(v) - 90)):        # o lado primeiro: calibra os outros
            pasta = Path(a.saida) / f"{Path(nome.split(':')[0]).stem}_{virado}"
            pasta.mkdir(parents=True, exist_ok=True)
            filmar(ciclo, virado, pasta / "filme.mp4", a.modelos, roupa=a.roupa, luz=a.luz)
            capturar.trecho(pasta / "filme.mp4", 0, 3, pasta, a.modelos, com_rosto=False)
            z, r = np.load(pasta / "captura.npz"), {}
            for modo, k in (("crua", {}), ("marcha", {"marcha": True}), ("andar", {"marcha": True, "andar": andar} if andar else None)):
                try:
                    r[modo] = erro(z, ciclo, **k) if k is not None else None
                except SystemExit as e:
                    r[modo] = str(e)
            if abs(virado) == 90 and not andar:
                andar = marcha.medir_andar(z["pontos_px"], float(z["fps"]), z["tamanho"])
            tudo[f"{nome} {virado}"] = r
            print(nome, virado, json.dumps(r, ensure_ascii=False), flush=True)
    (Path(a.saida) / "nota.json").write_text(json.dumps(tudo, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
