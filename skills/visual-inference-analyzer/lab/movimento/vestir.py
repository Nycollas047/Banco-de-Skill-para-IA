"""Roupa larga e luz ruim para as provas de resposta conhecida: o corpo por baixo continua exatamente onde estava.

    larga   calça de boca larga e camiseta folgada, com dobras e atraso do tecido
    manto   casaco comprido que junta as duas pernas até o meio da canela

É geometria simples, não simulação de tecido: serve para esconder o contorno e as juntas de um jeito medido.
"""
import numpy as np

import mao3d

ROUPAS, LUZES = ("larga", "manto"), ("escura", "contraluz")
CORES = {"camisa": (150, 84, 92), "calca": (62, 62, 70), "manto": (58, 50, 62)}


def _eixo(p, pontos):
    """(ponto mais próximo na linha quebrada `pontos`, quanto andou nela de 0 a 1) para cada linha de p."""
    d2, melhor, anda = np.full(len(p), np.inf), np.zeros_like(p), np.zeros(len(p))
    for i, (a, b) in enumerate(zip(pontos[:-1], pontos[1:])):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        q = a + t[:, None] * (b - a)
        e = ((p - q) ** 2).sum(1)
        m = e < d2
        d2[m], melhor[m], anda[m] = e[m], q[m], (i + t[m]) / (len(pontos) - 1)
    return melhor, anda


def _inflar(p, onde, pontos, folga):
    q, s = _eixo(p[onde], pontos)
    fora = p[onde] - q
    r = np.maximum(np.linalg.norm(fora, axis=1), 1e-6)
    dobra = 1 + 0.25 * np.sin(5 * np.arctan2(fora[:, 0], fora[:, 2]) + 9 * s)
    p[onde] += fora / r[:, None] * (folga(s) * dobra)[:, None]
    return s


def vestir(c, curvas, antes, tipo):
    """(vértices, quads extras, cor de cada quad da roupa, cor dos extras). `antes` = a pose de uns 70 ms atrás, de onde o tecido ainda vem vindo."""
    from corpo3d import N, OSSOS
    p, T = c.deformar(curvas), c.posar(curvas)[1]
    velho, T0 = c.deformar(antes), c.posar(antes)[1]
    soma = lambda nomes: c.pesos[:, [N[n] for n in OSSOS if n.startswith(nomes)]].sum(1)
    quads = c.pecas["corpo"][0][1]
    atraso = (velho - T0[N["pelvis"]]) - (p - T[N["pelvis"]])              # no referencial do quadril
    q = lambda *n: [T[N[x]] for x in n]
    perna = np.zeros(len(p), bool)
    for s in "lr":
        k = np.nonzero(soma((f"thigh_{s}", f"calf_{s}")) > 0.5)[0]
        perna[k] = True
        anda = _inflar(p, k, q(f"thigh_{s}", f"calf_{s}", f"foot_{s}"), lambda s: 0.012 + 0.055 * s)
        p[k] += atraso[k] * (0.5 * anda)[:, None]
        k = np.nonzero(soma((f"upperarm_{s}",)) > 0.5)[0]
        _inflar(p, k, q(f"upperarm_{s}", f"lowerarm_{s}"), lambda s: 0.02 + 0.03 * s)
    tronco = np.nonzero(soma(("spine", "pelvis", "clavicle")) > 0.6)[0]
    _inflar(p, tronco, q("pelvis", "spine_02", "neck_01"), lambda s: 0.035 - 0.025 * s)
    pele = (soma(("lowerarm", "hand", "foot", "ball")) > 0.5)[quads].mean(1) > 0.5
    cor = np.where(pele[:, None], c.cores["pele"], np.where((perna[quads].mean(1) > 0.5)[:, None], CORES["calca"], CORES["camisa"])).astype(float)
    if tipo != "manto":
        return p, np.zeros((0, 4), int), cor, np.zeros((0, 3))
    cor[~pele] = CORES["manto"]
    ang, aneis = np.linspace(0, 2 * np.pi, 36, endpoint=False), []
    direcao = np.column_stack((np.cos(ang), np.sin(ang)))
    topo = T[N["pelvis"], 1] + 0.08
    for u in np.linspace(0, 1, 9):
        y = topo + u * (0.3 - topo)
        centros = []
        for osso in (T, T0):                                              # onde cada perna está nesta altura, agora e há 70 ms
            linha = lambda s: osso[[N[f"thigh_{s}"], N[f"calf_{s}"], N[f"foot_{s}"]]] - osso[N["pelvis"]] * (1, 0, 1) + T[N["pelvis"]] * (1, 0, 1)
            centros.append([np.array([np.interp(-y, -l[:, 1], l[:, e]) for e in (0, 2)]) for l in map(linha, "lr")])
        k = np.array(centros[0]) * (1 - 0.5 * u) + np.array(centros[1]) * 0.5 * u
        quem = (direcao @ k.T).argmax(1)
        raio = (0.11 + 0.07 * u) * (1 + 0.05 * np.sin(6 * ang + 4 * u))
        xz = k[quem] + direcao * raio[:, None]
        aneis.append(np.column_stack((xz[:, 0], np.full(36, y), xz[:, 1])))
    n, a = len(p), np.arange(36)
    b = (a + 1) % 36
    faces = np.vstack([np.column_stack((n + 36 * i + a, n + 36 * i + b, n + 36 * (i + 1) + b, n + 36 * (i + 1) + a)) for i in range(8)])
    v = np.vstack(aneis)
    return np.vstack((p, v, v)), np.vstack((faces, faces[:, ::-1] + len(v))), cor, np.repeat(np.array([CORES["manto"]], float), 2 * len(faces), 0)


def iluminar_mal(im, tipo, quadro):
    """A mesma imagem com pouca luz (ruído de ISO alto) ou com uma claridade forte por trás da pessoa, que fica quase preta."""
    import io

    from PIL import Image
    r, x = np.random.default_rng(1000 + quadro), (im.astype(float) / 255) ** 2.2
    if tipo == "escura":
        x *= 0.035
    else:
        h, w = im.shape[:2]
        gy, gx = np.mgrid[:h, :w]
        brilho = 0.9 * np.exp(-(((gx - w / 2) / (0.35 * w)) ** 2 + ((gy - 0.35 * h) / (0.5 * h)) ** 2))
        x = x * 0.05 + (brilho * (im.std(2) < 1))[..., None]               # o cenário da prova é cinza: só ele acende
    x = x + r.normal(0, 1, x.shape) * np.sqrt(np.maximum(x, 0) * 0.0006 + 0.000004)
    im = Image.fromarray((np.clip(x, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=35)                                         # o celular borra o que o ruído não deixou ver
    return np.asarray(Image.open(b).convert("RGB"))
