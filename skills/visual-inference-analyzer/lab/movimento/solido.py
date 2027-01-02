"""Dois corpos não ocupam o mesmo lugar: acha partes do boneco que se atravessam e afasta os membros o mínimo possível.

Cada osso é uma caixa (a do boneco de blocos). Partes vizinhas, como coxa e tronco, se encostam por construção e ficam de
fora. `atravessa` mede, `afastar` corrige, `entre_dois` diz a que distância dois personagens podem ficar. Um pixel = 1/16 m.
"""
import numpy as np

import clipe as cl

FOLGA = 0.5              # pixels de bloco (3 cm) que ainda contam como encostar
BRACOS = [(f"antebraco_{l}", o) for l in "de" for o in ("corpo", "cabeca", "coxa_d", "coxa_e", "canela_d", "canela_e")]
PARES = [*BRACOS, ("braco_d", "cabeca"), ("braco_e", "cabeca"), ("antebraco_d", "antebraco_e"), ("antebraco_d", "braco_e"),
         ("antebraco_e", "braco_d"), ("canela_d", "canela_e"), ("canela_d", "coxa_e"), ("canela_e", "coxa_d")]
OSSOS = sorted({o for p in PARES for o in p} | {"corpo", "coxa_d", "coxa_e"})
# quem se mexe para desfazer: o braço inteiro; na perna, só abrir
LIVRES = {"braco": (("braco", "frente"), ("braco", "abre"), ("braco", "gira"), ("cotovelo", "dobra")), "perna": (("perna", "abre"),)}


def caixas(pose):
    """{osso: (centro, eixos em colunas, meias medidas)}."""
    import minecraft as mc
    P, sai = mc.montar(*pose), {}
    for o in OSSOS:
        origem, tamanho = (np.array(x, float) for x in mc.OSSOS[o][2])
        r, p = P[o]
        sai[o] = (p + r @ (origem + tamanho / 2 - mc.OSSOS[o][1]), r, tamanho / 2)
    return sai


def penetracao(a, b):
    """Quanto a caixa `a` entra na `b` (0 = separadas): a menor distância que as separa (teorema do eixo separador)."""
    (ca, ra, ma), (cb, rb, mb) = a, b
    t = cb - ca
    if t @ t > (np.linalg.norm(ma) + np.linalg.norm(mb)) ** 2:
        return 0.0
    eixos = np.concatenate([ra.T, rb.T, np.cross(ra.T[:, None], rb.T[None]).reshape(-1, 3)])
    n = np.linalg.norm(eixos, axis=1)
    eixos = eixos[n > 1e-6] / n[n > 1e-6, None]
    sobra = np.abs(eixos @ ra) @ ma + np.abs(eixos @ rb) @ mb - np.abs(eixos @ t)
    return max(0.0, float(sobra.min()))


def atravessa(v, pares=PARES):
    """{(osso, osso): pixels} dos pares que passam da folga nesta pose (vetor de curvas)."""
    c = caixas(cl.para_rotacoes(v))
    d = {p: penetracao(c[p[0]], c[p[1]]) for p in pares}
    return {p: x for p, x in d.items() if x > FOLGA}


def _membro(osso):
    parte, lado = osso.rsplit("_", 1)
    return ("braco" if "braco" in parte else "perna"), lado


def _custo(v, colunas, x, pares):
    w = v.copy()
    w[colunas] += x
    c = caixas(cl.para_rotacoes(w))
    return sum(max(0.0, penetracao(c[a], c[b]) - FOLGA * 0.5) ** 2 for a, b in pares) + 0.0008 * float(x @ x)


def _desviar(v, colunas, limites, pares, x):
    """Menor mudança dos ângulos livres que desfaz a colisão: busca por coordenada, partindo da correção vizinha."""
    melhor = _custo(v, colunas, x, pares)
    for passo in (16.0, 8.0, 4.0, 2.0):
        mudou = True
        while mudou:
            mudou = False
            for i in range(len(colunas)):
                for s in (passo, -passo):
                    y = x.copy()
                    y[i] = np.clip(v[colunas[i]] + y[i] + s, *limites[i]) - v[colunas[i]]
                    c = _custo(v, colunas, y, pares)
                    if c < melhor - 1e-6:
                        x, melhor, mudou = y, c, True
    return x


def afastar(curvas, fps, ciclo=False, mexe=None):
    """(curvas sem atravessar, {par: (pior antes, pior depois)}). A correção é alisada no tempo: o membro desvia, não pula.

    `mexe` = {(membro, lado)} que podem se mover; sem ele, todos."""
    v = np.array(curvas, float)
    F = len(v)
    antes = [atravessa(x) for x in v]
    grupos = sorted({_membro(p[0]) for a in antes for p in a})
    for membro, lado in grupos:
        if mexe and (membro, lado) not in mexe:
            continue
        nomes = [(f"{j}_{lado}", a) for j, a in LIVRES[membro]]
        col = np.array([cl.COLUNA[n] for n in nomes])
        lim = [cl.LIMITES[j.split("_")[0]][a] for j, a in nomes]
        meus = [p for p in PARES if any(_membro(o) == (membro, lado) for o in p if o not in ("corpo", "cabeca"))]
        for _ in range(3):
            delta, x = np.zeros((F, len(col))), np.zeros(len(col))
            ruins = [k for k in range(F) if atravessa(v[k], meus)]
            if not ruins:
                break
            for k in ruins:
                x = delta[k] = _desviar(v[k], col, lim, meus, x if k - 1 in ruins else np.zeros(len(col)))
            # espalha para os vizinhos: o desvio começa antes e termina depois da colisão
            s = max(1.0, fps * 0.05)
            g = np.exp(-0.5 * (np.arange(-int(3 * s), int(3 * s) + 1) / s) ** 2)
            indice = (np.arange(F)[:, None] + np.arange(-int(3 * s), int(3 * s) + 1))
            indice = indice % F if ciclo else np.clip(indice, 0, F - 1)
            usado = np.abs(delta).sum(1) > 0
            peso = (g * usado[indice]).sum(1)
            media = (g[:, None] * delta[indice]).sum(1) / np.maximum(peso, 1e-9)[:, None]
            forca = np.minimum(1.0, (g * usado[indice]).max(1))[:, None]
            v[:, col] = np.clip(v[:, col] + media * forca, [l[0] for l in lim], [l[1] for l in lim])
    depois = [atravessa(x) for x in v]
    pior = lambda l, p: round(max((a.get(p, 0.0) for a in l), default=0.0), 1)
    return v, {p: (pior(antes, p), pior(depois, p)) for p in PARES if pior(antes, p) or pior(depois, p)}


def conferir(clipe, fps=30):
    """{par: (pixels no pior instante, t)} de um clipe inteiro."""
    sai = {}
    for t in np.arange(0, clipe["duracao_s"], 1 / fps):
        for p, x in atravessa(cl.avaliar(clipe, t)[0]).items():
            if x > sai.get(p, (0,))[0]:
                sai[p] = (round(x, 1), round(float(t), 2))
    return sai


def entre_dois(a, b, fps=20):
    """Dois personagens frente a frente, `a` agindo sobre `b`: {"toca_ate_m", "atravessa_abaixo_de_m"} entre os centros.

    Entre os dois valores o golpe encosta sem passar por dentro. None se não chega a tocar."""
    corpos = ("corpo", "cabeca", "coxa_d", "coxa_e")
    vira = np.diag((-1.0, 1.0, -1.0))
    cenas = []
    for t in np.arange(0, a["duracao_s"], 1 / fps):
        ca = caixas(cl.para_rotacoes(cl.avaliar(a, t)[0]))
        cb = {o: (vira @ c, vira @ r, m) for o, (c, r, m) in caixas(cl.para_rotacoes(cl.avaliar(b, t)[0])).items() if o in corpos}
        cenas.append((ca, cb))

    def fundo(d):
        z = np.array([0, 0, -d * 16.0])
        return max(penetracao(x, (c + z, r, m)) for ca, cb in cenas for x in ca.values() for c, r, m in cb.values())
    ds = np.arange(0.2, 2.01, 0.05)
    f = np.array([fundo(d) for d in ds])
    if not (f > 0).any():
        return None
    return {"toca_ate_m": round(float(ds[f > 0][-1]), 2), "atravessa_abaixo_de_m": round(float(ds[f > 2.0][-1]) + 0.05, 2) if (f > 2.0).any() else 0.0}


# ---------------------------------------------------------------- o pé apoiado não desliza

PISA = 0.6               # pixels de bloco acima do chão em que o pé ainda conta como apoiado


def _solas(v):
    """(F, 2, 4, 3) cantos da sola direita e esquerda, e (F, 2, 3) os quadris, em pixels."""
    import minecraft as mc
    s, q = np.zeros((len(v), 2, 4, 3)), np.zeros((len(v), 2, 3))
    for k, x in enumerate(v):
        P = mc.montar(*cl.para_rotacoes(x))
        for i, l in enumerate("de"):
            s[k, i], q[k, i] = mc.cantos(P, f"canela_{l}")[[0, 1, 4, 5]], P[f"coxa_{l}"][1]
    return s, q


def escorrega(v, dura, vel):
    """(cm por passo que o canto apoiado desliza, m/s que o chão teria de andar para ele não deslizar). Ciclo de uma
    passada. Segue o mesmo canto de um quadro ao outro: o pé rolar do calcanhar à ponta não conta."""
    s, _ = _solas(v)
    dt = dura / len(v)
    anda = (np.roll(s, -1, 0) - s)[..., 2] / dt / 16
    quem = s.reshape(len(v), 8, 3)[:, :, 1].argmin(1)                 # o canto mais baixo dos dois pés
    chao = s.reshape(len(v), 8, 3)[np.arange(len(v)), quem, 1] < PISA
    a = anda.reshape(len(v), 8)[np.arange(len(v)), quem][chao]
    if not len(a):
        return None, 0.0
    return round(float(np.abs(a - vel).sum() * dt / 2) * 100, 1), float(np.median(a))


def prender_pes(curvas, dura, vel, voltas=12):
    """As curvas de um ciclo de andar com o pé apoiado preso ao chão que passa a `vel` m/s: só a coxa muda."""
    v = np.array(curvas, float)
    F = len(v)
    t = np.arange(F) * dura / F
    for _ in range(voltas):
        s, q = _solas(v)
        for i, l in enumerate("de"):
            toca = s[:, i, :, 1].min(1) < PISA
            if not toca.any() or toca.all():
                continue
            inicio = next(k for k in range(F) if toca[k] and not toca[k - 1])
            ordem = [(inicio + k) % F for k in range(F)]
            erro, trecho = np.zeros(F), []
            for k in [*ordem, None]:
                if k is not None and toca[k]:
                    trecho.append(k)
                elif trecho:
                    z = s[trecho, i, :, 2].mean(1)
                    tt = t[trecho[0]] + np.arange(len(trecho)) * dura / F
                    alvo = vel * 16 * (tt - tt.mean()) + np.median(z)
                    erro[trecho] = np.degrees((z - alvo) / np.maximum(np.linalg.norm(q[trecho, i] - s[trecho, i].mean(1), axis=1), 4))
                    trecho = []
            ks = np.nonzero(toca)[0]
            cheio = np.interp(np.arange(F), np.concatenate((ks - F, ks, ks + F)), np.tile(erro[ks], 3))
            n = np.array([1, 2, 3, 2, 1]) / 9
            cheio = np.convolve(np.concatenate((cheio[-2:], cheio, cheio[:2])), n, "valid")
            c = cl.COLUNA[f"perna_{l}", "frente"]
            v[:, c] = np.clip(v[:, c] + 0.7 * cheio, *cl.LIMITES["perna"]["frente"])
    return v
