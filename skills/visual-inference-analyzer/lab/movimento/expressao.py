"""Expressão do rosto: dos 468 pontos às curvas do clipe (boca, olhos, sobrancelhas, nariz). EXPERIMENTAL.

    manequim com UMA expressão conhecida ─► rastreador ─► quanto cada ponto andou = a "assinatura" dela   (base)
    rosto do vídeo − o mesmo rosto neutro ─► mistura de assinaturas que melhor explica ─► curvas de 0 a 1

A base é medida com o mesmo rastreador que lê o vídeo, então o que ele exagera ou não enxerga já está descontado. O que sai
é movimento ("a sobrancelha esquerda desceu"), não emoção nem identidade.

O rosto neutro decide tudo: sem um instante relaxado (`neutro_s`), ele é estimado pelos quadros mais calmos, e quem passa
o vídeo inteiro de testa franzida sai com a testa relaxada.
"""
from pathlib import Path

import numpy as np

import malha_fina
import rosto

CURVAS = (("boca", "abre"), ("boca", "sorri"), ("boca", "bico"), ("boca", "dentes"), ("olho_d", "fecha"), ("olho_e", "fecha"),
          ("sobrancelha_d", "sobe"), ("sobrancelha_e", "sobe"))
# nariz.franze, olhos.arregala, sobrancelha_*.dentro e boca.estica existem no clipe, mas só à mão: no teste com resposta
# conhecida o rastreador não os separou do ruído (correlação abaixo de 0,3)
DOIS_LADOS = {("boca", "sorri"), ("sobrancelha_d", "sobe"), ("sobrancelha_e", "sobe")}      # vão de -1 a 1
# pontos que a expressão quase não mexe: testa, ponte do nariz, têmporas, cantos dos olhos. Nada do queixo nem do maxilar:
# com eles, abrir a boca parecia inclinar a cabeça, e a sobrancelha "descia"
RIGIDOS = (10, 151, 168, 6, 197, 195, 127, 356, 162, 389, 21, 251, 54, 284, 103, 332, 67, 297, 109, 338, 33, 133, 362, 263)
OLHO = {"d": ((33, 133), (246, 161, 160, 159, 158, 157, 173, 7, 163, 144, 145, 153, 154, 155)),
        "e": ((263, 362), (466, 388, 387, 386, 385, 384, 398, 249, 390, 373, 374, 380, 381, 382))}
TESTA = {"d": (70, 63, 105, 66, 107), "e": (300, 293, 334, 296, 336)}        # só a linha de cima: a de baixo desce com a pálpebra
# região: (pontos, pontos de referência dela, curvas que ela resolve, curvas que só entram para não confundir).
# Cada uma por si, senão a boca, que anda dez vezes mais, afoga a sobrancelha.
REGIOES = {
    "boca": ((*malha_fina.LABIOS, 152, 148, 377, 176, 400, 17, 18, 200, 199, 175, 205, 425, 50, 280, 207, 427, 212, 432), (168, 6, 197, 33, 263),
             (("boca", "abre"), ("boca", "sorri"), ("boca", "bico"), ("boca", "dentes")), ()),
    **{f"olho_{l}": (OLHO[l][1], OLHO[l][0], ((f"olho_{l}", "fecha"),), ()) for l in "de"}}
NA_TESTA = (33, 133, 263, 362, 168, 6)
SOBRANCELHA_CHEIA = 0.04           # larguras de rosto que valem 1: uns 6 mm em gente; escolha, não medida da pessoa
ESCURO = 45                        # brilho (0 a 255) do rosto abaixo do qual o rastreador erra a boca (visto em duas cenas)
CALMA = 0.01                       # quanto a conta prefere "nada aconteceu" a uma expressão fraca
POSES = [(v, e) for v in (-24, -12, -6, 0, 6, 12, 24) for e in (-14, -7, 0, 7, 14)]
VERSAO = 9


def normalizar(p):
    """Os 468 pontos sem giro, posição e tamanho: nos eixos do próprio rosto, em larguras de rosto."""
    r = rosto.rotacao_da_cabeca(p)
    q = (p - p[list(RIGIDOS)].mean(0)) @ r
    return q[:468] / max(np.linalg.norm(p[234] - p[454]), 1e-6)


def _ajuste(q, alvo):
    """(giro, escala) que melhor leva os pontos rígidos de `q` aos de `alvo` (linhas × giro)."""
    i = list(RIGIDOS)
    a, b = q[i] - q[i].mean(0), alvo[i] - alvo[i].mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.diag((1, 1, np.sign(np.linalg.det(u @ vt))))
    return u @ d @ vt, float((s * np.diag(d)).sum() / max((a ** 2).sum(), 1e-12))


def encaixar(q, alvo):
    """`q` posto sobre `alvo` pelos pontos rígidos (giro, escala e posição)."""
    g, k = _ajuste(q, alvo)
    i = list(RIGIDOS)
    return (q - q[i].mean(0)) @ g * k + alvo[i].mean(0)


def pose(p, neutro):
    """(virar, erguer) da cabeça só pelos pontos rígidos, comparados aos do rosto de frente `neutro`."""
    return np.array(rosto.angulos_da_cabeca(_ajuste(p[:468], neutro)[0])[:2])


def _termos(virar, erguer):
    a, b = np.asarray(virar, float) / 20, np.asarray(erguer, float) / 20
    return np.stack([a, b, a * a, b * b, a * b], -1)


def fazer_base(modelos, rastreador=None):
    """O que o manequim ensina: {"neutro", "mais", "menos" (curvas, 468, 3), "giro" (5, 468, 3)}. Guardado em modelos/rosto_base.npz.

    `giro` é quanto os pontos de um rosto parado se mexem só porque a cabeça virou: erro do rastreador, a descontar."""
    destino = Path(modelos) / "rosto_base.npz"
    if destino.is_file():
        z = np.load(destino)
        if int(z["versao"]) == VERSAO:
            return {k: z[k] for k in ("neutro", "mais", "menos", "giro")}
    import face3d
    cara, r = face3d.Rosto3D(modelos), rastreador or rosto.Rosto(modelos)

    def ler(curvas, pose):
        l = r.seguir([np.asarray(cara.desenhar(curvas, *pose, tamanho=(640, 640)))])[0]
        return (None, None) if l is None else (l["p"], None)
    lidos = [ler({}, p) for p in POSES]
    if any(n is None for n, _ in lidos):
        raise SystemExit("o rastreador não achou o rosto do manequim: confira os modelos")
    neutro = normalizar(lidos[POSES.index((0, 0))][0])
    lidos = [(p, pose(p, neutro)) for p, _ in lidos]
    pose0 = lidos[POSES.index((0, 0))][1]
    T = _termos(*np.array([a for _, a in lidos]).T)
    T = np.column_stack((np.ones(len(T)), T - T[POSES.index((0, 0))]))      # com constante: a leitura de frente também erra
    D = np.array([(encaixar(normalizar(n), neutro) - neutro).ravel() for n, _ in lidos])
    giro = np.linalg.solve(T.T @ T + 1e-3 * np.eye(6), T.T @ D).reshape(6, 468, 3)[1:]
    perto = [(v, e) for v, e in POSES if abs(v) <= 12 and abs(e) in (0, 7) and v % 12 == 0]
    guia = {"giro": giro, "neutro": neutro}
    parado = {p: deslocar(lidos[POSES.index(p)][0], neutro, pose0, guia) for p in perto}

    def assinatura(curva, x):
        # pelo mesmo caminho do vídeo: a boca aberta engana a inclinação da cabeça, e a assinatura já traz isso
        d = [deslocar(b, neutro, pose0, guia) - parado[p] for p in perto for b in [ler({curva: x}, p)[0]] if b is not None]
        return np.median(d, 0) / abs(x)
    dois = lambda c, s: (assinatura(c, 0.6 * s) + assinatura(c, s)) / 2
    base = {"neutro": neutro, "giro": giro, "mais": np.array([dois(c, 1) for c in CURVAS]),
            "menos": np.array([dois(c, -1) if c in DOIS_LADOS else np.zeros((468, 3)) for c in CURVAS])}
    np.savez(destino, versao=VERSAO, **base)
    return base


def _minimos(A, b, calma, voltas=300):
    """x entre 0 e 1,2 que minimiza |xA − b|² + calma."""
    H, g = A @ A.T, A @ b
    forca = calma * np.diag(H).max()
    x = np.zeros(len(A))
    for _ in range(voltas):
        antes = x.copy()
        for i in range(len(x)):
            x[i] = np.clip((g[i] - H[i] @ x + H[i, i] * x[i]) / (H[i, i] + forca), 0, 1.2)
        if np.abs(x - antes).max() < 1e-4:
            break
    return x


def resolver(d, base, fecha=None):
    """Os valores (um por curva) que melhor explicam o deslocamento `d` (468, 3), região por região, da que mais mexe à que menos mexe.

    `fecha` = {"d", "e"}: pálpebras medidas pela abertura do olho da própria pessoa, que valem mais que a assinatura."""
    valor, d = np.zeros(len(CURVAS)), np.array(d, float)
    for pontos, ancoras, suas, outras in REGIOES.values():
        pega = lambda a: (a[..., list(pontos), :2] - a[..., list(ancoras), :2].mean(-2, keepdims=True))
        linhas, quem = [], []
        for c in (*suas, *outras):                                 # sobra das outras: entra na conta, não no valor
            i = CURVAS.index(c)
            linhas.append(pega(base["mais"][i]).ravel())
            quem.append((i, 1))
            if c in DOIS_LADOS:
                linhas.append(pega(base["menos"][i]).ravel())
                quem.append((i, -1))
        x = _minimos(np.array(linhas), pega(d).ravel(), CALMA)
        if fecha and suas[0][0].startswith("olho_") and np.isfinite(fecha[suas[0][0][-1]]):
            x[:] = fecha[suas[0][0][-1]]
        for (i, s), v in zip(quem, x):                             # o que esta região arrasta sai antes da próxima
            if CURVAS[i] in suas:
                valor[i] += s * v
            d -= v * base["mais" if s > 0 else "menos"][i]
    for l in "de":                                                 # sobrancelha: a altura dela sobre os olhos, direto
        valor[CURVAS.index((f"sobrancelha_{l}", "sobe"))] = np.clip(_altura(d, l) / SOBRANCELHA_CHEIA, -1.2, 1.2)
    return valor


def _altura(d, lado):
    """Quanto a linha de cima da sobrancelha subiu em relação aos olhos. A assinatura inteira não serve: o rastreador quase
    não vê a sobrancelha descer no manequim, e a conta aumentava ruído até virar "testa franzida"."""
    return float(d[list(NA_TESTA), 1].mean() - d[list(TESTA[lado]), 1].mean())


def deslocar(p, neutro, pose_neutra, base):
    """Quanto cada ponto andou em relação ao neutro da pessoa, já sem o que o giro da cabeça causa no rastreador."""
    d = encaixar(normalizar(p), neutro) - neutro
    return d - np.tensordot(_termos(*pose(p, base["neutro"])) - _termos(*pose_neutra), base["giro"], 1)


def quadros_calmos(medidas, fps):
    """Índices para estimar o neutro: olhos abertos e boca quieta e fechada."""
    bons = [k for k, m in enumerate(medidas) if m and np.isfinite(m["boca_aberta"]) and np.isfinite(m["olho_d"])]
    if not bons:
        return []
    boca = np.array([medidas[k]["boca_aberta"] for k in bons])
    olho = np.array([(medidas[k]["olho_d"] + medidas[k]["olho_e"]) / 2 for k in bons])
    testa = np.array([(medidas[k]["sobrancelha_d"] + medidas[k]["sobrancelha_e"]) / 2 for k in bons])
    nota = boca / 0.1 + np.abs(olho - np.percentile(olho, 65)) / 0.05 + np.abs(testa - np.median(testa)) / 0.02
    return [bons[i] for i in np.argsort(nota)[:max(3, len(bons) // 8)]]


def extrair(leituras, medidas, fps, base, neutro_s=None, palpebras=None):
    """({curva: (F,)} com NaN onde não deu, relato)."""
    import estabilidade
    F = len(leituras)
    if neutro_s is None:
        calmos = quadros_calmos(medidas, fps)
    else:
        k = int(round(neutro_s * fps))
        calmos = [i for i in range(max(0, k - 3), min(F, k + 4)) if medidas[i] and not medidas[i]["perfil"]]
    if not calmos:
        return {c: np.full(F, np.nan) for c in CURVAS}, {"neutro": None}
    alvo = normalizar(leituras[calmos[0]]["p"])
    neutro = np.median([encaixar(normalizar(leituras[k]["p"]), alvo) for k in calmos], 0)
    pose_neutra = np.median([pose(leituras[k]["p"], base["neutro"]) for k in calmos], 0)
    saida = np.full((F, len(CURVAS)), np.nan)
    for k, (l, m) in enumerate(zip(leituras, medidas)):
        if not l or m["perfil"] or m["cortado"]:
            continue
        d = deslocar(l["p"], neutro, pose_neutra, base)
        x = resolver(d, base, {l: palpebras[l][k] for l in "de"} if palpebras else None)
        saida[k] = x
    curvas = {}
    for i, c in enumerate(CURVAS):
        v = rosto._preencher(saida[:, i], int(round(0.2 * fps)))
        ok = np.nonzero(np.isfinite(v))[0]
        for t in np.split(ok, np.nonzero(np.diff(ok) > 1)[0] + 1):
            if len(t) >= 5:
                v[t] = estabilidade._savitzky(v[t], 5, 2)
        curvas[c] = np.clip(v, -1 if c in DOIS_LADOS else 0, 1)
    return curvas, {"neutro": "escolhido" if neutro_s is not None else "estimado", "quadros_do_neutro": [int(k) for k in calmos]}
