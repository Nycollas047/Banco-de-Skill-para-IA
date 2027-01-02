"""Braços e pernas como no ragdoll: dois ossos de tamanho fixo pendurados no ombro ou no quadril, com limites, peso e inércia, puxados pela imagem.

    junta do meio e ponta na imagem ─► o membro que passa por elas, no clipe inteiro de uma vez ─► ângulos
              (medido)                ▲ osso não estica · junta não passa do limite · membro solto pende · massa não muda de velocidade de repente

Do ragdoll vem o CORPO (ossos, limites, peso), não a queda: um ragdoll puro cai, porque ninguém está movendo os músculos. Aqui quem move é o vídeo.
O que a imagem não mostra (profundidade) sai do membro que menos força faria. O 3D do modelo de pontos entra só como palpite fraco.
"""
from typing import NamedTuple

import numpy as np


class Membro(NamedTuple):
    juntas: tuple                            # pontos do lado esquerdo: raiz, meio, ponta (o direito é +1)
    dobra: int                               # +1 dobra para a frente (cotovelo), -1 para trás (joelho)
    comum: tuple                             # tamanho dos dois ossos em troncos (ombro ao quadril): de gente em geral
    faixa: tuple                             # e até onde variam
    solto: np.ndarray                        # frente, abre, gira, dobra do membro largado, em graus
    folga: np.ndarray                        # quanto sair disso custa 1
    teto: np.ndarray                         # dali em diante sair mais quase não custa: erguer de propósito também existe
    atras: float                             # graus para trás sem forçar
    acelera: np.ndarray                      # graus/s² de um gesto comum
    limite: np.ndarray
    partidas: tuple                          # de quantos graus à frente a procura começa


BRACO = Membro((11, 13, 15), 1, (0.56, 0.49), ((0.44, 0.70), (0.42, 0.62)), np.array([0.0, 6.0, 0.0, 14.0]), np.array([70.0, 18.0, 25.0, 60.0]),
               np.array([9.0, 2.0, 2.0, 9.0]), 30.0, np.array([1500.0, 500.0, 500.0, 1500.0]),
               np.array([(-65.0, 185), (-45, 175), (-100, 100), (0, 150)]), (0.0, 60.0, 120.0))
PERNA = Membro((23, 25, 27), -1, (0.78, 0.78), ((0.62, 0.98), (0.60, 0.95)), np.array([0.0, 3.0, 0.0, 6.0]), np.array([60.0, 14.0, 12.0, 60.0]),
               np.array([9.0, 2.0, 2.0, 9.0]), 20.0, np.array([1500.0, 500.0, 500.0, 2000.0]),
               np.array([(-45.0, 120), (-25, 60), (-45, 50), (0, 145)]), (0.0, 50.0))
PROPORCAO = 0.06                             # quanto o tamanho do osso varia de pessoa para pessoa
VE, CHUTA = 0.05, 0.5                        # erro do ponto na imagem e da profundidade do modelo, em troncos


def _direcoes(x, lado, dobra=1):
    """(…, 3) dos dois ossos no eixo do peito (ou da bacia) (y para cima, frente = -z), de ângulos em graus (…, 4)."""
    a, c, b, d = (np.radians(x[..., i]) for i in range(4))                  # frente, abre, gira, dobra
    b, c = -lado * b, lado * c
    ca, sa, cb, sb, cc, sc = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(c), np.sin(c)

    def gira(y, z):                                                          # Rz · Ry · Rx aplicado a (0, y, z)
        y1, z1 = ca * y - sa * z, sa * y + ca * z
        x2, z2 = sb * z1, cb * z1
        return np.stack((cc * x2 - sc * y1, sc * x2 + cc * y1, z2), -1)
    um = np.ones_like(a)
    return gira(-um, 0 * um), gira(-np.cos(d), -dobra * np.sin(d))


def tamanhos(px, pesos, escala, m=BRACO):
    """Candidatos a tamanho dos dois ossos da pessoa em troncos, do que se vê deles dos dois lados; quem escolhe é o encaixe.

    Comprido demais, o braço parado parece apontar para a câmera; curto demais, não alcança o punho."""
    sai = []
    for (a, b), comum, (lo, hi) in zip((m.juntas[:2], m.juntas[1:]), m.comum, m.faixa):
        l = [(np.linalg.norm(px[:, b + i] - px[:, a + i], axis=1) / escala)[v] for i in (0, 1) if (v := pesos[:, [a + i, b + i]].min(1) > 0).sum() >= 8]
        melhor = max(l, key=np.median) if l else None                       # o lado que aparece mais inteiro
        sai.append([float(np.clip(np.percentile(melhor, q), lo, hi)) for q in (50, 70, 90)] if melhor is not None else [comum] * 3)
    return sorted({*zip(*sai), m.comum})


def _cede(r, teto):
    """Puxão que enfraquece longe do repouso: ao quadrado vale teto·ln(1 + r²/teto)."""
    return np.sign(r) * np.sqrt(teto * np.log1p(r ** 2 / teto))


def _encaixar(peito, cot, pun, fundo, w, fps, lado, x0, ossos, m=BRACO, voltas=25):
    """Gauss-Newton no clipe inteiro. cot, pun (F, 2) em troncos a partir do ombro e do cotovelo, eixo do boneco; fundo (F, 2) palpites de z."""
    F, x = len(peito), np.array(x0, float)
    D2 = np.zeros((max(F - 2, 0), F))
    for i in range(F - 2):
        D2[i, i:i + 3] = (1, -2, 1)
    H2 = D2.T @ D2
    lisura = np.zeros((4 * F, 4 * F))
    for c in range(4):
        lisura[c::4, c::4] = H2 * (fps * fps / m.acelera[c]) ** 2

    def sobra(x):
        u, v = _direcoes(x, lado, m.dobra)
        u, v = np.einsum("fij,fj->fi", peito, u) * ossos[0], np.einsum("fij,fj->fi", peito, v) * ossos[1]
        r = np.concatenate(((u[:, :2] - cot) / VE, (v[:, :2] - pun) / VE, (u[:, 2:] - fundo[:, :1]) / CHUTA, (v[:, 2:] - fundo[:, 1:]) / CHUTA), 1)
        fora = np.maximum(m.limite[:, 0] - x, 0) - np.maximum(x - m.limite[:, 1], 0)
        return r, np.concatenate((_cede((x - m.solto) / m.folga, m.teto), fora / 3, np.maximum(-m.atras - x[:, :1], 0) / 8), 1)

    def custo(x):
        r, p = sobra(x)
        return (np.log1p(r[:, :4] ** 2 / 9) * 9 * w).sum() + (r[:, 4:] ** 2 * w[:, [1, 3]]).sum() + (p ** 2).sum() + x.ravel() @ lisura @ x.ravel()
    atual, freio = custo(x), 1e-2
    for _ in range(voltas):
        r, p = sobra(x)
        J, Jp = np.zeros((F, 6, 4)), np.zeros((F, 9, 4))
        for c in range(4):
            y = x.copy()
            y[:, c] += 0.5
            r1, p1 = sobra(y)
            J[:, :, c], Jp[:, :, c] = (r1 - r) / 0.5, (p1 - p) / 0.5
        peso = np.concatenate((w / (1 + r[:, :4] ** 2 / 9), w[:, [1, 3]]), 1)
        A, g = lisura.copy(), lisura @ x.ravel()
        blocos = np.einsum("fki,fk,fkj->fij", J, peso, J) + np.einsum("fki,fkj->fij", Jp, Jp)
        g += (np.einsum("fki,fk,fk->fi", J, peso, r) + np.einsum("fki,fk->fi", Jp, p)).ravel()
        for f in range(F):
            A[4 * f:4 * f + 4, 4 * f:4 * f + 4] += blocos[f]
        while True:
            y = x - np.linalg.solve(A + freio * np.diag(np.diag(A)), g).reshape(F, 4)
            novo = custo(y)
            if novo < atual or freio > 1e4:
                break
            freio *= 10
        anda, x, atual, freio = atual - novo, (y if novo < atual else x), min(novo, atual), max(freio / 10, 1e-4)
        if anda < 1e-4 * atual:
            break
    return x, atual


def medir(px, pesos, peito, modelo3d, fps, palpite=None, m=BRACO):
    """{"d"/"e": (F, 4) graus (frente, abre, gira, dobra)} e {"d"/"e": custo por quadro}, e o tamanho dos ossos.

    `px` (F, 33, 2) imagem; `pesos` (F, 33); `peito` (F, 3, 3) giro do peito (para pernas, da bacia) no eixo do boneco; `modelo3d` (F, 33, 3) no eixo da câmera."""
    px = np.asarray(px, float)
    tronco = np.linalg.norm(px[:, [11, 12]].mean(1) - px[:, [23, 24]].mean(1), axis=1)
    bom = pesos[:, [11, 12, 23, 24]].min(1) > 0
    if bom.sum() < 4:
        return None
    escala = np.interp(np.arange(len(px)), np.nonzero(bom)[0], tronco[bom])
    escala = np.maximum(np.median(escala), 1) if np.ptp(escala) < 0.3 * np.median(escala) else np.maximum(escala, 1)
    t3 = np.median(np.linalg.norm(modelo3d[:, [11, 12]].mean(1) - modelo3d[:, [23, 24]].mean(1), axis=1))
    dados = {}
    for l, i, lado in (("e", 0, -1), ("d", 1, 1)):
        o, c, p = (j + i for j in m.juntas)
        cot, pun = -(px[:, c] - px[:, o]) / np.reshape(escala, (-1, 1)), -(px[:, p] - px[:, c]) / np.reshape(escala, (-1, 1))
        fundo = np.column_stack((modelo3d[:, c, 2] - modelo3d[:, o, 2], modelo3d[:, p, 2] - modelo3d[:, c, 2])) / t3
        wc, wp = (pesos[:, [o, c]].min(1) > 0).astype(float), (pesos[:, [c, p]].min(1) > 0).astype(float)
        dados[l] = (cot, pun, fundo, np.column_stack((wc, wc, wp, wp)), lado)

    def tentar(ossos, frentes):
        sai = {}
        for l, (cot, pun, fundo, w, lado) in dados.items():
            r = [_encaixar(peito, cot, pun, fundo, w, fps, lado, np.tile((f, m.solto[1], 0.0, 20.0), (len(px), 1)) if np.isscalar(f) else f[l], ossos, m) for f in frentes]
            sai[l] = min(r, key=lambda x: x[1])
        return sai
    ossos = min(tamanhos(px, pesos, escala, m), key=lambda o: sum(x[1] for x in tentar(o, (0.0,)).values()) / len(px)
                + sum(((a / b - 1) / PROPORCAO) ** 2 for a, b in zip(o, m.comum)))
    feito = tentar(ossos, m.partidas + ((palpite,) if palpite else ()))
    return {l: x[0] for l, x in feito.items()}, {l: x[1] / len(px) for l, x in feito.items()}, ossos

