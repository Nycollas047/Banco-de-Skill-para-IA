"""Cabeça como objeto rígido: onde ela está e para onde aponta, também de perfil.

O mesmo princípio do rastreio de objeto do VFX: a forma do objeto é conhecida, então poucos pontos 2D já dizem a posição e o giro dele.
Orelhas, olhos, nariz e boca não mudam de lugar entre si; quem vê uma orelha e o nariz sabe onde a outra orelha está.

    pontos do rosto na imagem ─► giro que melhor encaixa a cabeça rígida ─► orelha escondida, giro e lugar da cabeça
                                  (o quadro vizinho desempata)

Usa só a imagem (2D). A profundidade que o modelo de pontos chuta não entra: era ela que errava de perfil.
"""
import functools

import numpy as np

# Cabeça em metros, no eixo da câmera (x direita, y baixo, z para longe), de frente para a câmera: nariz, olho e (3), olho d (3), orelhas e/d, boca e/d.
# Aprendida com o próprio modelo de pontos num manequim de giro conhecido (ver HISTORICO.md), para combinar com o que ele marca.
FORMA = np.array([[-0.001, 0.014, -0.034], [0.011, -0.016, -0.012], [0.016, -0.017, -0.009], [0.022, -0.016, -0.005], [-0.009, -0.017, -0.009], [-0.014, -0.018, -0.003], [-0.02, -0.019, 0.003], [0.035, -0.002, 0.041], [-0.038, -0.007, 0.053], [0.014, 0.049, -0.015], [-0.013, 0.047, -0.013]])
PASSO = 12.0


def girar(virar, erguer, tombar):
    """(…, 3, 3), câmera: virar + = nariz para a direita da imagem; erguer + = queixo para cima; tombar + = topo para a direita da imagem."""
    a, b, c = (np.radians(np.asarray(x, float)) for x in (virar, erguer, tombar))
    o, u = np.zeros_like(a), np.ones_like(a)
    m = lambda *l: np.stack([np.stack(x, -1) for x in l], -2)
    Z = m((np.cos(c), -np.sin(c), o), (np.sin(c), np.cos(c), o), (o, o, u))
    Y = m((np.cos(a), o, -np.sin(a)), (o, u, o), (np.sin(a), o, np.cos(a)))
    X = m((u, o, o), (o, np.cos(b), np.sin(b)), (o, -np.sin(b), np.cos(b)))
    return Z @ Y @ X


def olhar(R):
    """(…, 3) para onde o nariz aponta, no eixo da câmera."""
    return -R[..., :, 2]


@functools.lru_cache(maxsize=1)
def _grade():
    v, e, t = np.meshgrid(np.arange(-180, 180, PASSO), np.arange(-60, 61, PASSO), np.arange(-48, 49, PASSO), indexing="ij")
    return girar(v.ravel(), e.ravel(), t.ravel())


def _exp(w):
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    K = np.zeros((*w.shape[:-1], 3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    a = np.maximum(a, 1e-9)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def _sobra(R, p, w, s, X):
    """(…, 11, 2) entre o que se vê e a cabeça rígida, já com o melhor deslocamento."""
    q = s * np.einsum("...ij,kj->...ki", R[..., :2, :], X)
    d = p - q
    return d - (d * w[..., None]).sum(-2, keepdims=True) / np.maximum(w.sum(-1), 1e-9)[..., None, None], q


def encaixar(px, pesos, escala=None, forma=None, suave=2.0):
    """(R (F,3,3), escala px/m, sobra px (F,)). `pesos` (F, 11): 0 = fora do quadro. Sem escala, a que melhor encaixa no vídeo todo."""
    X = FORMA if forma is None else forma
    p, w, G = np.asarray(px, float), np.asarray(pesos, float), _grade()
    ok = w.sum(1) >= 5
    if not ok.any():
        raise ValueError("a cabeça não aparece em nenhum quadro")

    def custo(s, ks):
        sai = np.zeros((len(ks), len(G)))
        q = s * np.einsum("gij,kj->gki", G[:, :2], X)
        for i, k in enumerate(ks):
            d = p[k][None] - q
            d = d - (d * w[k][None, :, None]).sum(1, keepdims=True) / w[k].sum()
            r = np.linalg.norm(d, axis=2) / (0.02 * s)                             # em unidades do erro normal do ponto (2 cm)
            sai[i] = (w[k] * r ** 2 / (1 + r ** 2 / 4)).sum(1)
        return sai
    bons = np.where(ok)[0]
    if escala is None:
        am = bons[np.linspace(0, len(bons) - 1, min(len(bons), 24)).astype(int)]
        bruto = np.median([np.linalg.norm(p[k] - p[k].mean(0), axis=1).mean() for k in am]) / np.linalg.norm(X - X.mean(0), axis=1).mean()
        tenta = bruto * np.geomspace(0.8, 1.9, 14)
        # a sobra em pixels, não em centímetros: senão a cabeça maior sempre ganha
        escala = float(tenta[np.argmin([custo(s, am).min(1).mean() * s ** 2 for s in tenta])])
    C = custo(escala, bons)
    passo = np.degrees(np.arccos(np.clip((np.einsum("aij,bij->ab", G, G) - 1) / 2, -1, 1)))
    troca = suave * (passo / PASSO) ** 2 / 4
    troca = np.minimum(troca, 40)
    acum, de = C[0], []
    for i in range(1, len(bons)):
        t = acum[:, None] + troca / (bons[i] - bons[i - 1])
        de.append(t.argmin(0))
        acum = t.min(0) + C[i]
    cam = [int(acum.argmin())]
    for d in reversed(de):
        cam.append(int(d[cam[-1]]))
    R, pb, wb = G[cam[::-1]].copy(), p[bons], w[bons]
    for _ in range(12):                                                            # afina cada quadro a partir da grade
        r, q = _sobra(R, pb, wb, escala, X)
        peso = wb / (1 + (np.linalg.norm(r, axis=2) / (0.04 * escala)) ** 2) ** 2
        r, _ = _sobra(R, pb, peso, escala, X)
        Y = escala * np.einsum("nij,kj->nki", R, X)
        Y = Y - (Y * peso[..., None]).sum(1, keepdims=True) / peso.sum(1)[:, None, None]
        z = np.zeros(Y.shape[:2])
        J = np.stack((np.stack((z, Y[..., 2], -Y[..., 1]), -1), np.stack((-Y[..., 2], z, Y[..., 0]), -1)), 2)     # d(giro)/dw = w × Y
        A = np.einsum("nkai,nk,nkaj->nij", J, peso, J) + np.eye(3) * (0.02 * escala) ** 2
        b = np.einsum("nkai,nk,nka->ni", J, peso, r)
        R = _exp(np.linalg.solve(A, b[..., None])[..., 0]) @ R
    return bons, R, escala, np.median(np.linalg.norm(_sobra(R, pb, wb, escala, X)[0], axis=2), 1)


def _log(R):
    a = np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
    w = np.stack((R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]), -1)
    return w * (a / (2 * np.sin(np.clip(a, 1e-6, np.pi - 1e-3))))[..., None]


def no_quadro(px, tamanho, margem=0.01):
    """(F, 11): 1 onde o ponto do rosto cai dentro da imagem. Fora dela o modelo de pontos inventa."""
    m = margem * max(tamanho)
    x, y = px[:, :11, 0], px[:, :11, 1]
    return ((x > m) & (x < tamanho[0] - m) & (y > m) & (y < tamanho[1] - m)).astype(float)


ENCOLHE = 0.65                                                              # quanto do subir e descer da cabeça sobra nos pontos do modelo


def _virar_erguer(R):
    n = olhar(R)
    return np.arctan2(n[:, 0], -n[:, 2]), np.arcsin(np.clip(-n[:, 1], -1, 1))


def erguer_de_volta(R, neutro):
    """Os pontos puxam a cabeça para a altura do horizonte; aqui o subir e descer volta ao tamanho medido na prova. `neutro` em radianos."""
    v, e = _virar_erguer(R)
    certo = np.clip((e - neutro) / ENCOLHE, -1.2, 1.2)
    return _exp(-np.stack((np.cos(v), 0 * v, np.sin(v)), 1) * (certo - e)[:, None]) @ R


def com_rede(R, U, duvida, quadro, fps):
    """Orelhas corrigidas pelos quadros em que a rede é de confiança: (R, âncoras). Longe de uma âncora a correção some em 0,2 s."""
    vira = np.abs(np.degrees(_virar_erguer(U)[0]))
    longe = np.degrees(np.arccos(np.clip((olhar(R) * olhar(U)).sum(1), -1, 1)))       # de costas a rede às vezes diz "de frente"
    A = (duvida < 7) & (vira < 80) & (longe < 45)
    k = np.where(A)[0]
    if len(k) < 3:
        return R, np.zeros(len(R), bool)
    if len(k) >= 8:
        # cada rosto tem um "reto" diferente (testa, óculos, cabelo): os quadros bons dizem qual é o desta pessoa.
        # Sem eles não dá para esticar o subir e descer: numa pessoa real, esticar em volta do reto errado piorou.
        neutro = np.median(_virar_erguer(R)[1][k] - ENCOLHE * _virar_erguer(U)[1][k])
        R = erguer_de_volta(R, float(np.clip(neutro, -0.35, 0.35)))
    D = _log(np.swapaxes(R[k], 1, 2) @ U[k])
    t = np.asarray(quadro) / fps
    D = np.stack([np.interp(t, t[k], D[:, c]) for c in range(3)], 1)
    perto = np.abs(t[:, None] - t[k][None]).min(1)
    return R @ _exp(D * np.exp(-perto / 0.2)[:, None]), A


def pelo_video(px, tamanho, corpo, bons=None, rede=None, fps=30.0):
    """Giro da cabeça em todos os quadros, no eixo da câmera: (R (F,3,3), como (F,), relato).

    `corpo` (F,3,3) = giro do peito no mesmo eixo. como: 2 = âncora da rede, 1 = pelas orelhas, 0 = fora do quadro
    (completado pelos vizinhos, preso ao peito). `rede` = (giro (F,3,3), discordância (F,)) de rede_cabeca.py."""
    F = len(px)
    w = no_quadro(px, tamanho) * (1.0 if bons is None else np.asarray(bons, float)[:, None])
    como, R = np.zeros(F, int), np.full((F, 3, 3), np.nan)
    if (w.sum(1) >= 5).sum() < 3:
        return None
    k, r, escala, sobra = encaixar(px[:, :11], w)
    if rede is not None:
        r, ancora = com_rede(r, rede[0][k], rede[1][k], k, fps)
    else:
        ancora = np.zeros(len(k), bool)
    R[k], como[k] = r, 1 + ancora
    rel = np.full((F, 3), np.nan)
    v = como > 0
    rel[v] = _log(np.swapaxes(corpo[v], 1, 2) @ R[v])
    grande = np.linalg.norm(rel[v], axis=1) > np.radians(110)   # ninguém vira a cabeça assim: esse quadro não vale
    idx = np.where(v)[0]
    if grande.any() and not grande.all():
        como[idx[grande]], rel[idx[grande]] = 0, np.nan
    v = como > 0
    # de perfil, tombar para o lado é ir para perto ou para longe da câmera: a imagem não mostra, e o palpite saía ao contrário
    rel[v, 2] *= np.where(como[v] == 2, 1, np.clip((np.abs(olhar(R[v])[:, 2]) - 0.2) / 0.5, 0, 1))
    R[v] = corpo[v] @ _exp(rel[v])
    t = np.arange(F)
    for c in range(3):
        rel[:, c] = np.interp(t, t[v], rel[v, c])
    R = np.where(v[:, None, None], R, corpo @ _exp(rel))
    return R, como, {"escala_px_m": round(float(escala), 1), "sobra_cm": round(float(100 * np.median(sobra) / escala), 1),
                     "medida": round(float((como > 0).mean()), 2), "pela_rede": round(float((como == 2).mean()), 2), "fora_do_quadro": round(float((w.sum(1) < 5).mean()), 2),
                     "escondida": round(float((np.abs(np.degrees(_virar_erguer(R)[0])) > 115).mean()), 2), "tem_reto": bool((como == 2).sum() >= 8)}


def pontos(R, px, pesos, escala, forma=None):
    """(F, 11, 2) da cabeça rígida na imagem, no lugar onde ela está; a orelha escondida vem daqui."""
    X = FORMA if forma is None else forma
    q = escala * np.einsum("nij,kj->nki", R[:, :2], X)
    m = np.maximum(pesos.sum(1), 1e-9)[:, None]
    return q + (((px[:, :11] - q) * pesos[..., None]).sum(1) / m)[:, None]
