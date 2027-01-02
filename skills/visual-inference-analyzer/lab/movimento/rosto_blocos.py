"""Expressão de personagem de blocos, medida no quadrado do rosto. EXPERIMENTAL.

    vídeo ─► acha o quadrado do rosto em cada quadro ─► rosto "desentortado" (8 × 8) ─► sobrancelha, olho, pupila, boca

O rosto é plano, então uma homografia desfaz giro, inclinação e distância. Ela é achada pelas partes que não se mexem
(testa, bochecha, nariz). Depois tudo é régua: altura e ângulo da sobrancelha, altura do olho, lugar da pupila e vão
da boca, sempre contra os quadros neutros do mesmo vídeo. Serve para olho claro em rosto de cor viva, com sobrancelha
em barra escura. Cabeça virada mais de uns 40° não dá para medir e sai vazia.
"""
import numpy as np

import clipe as cl
from via_normal import precisa

cv2 = precisa("cv2", "opencv-python-headless")

L = 32                                       # pontos por unidade; o rosto tem 8 × 8 unidades
ALTO = 10                                    # linhas lidas: a mandíbula desce além do rosto
OLHO = {"d": (0.95, 3.2), "e": (4.8, 7.05)}  # colunas; o lado direito DELE é o esquerdo da imagem
BARRA = (2.2, 0.7)                           # tamanho da sobrancelha
ARREGALA, VAO = 0.8, 3.5                     # unidades que valem 1: olho que cresce, boca do boneco toda aberta
GRAUS = 22.0                                 # inclinação da sobrancelha que vale `dentro` = 1 (a mesma do minecraft.py)


def _parado():
    """Máscara do que não se mexe no rosto."""
    m = np.zeros((8 * L, 8 * L), np.uint8)
    u = lambda *a: [int(v * L) for v in a]
    for x0, x1, y0, y1 in ((.1, 7.9, .1, 1.4), (3.4, 4.6, 1.4, 5.9), (.1, .7, 1.4, 5.9), (7.3, 7.9, 1.4, 5.9), (.1, 7.9, 5.25, 5.9)):
        a, b, c, d = u(x0, x1, y0, y1)
        m[c:d, a:b] = 255
    return m


def seguir(quadros, caixa, referencia=0, minimo=0.6):
    """[homografia rosto (pontos) → imagem, ou None]. `caixa` = (esquerda, topo, direita, queixo) no quadro `referencia`."""
    e, t, d, q = map(float, caixa)
    H0 = np.array([[(d - e) / (8 * L), 0, e], [0, (q - t) / (8 * L), t], [0, 0, 1]])
    cinza = lambda im: cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), (0, 0), 3)
    abrir = lambda im, H: cv2.warpPerspective(im, H, (8 * L, 8 * L), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    molde, mascara = abrir(cinza(quadros[referencia]), H0), _parado()
    parar = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    Hs, nota = [None] * len(quadros), np.zeros(len(quadros))
    for s in (1, -1):
        H = H0.copy()
        for k in range(referencia, len(quadros) if s > 0 else -1, s):
            g, melhor = cinza(quadros[k]), (0.0, None)
            for base in (H, H0):                                      # perdeu o rosto: tenta de novo do começo
                try:                                              # primeiro gira e desloca sem deformar; só depois a perspectiva
                    _, E = cv2.findTransformECC(molde, abrir(g, base), np.eye(2, 3, dtype=np.float32), cv2.MOTION_EUCLIDEAN, parar, mascara, 5)
                    c, W = cv2.findTransformECC(molde, abrir(g, base), np.vstack((E, (0, 0, 1))).astype(np.float32), cv2.MOTION_HOMOGRAPHY,
                                                parar, mascara, 5)
                except cv2.error:
                    continue
                if c > melhor[0]:
                    melhor = (c, base @ W)
                if c > 0.985:
                    break
            nota[k] = melhor[0]
            if melhor[0] >= minimo:
                H = melhor[1] / melhor[1][2, 2]
                Hs[k] = H
    return Hs, nota


def giro(H, tamanho, lado):
    """(gira, inclina, tomba) em graus do quadrado, supondo lente comum (distância focal = altura do vídeo)."""
    w, h = tamanho
    K = np.array([[h, 0, w / 2], [0, h, h / 2], [0, 0, 1.0]])
    A = np.linalg.inv(K) @ H @ np.diag((1 / lado[0], 1 / lado[1], 1))
    A = A / np.sqrt(np.linalg.norm(A[:, 0]) * np.linalg.norm(A[:, 1])) * np.sign(A[2, 2])
    u, _, vt = np.linalg.svd(np.column_stack((A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1]))))
    R = u @ np.diag((1, 1, np.linalg.det(u @ vt))) @ vt
    # imagem: x direita, y baixo, z longe. Ele olha para cá: virar para a esquerda dele = direita da imagem
    return np.degrees([np.arctan2(-R[0, 2], R[2, 2]), np.arcsin(np.clip(-R[1, 2], -1, 1)), np.arctan2(R[1, 0], R[0, 0])])


def _barra(img, cor, centro, chute=None):
    """(altura, graus) da barra que mais contrasta com o que tem em volta. Graus + = ponta direita da imagem mais alta."""
    dif = np.abs(img - cor).sum(2)
    a, b = np.meshgrid(np.linspace(-.46, .46, 15) * BARRA[0], np.linspace(-.5, .5, 7) * BARRA[1])
    fora = np.stack((np.r_[a[0], a[0]], np.r_[np.full(15, -.85 * BARRA[1]), np.full(15, .85 * BARRA[1])]))
    def nota(y, g, x=0.0):
        c, s = np.cos(np.radians(g)), np.sin(np.radians(g))
        def ler(p, q):
            i, j = ((centro + x + p * c + q * s) * L).astype(int), ((y - p * s + q * c) * L).astype(int)
            return dif[np.clip(j, 0, dif.shape[0] - 1), np.clip(i, 0, dif.shape[1] - 1)]
        return np.minimum(ler(fora[0], fora[1]), 60).mean() - 1.5 * np.minimum(ler(a, b), 60).mean()
    lista = [(nota(y, g), y, g) for y in np.arange(1.4, 4.6, .15) for g in range(-35, 36, 7)]
    n, y, g = max(lista)
    for py, pg in ((.07, 3), (.03, 1)):
        n, y, g = max((nota(y + i * py, g + j * pg), y + i * py, g + j * pg) for i in range(-2, 3) for j in range(-2, 3))
    return y, g, n


def medir(quadros, Hs, neutro):
    """{medida: (F,)} em unidades do rosto. `neutro` = quadros de rosto relaxado, de onde sai a cor da sobrancelha."""
    F = len(quadros)
    m = {n: np.full(F, np.nan) for n in ("vao", "altura_d", "altura_e", "graus_d", "graus_e", "olho_d", "olho_e", "pupila_x", "pupila_y")}
    planos = [None if H is None else cv2.warpPerspective(q, H, (8 * L, ALTO * L), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP).astype(float)
              for q, H in zip(quadros, Hs)]
    base = np.median([planos[k] for k in neutro if planos[k] is not None], 0)
    cor = np.median(np.concatenate([base[int(3.1 * L):int(3.5 * L), int(x * L):int((x + 1.4) * L)].reshape(-1, 3) for x in (1.3, 5.3)]), 0)
    for k, p in enumerate(planos):
        if p is None:
            continue
        luz, verde = p.mean(2), p[..., 1] - (p[..., 0] + p[..., 2]) / 2
        px, py = [], []
        for l, (x0, x1) in OLHO.items():
            y, g, _ = _barra(p, cor, (x0 + x1) / 2)
            m[f"altura_{l}"][k], m[f"graus_{l}"][k] = y, g
            zona = (slice(int(3.3 * L), int(5.5 * L)), slice(int(x0 * L), int(x1 * L)))
            claro = (verde[zona] < 12) & (luz[zona] > 95)
            escuro = (luz[zona] < 48) & (verde[zona] < 14)
            col = claro.any(0)
            olho = claro | (escuro & (np.cumsum(claro.any(1)) > 0)[:, None] & (np.cumsum(claro.any(1)[::-1])[::-1] > 0)[:, None])
            m[f"olho_{l}"][k] = olho.sum() / L / max(1.9 * L, 1)
            if olho.sum() > 0.35 * L * L and (olho & escuro).sum() > 20 and col.any():
                jj, ii = np.nonzero(olho & escuro)
                j2, i2 = np.nonzero(olho)
                px.append((np.median(ii) - (i2.min() + i2.max()) / 2) / L)
                py.append(-(np.median(jj) - (j2.min() + j2.max()) / 2) / L)
        if px:
            m["pupila_x"][k], m["pupila_y"][k] = np.mean(px), np.mean(py)
        boca = ((luz < 34) & (verde < 11))[int(6.0 * L):int(9.2 * L), int(2.7 * L):int(5.3 * L)]
        m["vao"][k] = np.median(boca.sum(0)) / L
    return m, planos


def curvas(m, neutro):
    """{(junta, ângulo): (F,)} nas mesmas curvas de rosto do clipe."""
    zero = {n: np.nanmedian(x[neutro]) for n, x in m.items()}
    c = {("boca", "abre"): np.clip((m["vao"] - zero["vao"]) / VAO, 0, 1)}
    aberto = (m["olho_d"] / zero["olho_d"] + m["olho_e"] / zero["olho_e"]) / 2
    c["olhos", "arregala"] = np.clip((aberto - 1) * (zero["olho_d"] + zero["olho_e"]) / 2 / ARREGALA, 0, 1)
    for l, s in (("d", -1), ("e", 1)):
        c[f"olho_{l}", "fecha"] = np.clip(1 - m[f"olho_{l}"] / zero[f"olho_{l}"], 0, 1)
        c[f"sobrancelha_{l}", "sobe"] = np.clip(zero[f"altura_{l}"] - m[f"altura_{l}"], -1, 1)
        c[f"sobrancelha_{l}", "dentro"] = np.clip(s * (m[f"graus_{l}"] - zero[f"graus_{l}"]) / GRAUS, 0, 1)
    for a, n in (("lado", "pupila_x"), ("alto", "pupila_y")):
        c["olhos", a] = np.clip((m[n] - zero[n]) / 0.5, -1, 1)
    return c


def capturar(quadros, caixa, k0=0):
    """(curvas (F, CURVAS), pesos, avisos) do vídeo inteiro. `k0` = quadro neutro, onde vale a `caixa`."""
    neutro = np.arange(max(0, k0 - 2), min(len(quadros), k0 + 8))
    Hs, _ = seguir(quadros, caixa, k0)
    m, _ = medir(quadros, Hs, neutro)
    v, pesos = np.zeros((len(quadros), len(cl.CURVAS))), {}
    for c, x in curvas(m, neutro).items():
        v[:, cl.COLUNA[c]] = np.nan_to_num(x)
        # olho fechado não mostra a pupila: isso não pode derrubar a medida do próprio olho
        if c[1] not in ("lado", "alto"):
            pesos[c[0]] = np.minimum(pesos.get(c[0], 1.0), np.isfinite(x).astype(float))
    alto = (caixa[3] - caixa[1]) / (caixa[2] - caixa[0])              # o rosto é quadrado; o que sobra é a lente
    g = np.array([(np.nan,) * 3 if H is None else giro(H, quadros[0].shape[1::-1], (L, L * alto)) for H in Hs])
    for i, a in enumerate(("gira", "inclina", "tomba")):
        v[:, cl.COLUNA["cabeca", a]] = np.nan_to_num(g[:, i] - np.nanmedian(g[neutro, i]))
    pesos["cabeca"] = np.isfinite(g[:, 0]).astype(float)
    visto = pesos["cabeca"].mean()
    return v, pesos, [] if visto > 0.95 else [f"rosto medido em {visto:.0%} do trecho"]
