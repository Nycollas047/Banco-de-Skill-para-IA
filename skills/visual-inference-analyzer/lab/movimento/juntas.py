"""Prende a grade nas juntas visíveis do piso (rejuntes de azulejo, riscos finos e escuros), quadro a quadro.

Como as partes se encaixam:
    grade calibrada no quadro de referência (linhas sobre as juntas)
      → chao.acompanhar(): palpite do quadro seguinte pelo passo quadro a quadro
      → encaixar(): procura, ao lado de cada linha prevista, o vale escuro e fino, e corrige a homografia
      → sem junta à vista por mais que alguns quadros, a grade é dada como perdida: nada de chão inventado

Só vale onde há juntas (`tem_juntas`). Limite: a grade é periódica; depois de perder o piso de vista não há como
saber em qual ladrilho se voltou, por isso o acompanhamento para em vez de reencontrar.
"""
import numpy as np

RAIOS = (9, 6, 4)      # janela de busca (pixels) a cada volta: começa larga e fecha
MEIA = 4               # a junta precisa ser mais escura que os dois lados a esta distância
CONTRASTE = 0.035      # em cinza 0–1
APOIO_MINIMO = 0.10    # fração das amostras à vista que caem sobre uma junta depois do ajuste
PONTOS_MINIMOS = 60
SALTO = 14.0           # pixels: correção maior que isto sobre o palpite é recusada


def _mover(m, p):
    h = p @ m[:2, :2].T + m[:2, 2]
    w = p @ m[2, :2] + m[2, 2]
    return h / np.where(np.abs(w) < 1e-9, 1e-9, w)[..., None]


def amostras(linhas, passo=5.0):
    """(pontos sobre as linhas, um vizinho de cada um na mesma linha), em pixels da referência."""
    pontos, vizinhos = [], []
    for linha in linhas:
        linha = np.asarray(linha, float)
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(linha, axis=0), axis=1))]
        if d[-1] < 2 * passo:
            continue
        s = np.arange(0, d[-1] - 2, passo)
        ler = lambda t: np.stack((np.interp(t, d, linha[:, 0]), np.interp(t, d, linha[:, 1])), 1)
        pontos.append(ler(s))
        vizinhos.append(ler(s + 2))
    if not pontos:
        return np.empty((0, 2)), np.empty((0, 2))
    return np.concatenate(pontos), np.concatenate(vizinhos)


def _vales(cinza, m, grade, caixas, horizonte, raio):
    """(pontos, normais, desvios até a junta, quantos estavam à vista)."""
    alt, larg = cinza.shape
    p, q = _mover(m, grade[0]), _mover(m, grade[1])
    t = q - p
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    n = np.stack((-t[:, 1], t[:, 0]), 1)
    folga = raio + MEIA + 2
    vista = ((p[:, 0] > folga) & (p[:, 0] < larg - folga)
             & (p[:, 1] > max(folga, horizonte)) & (p[:, 1] < alt - folga))
    for x0, y0, x1, y1 in caixas:
        vista &= ~((p[:, 0] > x0 - 8) & (p[:, 0] < x1 + 8) & (p[:, 1] > y0 - 8) & (p[:, 1] < y1 + 8))
    p, n = p[vista], n[vista]
    xy = p[:, None, :] + np.arange(-raio - MEIA, raio + MEIA + 1)[None, :, None] * n[:, None, :]
    x, y = xy[..., 0], xy[..., 1]
    i, j = x.astype(int), y.astype(int)
    u, v = x - i, y - j
    faixa = ((cinza[j, i] * (1 - u) + cinza[j, i + 1] * u) * (1 - v)
             + (cinza[j + 1, i] * (1 - u) + cinza[j + 1, i + 1] * u) * v)
    centro = faixa[:, MEIA:-MEIA]
    # vale fino e escuro: mais escuro que os DOIS lados (a borda de um móvel escurece um lado só)
    contraste = np.minimum(faixa[:, :-2 * MEIA], faixa[:, 2 * MEIA:]) - centro
    k = np.argmax(contraste, axis=1)
    linha = np.arange(len(k))
    achou = (contraste[linha, k] > CONTRASTE) & (k > 0) & (k < contraste.shape[1] - 1)
    a = centro[linha, np.maximum(k - 1, 0)]
    b = centro[linha, k]
    c = centro[linha, np.minimum(k + 1, centro.shape[1] - 1)]
    curva = a - 2 * b + c
    fracao = np.where(curva > 1e-6, 0.5 * (a - c) / np.maximum(curva, 1e-6), 0.0)
    desvio = k - raio + np.clip(fracao, -0.5, 0.5)
    return p[achou], n[achou], desvio[achou], int(vista.sum())


def _corrigir(p, n, desvio, largura, altura):
    """Homografia pequena, na tela, que leva cada ponto até a junta ao longo da normal (ajuste robusto)."""
    centro, e = np.array([largura / 2, altura / 2]), float(largura)
    x, y = ((p - centro) / e).T
    um, zero = np.ones_like(x), np.zeros_like(x)
    a = (n[:, :1] * np.stack((x, y, um, zero, zero, zero, -x * x, -x * y), 1)
         + n[:, 1:] * np.stack((zero, zero, zero, x, y, um, -x * y, -y * y), 1))
    b = desvio / e
    peso = np.ones_like(x)
    freio = np.diag([1, 1, 0.05, 1, 1, 0.05, 4, 4]) * 2e-3        # direção sem apoio não se mexe
    for volta in range(12):
        ap = a * peso[:, None]
        h = np.linalg.solve(ap.T @ a + freio, ap.T @ b)
        resto = (a @ h - b) * e
        corte = max(2.0, 8 * 0.75 ** volta)
        peso = np.where(np.abs(resto) < corte, (1 - (resto / corte) ** 2) ** 2, 0.0)
    m = np.array([[1 + h[0], h[1], h[2]], [h[3], 1 + h[4], h[5]], [h[6], h[7], 1]])
    tela = np.array([[1 / e, 0, -centro[0] / e], [0, 1 / e, -centro[1] / e], [0, 0, 1]])
    return np.linalg.inv(tela) @ m @ tela, np.abs((a @ h - b) * e)


def nota(cinza, m, grade, caixas, horizonte):
    """Fração das amostras à vista com uma junta a menos de 1,5 px."""
    _, _, desvio, vistas = _vales(cinza, m, grade, caixas, horizonte, 6)
    return float((np.abs(desvio) < 1.5).sum() / max(vistas, 1))


def tem_juntas(cinza, grade, caixas, horizonte):
    """True se as linhas da grade caem sobre juntas bem mais do que as mesmas linhas deslocadas."""
    certo = nota(cinza, np.eye(3), grade, caixas, horizonte)
    fora = [nota(cinza, np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1.0]]), grade, caixas, horizonte)
            for dx, dy in ((17, 11), (-13, 19), (23, -15))]
    return certo >= 0.12 and certo >= 2.5 * max(fora)


def encaixar(cinza, palpite, grade, caixas, horizonte):
    """Matriz referência → quadro com a grade presa às juntas, ou None quando não há apoio bastante."""
    alt, larg = cinza.shape
    m = palpite
    for raio in RAIOS:
        p, n, desvio, vistas = _vales(cinza, m, grade, caixas, horizonte, raio)
        if len(p) < PONTOS_MINIMOS:
            return None
        correcao, resto = _corrigir(p, n, desvio, larg, alt)
        m = correcao @ m
    dentro = resto < 1.5
    if dentro.sum() < PONTOS_MINIMOS or dentro.sum() < APOIO_MINIMO * vistas:
        return None
    if np.median(np.linalg.norm(_mover(m, grade[0]) - _mover(palpite, grade[0]), axis=1)) > SALTO:
        return None
    return m
