"""Cálculos sobre os pontos rastreados. Só NumPy; não lê vídeo nem modelo, por isso é testável sozinho.

Coordenadas de câmera: X para a direita, Y para baixo, Z para longe. O Z vem de uma câmera só: é sempre estimativa.
"""
import numpy as np

SALTO_MAXIMO = 30.0   # graus de giro entre dois quadros únicos acima disso = salto suspeito
VIZINHOS = 3          # quadros ao redor de um salto que também perdem confiança


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0.0


def alinhar_no_plano(mundo, imagem):
    """Desfaz a rotação do recorte: gira o XY do 3D do modelo até bater com o XY da imagem."""
    a = mundo[:, :2] - mundo[:, :2].mean(0)
    b = imagem - imagem.mean(0)
    th = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    c, s = np.cos(th), np.sin(th)
    saida = np.array(mundo, float)
    saida[:, :2] = saida[:, :2] @ np.array([[c, -s], [s, c]]).T
    return saida


def triedro(cima, lado, frente_sinal=1.0):
    """Matriz com as colunas [lado, cima, normal]. `lado` é ortogonalizado em relação a `cima`."""
    y = unit(cima)
    x = np.asarray(lado, float)
    x = unit(x - y * (x @ y))
    return np.c_[x, y, frente_sinal * np.cross(x, y)]


def triedro_mao(mundo, mao):
    """X = lado do polegar, Y = direção dos dedos, Z = sai da palma. `mao` = 'esquerda' ou 'direita'."""
    sinal = -1.0 if mao == "esquerda" else 1.0
    return triedro(mundo[9] - mundo[0], mundo[5] - mundo[17], sinal)


def triedro_tronco(mundo):
    """X = para o lado esquerdo do corpo, Y = quadril → ombros, Z = sai do peito."""
    ombros = (mundo[11] + mundo[12]) / 2
    quadril = (mundo[23] + mundo[24]) / 2
    lado = (mundo[11] - mundo[12]) + (mundo[23] - mundo[24])
    return triedro(ombros - quadril, lado, 1.0)


PARES_SUPERIORES = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22)]
PARES_INFERIORES = [(23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]


def lados_invertidos(pontos, a, b, vista):
    """De costas, o lado esquerdo (índice `a`) aparece à esquerda na imagem; de frente, à direita."""
    dx = pontos[a][0] - pontos[b][0]
    return bool(dx > 0 if vista == "costas" else dx < 0)


def corrigir_lados(resultado, vista):
    """Se o modelo confundiu frente com costas, troca esquerda/direita e espelha a profundidade.

    `vista` é declarada por quem usa. Devolve (resultado, corrigido). É inferência, não medida.
    """
    trocas = []
    if lados_invertidos(resultado["pontos"], 11, 12, vista):
        trocas += PARES_SUPERIORES
    if lados_invertidos(resultado["pontos"], 23, 24, vista):
        trocas += PARES_INFERIORES
    if not trocas:
        return resultado, False
    novo = dict(resultado)
    for chave in ("pontos", "mundo", "visivel", "dentro"):
        if chave not in resultado:
            continue
        novo[chave] = np.array(resultado[chave])
        for a, b in trocas:
            novo[chave][[a, b]] = novo[chave][[b, a]]
    espelhar = [i for par in trocas for i in par]
    if PARES_SUPERIORES[0] in trocas:
        espelhar.append(0)                                 # o nariz não tem par, mas vai para o outro lado junto
    novo["mundo"][espelhar, 2] *= -1
    return novo, True


def giro(a, b):
    """Eixo e ângulo (graus) que levam o triedro `a` ao triedro `b`."""
    d = b @ a.T
    ang = np.arccos(np.clip((np.trace(d) - 1) / 2, -1, 1))
    eixo = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]])
    return unit(eixo), float(np.degrees(ang))


def suavizar(valores, sigma=2.0):
    """Média gaussiana no tempo (primeiro eixo), sem encurtar a série."""
    r = int(3 * sigma)
    g = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    g /= g.sum()
    v = np.asarray(valores, float)
    pad = np.pad(v, ((r, r),) + ((0, 0),) * (v.ndim - 1), mode="edge")
    return np.array([np.tensordot(g, pad[k:k + 2 * r + 1], 1) for k in range(len(v))])


def suavizar_triedros(m, sigma=2.0):
    """Suaviza as matrizes e devolve cada uma a ortogonal, mantendo o sentido (det) original."""
    saida = []
    for bruto, liso in zip(m, suavizar(m, sigma)):
        u, _, vt = np.linalg.svd(liso)
        if np.linalg.det(u @ vt) * np.linalg.det(bruto) < 0:
            u[:, 2] *= -1
        saida.append(u @ vt)
    return np.array(saida)


def saltos(m):
    """Giro bruto entre quadros consecutivos; o primeiro é zero."""
    return np.array([0.0] + [giro(m[k - 1], m[k])[1] for k in range(1, len(m))])


def estados(presenca, salto, duvidoso):
    """'nao_sei' sem detecção; 'baixa_confianca' se duvidoso ou perto de um salto; senão 'estimado'."""
    fora = []
    for k in range(len(presenca)):
        if presenca[k] < 0.5:
            fora.append("nao_sei")
        elif duvidoso[k] or salto[max(0, k - VIZINHOS):k + VIZINHOS + 1].max() > SALTO_MAXIMO:
            fora.append("baixa_confianca")
        else:
            fora.append("estimado")
    return fora


def angulo(a, b, c):
    """Flexão em b, em graus: 0 = reto."""
    return float(np.degrees(np.arccos(np.clip(unit(b - a) @ unit(c - b), -1, 1))))


def velocidade_angular(m, tempos, janela=2):
    """Graus por segundo e eixo, por diferença centrada, usando o tempo real de cada quadro."""
    vel, eixo = [], []
    n = len(m)
    for k in range(n):
        a, b = max(0, k - janela), min(n - 1, k + janela)
        e, ang = giro(m[a], m[b])
        dt = tempos[b] - tempos[a]
        vel.append(ang / dt if dt > 0 else 0.0)
        eixo.append(e)
    return np.array(vel), np.array(eixo)


def quadros_unicos(miniaturas, limiar=0.6):
    """Índices dos quadros que não repetem o anterior (diferença média de cinza, 0–255, acima do limiar)."""
    unicos = [0]
    for k in range(1, len(miniaturas)):
        if np.abs(miniaturas[k].astype(np.int16) - miniaturas[unicos[-1]]).mean() > limiar:
            unicos.append(k)
    return unicos
