"""O que a câmera faz em cada trecho: parada, mexendo ou rápida.

Mede o deslocamento do fundo (fora das pessoas) entre quadros seguidos. Serve para saber onde velocidade, chão e
contato são mais confiáveis. Não separa giro de caminhada da câmera.
"""
import numpy as np
from PIL import Image

import chao
from via.analyzers import optical_flow  # o caminho da VIA é incluído por chao

PARADA = 0.002          # deslocamento por 1/30 s, em fração da largura (1 px num vídeo de 478 px)
RAPIDA = 0.02
REPETIDO = 0.002        # diferença média (0–1) abaixo da qual o quadro é o anterior de novo
JANELA = 7              # quadros para cada lado na mediana
MINIMO_S = 1.0          # trechos mais curtos se juntam ao anterior


def deslocamentos(quadros, trilhas, cortes=None, fps=30.0):
    """Por quadro, quanto o fundo andou em 1/30 s, em fração da largura; None em cortes, repetidos ou sem pontos.

    Quadro repetido (comum em vídeo de jogo convertido) não diz nada sobre a câmera: fica de fora e o movimento
    até o próximo quadro novo é dividido pelo tempo que passou.
    """
    h, w = quadros[0].shape[:2]
    grade = optical_flow.grid_points(w, h, 14)[0]
    sorte = np.random.default_rng(0)
    cinza = lambda k: np.asarray(Image.fromarray(quadros[k]).convert("L"), np.float32) / 255
    saida, anterior, desde = [None], cinza(0), 0
    for k in range(1, len(quadros)):
        atual = cinza(k)
        if np.abs(atual - anterior).mean() < REPETIDO and not (cortes and cortes[k]):
            saida.append(None)
            continue
        usar = grade[:, 1] < 0.9 * h
        for t in trilhas:
            if k - 1 in t:
                p = t[k - 1]["pontos"][:33, :2]
                (x0, y0), (x1, y1) = p.min(0) - 12, p.max(0) + 12
                usar &= ~((grade[:, 0] > x0) & (grade[:, 0] < x1) & (grade[:, 1] > y0) & (grade[:, 1] < y1))
        valor = None
        if not (cortes and cortes[k]):
            pontos = grade[usar]
            m, erro = chao.passo_entre(anterior, atual, pontos, sorte)
            if erro["px"] is not None:
                valor = float(np.median(np.linalg.norm(chao.transferir(m, pontos) - pontos, axis=1)) / w)
                valor *= fps / 30.0 / (k - desde)
        saida.append(valor)
        anterior, desde = atual, k
    return saida


def classe(v):
    return "desconhecida" if v is None else "parada" if v < PARADA else "rápida" if v >= RAPIDA else "mexendo"


def trechos(valores, fps, cortes=None):
    """[{de_q, ate_q, camera}] com mediana móvel; um corte sempre começa um trecho novo."""
    n = len(valores)
    nomes = []
    for k in range(n):
        viz = [v for v in valores[max(0, k - JANELA):k + JANELA + 1] if v is not None]
        nomes.append(classe(float(np.median(viz)) if viz else None))
    lista = []
    for k, nome in enumerate(nomes):
        if lista and lista[-1]["camera"] == nome and not (cortes and cortes[k]):
            lista[-1]["ate_q"] = k
        else:
            lista.append({"de_q": k, "ate_q": k, "camera": nome, "corte": bool(cortes and cortes[k])})
    juntos = []
    for t in lista:
        curto = t["ate_q"] - t["de_q"] + 1 < MINIMO_S * fps
        if juntos and not t["corte"] and (curto or t["camera"] == juntos[-1]["camera"]):
            juntos[-1]["ate_q"] = t["ate_q"]
        else:
            juntos.append(t)
    return [{"de_q": t["de_q"], "ate_q": t["ate_q"], "camera": t["camera"]} for t in juntos]
