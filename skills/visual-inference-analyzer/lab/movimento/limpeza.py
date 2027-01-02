"""Tira das trilhas os esqueletos que são falha do modelo, antes de qualquer medida.

Como as partes se encaixam:
    rastreio (trilhas por pessoa) → limpar() → confiança, chão, alturas, desenho

Dois casos, vistos em vídeo real:
- salto isolado: num quadro (ou poucos) o tronco muda de tamanho ou de direção e depois volta. A comparação é com a
  mediana dos vizinhos, então quem deita, gira ou dá mortal aos poucos não é retirado;
- repetido: duas trilhas com os ombros no mesmo lugar; fica a mais longa.

O que NÃO resolve: troca de número entre duas pessoas, uma falha que dura muitos quadros e uma que cai nas
pontas da trilha (sem vizinhos dos dois lados).
"""
import numpy as np

VIZINHOS = 5            # quadros medidos para cada lado
ALCANCE = 12            # quadros: mais longe que isto não é vizinho
TAMANHO = 1.8           # vezes maior ou menor que a mediana dos vizinhos
GIRO = 45.0             # graus em relação aos vizinhos
MESMOS_OMBROS = 0.25    # distância entre os ombros, em troncos


def _tronco(r):
    """(meio dos ombros, comprimento do tronco na tela, direção do tronco em graus)."""
    p = r["pontos"]
    ombros, quadril = p[[11, 12], :2].mean(0), p[[23, 24], :2].mean(0)
    v = ombros - quadril
    return ombros, max(float(np.linalg.norm(v)), 1.0), float(np.degrees(np.arctan2(v[0], -v[1])))


def saltos_isolados(trilha):
    """Quadros em que o tronco destoa dos vizinhos dos dois lados."""
    medidas = {k: _tronco(r) for k, r in trilha.items()}
    fora = []
    ordem = sorted(trilha)
    for posicao, k in enumerate(ordem):
        # o mesmo número de vizinhos antes e depois (pode haver buraco): numa mudança contínua os lados se anulam
        antes = [j for j in ordem[max(0, posicao - VIZINHOS):posicao] if k - j <= ALCANCE]
        depois = [j for j in ordem[posicao + 1:posicao + 1 + VIZINHOS] if j - k <= ALCANCE]
        pares = min(len(antes), len(depois))
        if pares < 2:
            continue
        v = antes[-pares:] + depois[:pares]
        _, tamanho, direcao = medidas[k]
        razao = np.median([np.log(medidas[j][1] / tamanho) for j in v])
        giro = np.median([(medidas[j][2] - direcao + 180) % 360 - 180 for j in v])
        if abs(razao) > np.log(TAMANHO) or abs(giro) > GIRO:
            fora.append(k)
    return fora


def limpar(trilhas, vida_minima):
    """(trilhas sem as falhas, {"salto_isolado": n, "repetido": n, "trilhas_descartadas": n}). Não muda a entrada."""
    relato = {"salto_isolado": 0, "repetido": 0, "trilhas_descartadas": 0}
    saida = []
    for trilha in trilhas:
        fora = set(saltos_isolados(trilha))
        relato["salto_isolado"] += len(fora)
        saida.append({k: r for k, r in trilha.items() if k not in fora})
    por_tamanho = sorted(range(len(saida)), key=lambda i: -len(saida[i]))
    for posicao, i in enumerate(por_tamanho):
        for j in por_tamanho[posicao + 1:]:
            for k in sorted(set(saida[i]) & set(saida[j])):
                a, b = _tronco(saida[i][k]), _tronco(saida[j][k])
                if np.linalg.norm(a[0] - b[0]) < MESMOS_OMBROS * min(a[1], b[1]):
                    del saida[j][k]
                    relato["repetido"] += 1
    ficam = [t for t in saida if len(t) >= vida_minima]
    relato["trilhas_descartadas"] = len(saida) - len(ficam)
    return ficam, relato
