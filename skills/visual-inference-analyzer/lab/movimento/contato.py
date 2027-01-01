"""Contato: quando um pé ou uma mão está apoiado, e em quê.

Como as partes se encaixam:
    ponta (calcanhar/ponta do pé, nós dos dedos) no quadro k-1 e k
      → menos o movimento do que está logo abaixo dela (fluxo óptico fora do corpo): anula câmera e perspectiva
      → parada por alguns quadros seguidos?
      → em cima de uma superfície marcada (mesa) ou na altura do chão calibrado?

Estados: apoiado (parado e com superfície conhecida), parado (parado, superfície não identificada),
solto e nao_sei (encoberto, fora do quadro ou sem textura em volta para comparar).
Uma imagem não mostra força nem toque: "apoiado" é uma estimativa por movimento e posição.
"""
import numpy as np
from PIL import Image

import chao
import confianca
import testemunha
from via.analyzers import optical_flow  # o caminho da VIA é incluído por chao

PONTAS = {"pé E": ([29, 31], "perna_esq"), "pé D": ([30, 32], "perna_dir"),
          "mão E": ([(17, 19)], "braco_esq"), "mão D": ([(18, 20)], "braco_dir")}
CORPO = ((11, 12), (23, 24), (11, 23), (12, 24), (11, 13), (13, 15), (12, 14), (14, 16), (15, 19), (16, 20),
         (23, 25), (25, 27), (24, 26), (26, 28), (27, 31), (28, 32), (29, 31), (30, 32), (0, 11), (0, 12))
PARADO = 0.09          # deslocamento por quadro em relação ao apoio, em troncos (2x o ruído dos pés do homem parado)
PARADO_PX = 1.5        # piso em pixels: abaixo disto não dá para distinguir de parado
MINIMO_QUADROS = 4     # trechos parados mais curtos que isto não contam
ALTURA_CHAO = 0.25     # metros: até aqui, parado num chão calibrado conta como apoiado no chão


def _ponto(p, indice):
    return p[list(indice)].mean(0) if isinstance(indice, tuple) else p[indice]


def _longe_do_corpo(pontos, corpos, folga):
    """Quais pontos ficam a mais de `folga` de todos os segmentos dos corpos."""
    livre = np.ones(len(pontos), bool)
    for p in corpos:
        for i, j in CORPO:
            a, v = p[i], p[j] - p[i]
            t = np.clip(((pontos - a) @ v) / max(float(v @ v), 1e-9), 0, 1)
            livre &= np.linalg.norm(pontos - a - t[:, None] * v, axis=1) > folga
    return livre


def movimento_do_apoio(pir_a, pir_b, centro, tronco, corpos, largura, altura):
    """Deslocamento mediano (px) do que está logo abaixo e dos lados de `centro`, fora dos corpos, ou None."""
    for alcance in (0.9, 1.8):
        passo = max(3.0, tronco * alcance / 7)
        xs = np.arange(centro[0] - alcance * tronco, centro[0] + alcance * tronco + 1, passo)
        ys = np.arange(centro[1] - 0.15 * tronco, centro[1] + alcance * tronco + 1, passo)
        g = np.array([(x, y) for x in xs for y in ys if 4 <= x < largura - 4 and 4 <= y < altura - 4])
        if len(g) < 6:
            continue
        g = g[_longe_do_corpo(g, corpos, 0.2 * tronco)]
        if len(g) < 6:
            continue
        fluxo, ok = optical_flow.track(pir_a, pir_b, g)
        if ok.sum() >= 6:
            return np.median(fluxo[ok], axis=0)
    return None


def deslocamentos(quadros, trilhas):
    """Por trilha: {quadro k: {ponta: deslocamento relativo ao apoio, de k-1 para k, em troncos e em px}}."""
    h, w = quadros[0].shape[:2]

    def piramide(k):
        return optical_flow.pyramid(np.asarray(Image.fromarray(quadros[k]).convert("L"), np.float32) / 255)

    troncos = [confianca._troncos(t) for t in trilhas]
    saida = [{} for _ in trilhas]
    anterior = (None, None)                                  # só duas pirâmides na memória por vez
    for k in range(1, len(quadros)):
        vivos = [i for i, t in enumerate(trilhas) if k in t and k - 1 in t]
        if not vivos:
            continue
        pa = anterior[1] if anterior[0] == k - 1 else piramide(k - 1)
        pb = piramide(k)
        anterior = (k, pb)
        corpos = [o[k - 1]["pontos"][:, :2] for o in trilhas if k - 1 in o]
        for i in vivos:
            t = trilhas[i]
            p, a, tronco = t[k]["pontos"][:, :2], t[k - 1]["pontos"][:, :2], troncos[i][k]
            saida[i][k] = {}
            for nome, (indices, _) in PONTAS.items():
                achados = []
                for indice in indices:
                    antes = _ponto(a, indice)
                    fundo = movimento_do_apoio(pa, pb, antes, tronco, corpos, w, h)
                    if fundo is not None:
                        px = float(np.linalg.norm(_ponto(p, indice) - antes - fundo))
                        achados.append((px / tronco, px))
                if achados:
                    saida[i][k][nome] = min(achados)         # o pé pode rolar: vale a parte mais parada
    return saida


def parados(deslocamento, quadros, nome):
    """Quadros em que a ponta fica parada, em trechos de pelo menos MINIMO_QUADROS."""
    cru = {}
    for k in sorted(quadros):
        viz = [deslocamento[j][nome] for j in (k - 1, k, k + 1, k + 2) if nome in deslocamento.get(j, {})]
        if len(viz) >= 2:
            tronco_px = float(np.median([px / max(r, 1e-9) for r, px in viz if r > 0] or [1.0]))
            cru[k] = float(np.median([r for r, _ in viz])) <= max(PARADO, PARADO_PX / max(tronco_px, 1e-9))
    bom, trecho = set(), []
    for k in sorted(cru) + [None]:
        if k is not None and cru[k] and (not trecho or k == trecho[-1] + 1):
            trecho.append(k)
            continue
        if len(trecho) >= MINIMO_QUADROS:
            bom.update(trecho)
        trecho = [k] if k is not None and cru[k] else []
    return bom, set(cru)


def superficie(ponto, grade, superficies, altura_m):
    """Nome da superfície sob um ponto parado, ou None.

    `superficies` = [(nome, polígono em pixels do quadro de referência da calibração)].
    """
    if grade is None:
        return None
    ref = chao.transferir(np.linalg.inv(grade[1]), ponto)
    for nome, poligono in superficies:
        if _dentro(ref, poligono):
            return nome
    return "chão" if altura_m is not None and altura_m <= ALTURA_CHAO else None


def _dentro(ponto, poligono):
    x, y = ponto
    dentro = False
    for (x0, y0), (x1, y1) in zip(poligono, np.roll(poligono, -1, axis=0)):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            dentro = not dentro
    return dentro


def superficies_marcadas(especificacao, largura, altura):
    """Superfícies das tomadas, de porcentagem para pixels."""
    return [(s["nome"], np.array(s["poligono"], float) * (largura / 100, altura / 100))
            for t in especificacao.get("tomadas", []) for s in t.get("superficies", [])]


PASSO, PASSO_PX = 0.004, 0.12    # o sapato anda mais que isto por quadro (em troncos; piso em px): está no passo


def passos_por_pixels(quadros, trilha, grades):
    """{"pé E"|"pé D": (quadros plantados, quadros avaliados)} seguindo os PIXELS do sapato, não os pontos do modelo.

    Para piso liso ou escuro, em que não há textura em volta do pé. O movimento da câmera sai da grade do chão. O
    fluxo soma quase sem tremer, então distingue um passo lento (0,3 px por quadro) de um pé plantado; os pontos do
    modelo tremem mais do que isso. Pé que escorrega devagar parece plantado; borrão forte fica sem avaliar.
    """
    alto, largo = quadros[0].shape[:2]

    def no_quadro(k):
        p = trilha[k]["pontos"][[29, 31, 30, 32], :2]
        return bool((p > 2).all() and (p < (largo - 3, alto - 3)).all())
    ks = sorted(k for k in trilha if k in grades and no_quadro(k))
    if len(ks) < 2:
        return {}
    pares = testemunha.comparar(quadros, {k: trilha[k]["pontos"][[29, 31, 30, 32], :2] for k in ks}, ks)
    tronco = confianca._troncos(trilha)
    saida = {}
    for nome, colunas in (("pé E", (0, 1)), ("pé D", (2, 3))):
        anda = {}
        for a, k in zip(ks, ks[1:]):
            ok = pares[k]["ok"][list(colunas)]
            if k != a + 1 or not ok.any():                       # buraco: o pé saiu do quadro
                continue
            antes = trilha[a]["pontos"][[29, 31, 30, 32], :2][list(colunas)]
            volta = grades[k][1] @ np.linalg.inv(grades[a][1])
            camera = np.array([chao.transferir(volta, p) - p for p in antes])
            anda[k] = (pares[k]["pixel"][list(colunas)] - camera)[ok].mean(0)
        plantado, avaliado = set(), set()
        for k in ks:
            viz = [anda[j] for j in range(k - 2, k + 3) if j in anda]
            if len(viz) >= 3:
                avaliado.add(k)
                if np.linalg.norm(np.mean(viz, 0)) <= max(PASSO * tronco[k], PASSO_PX):
                    plantado.add(k)
        firmes = set()
        for k in sorted(plantado):                                   # trecho curto demais não é apoio
            if k - 1 not in plantado:
                trecho = [k]
                while trecho[-1] + 1 in plantado:
                    trecho.append(trecho[-1] + 1)
                if len(trecho) >= MINIMO_QUADROS:
                    firmes.update(trecho)
        saida[nome] = (firmes, avaliado)
    return saida


def estados(quadros, trilhas, membros, medicao=None, superficies=(), por_pixels=False):
    """Por trilha: {quadro: {ponta: (estado, superfície ou None)}}. `membros` = confiança por membro (etapa 2).

    Pé sem textura no piso em volta na maior parte do clipe é avaliado por `passos_por_pixels`; `por_pixels` pede
    isso para todos."""
    grades, _, medidas = medicao or ({}, [], {})
    desl = deslocamentos(quadros, trilhas)
    saida = []
    for i, t in enumerate(trilhas):
        firmes = {nome: parados(desl[i], t, nome) for nome in PONTAS}
        pes = [n for n in ("pé E", "pé D") if por_pixels or len(firmes[n][1]) < len(t) / 2]
        if pes and grades:
            pelos_pixels = passos_por_pixels(quadros, t, grades)
            firmes.update({n: pelos_pixels[n] for n in pes if n in pelos_pixels})
        d = {}
        for k, r in t.items():
            d[k] = {}
            partes = medidas.get((i, k), (None, {}))[1]
            for nome, (indices, membro) in PONTAS.items():
                parado, avaliado = firmes[nome]
                if membros[i][k][membro][0] == "nao_sei" or k not in avaliado:
                    d[k][nome] = ("nao_sei", None)
                elif k not in parado:
                    d[k][nome] = ("solto", None)
                else:
                    ponto = _ponto(r["pontos"][:, :2], indices[-1])
                    altura_m = partes[nome][0] if nome in partes else None
                    onde = superficie(ponto, grades.get(k), superficies, altura_m)
                    d[k][nome] = ("apoiado", onde) if onde else ("parado", None)
        saida.append(d)
    return saida


CORES = {"apoiado": (60, 200, 255), "parado": (210, 210, 90), "solto": (48, 52, 66), "nao_sei": (110, 112, 125)}


def faixa(serie, k, largura, altura, fonte):
    """Uma linha por ponta ao longo do vídeo, para a maior pessoa de cada quadro."""
    from PIL import ImageDraw
    img = Image.new("RGB", (largura, altura), (22, 24, 32))
    d = ImageDraw.Draw(img)
    total = max(serie, default=0) + 1
    esquerda, direita = 90, largura - 330
    passo = altura / len(PONTAS)
    for i, nome in enumerate(PONTAS):
        y0, y1 = int(i * passo) + 2, int((i + 1) * passo) - 2
        d.text((10, y0), nome, fill=(220, 222, 230), font=fonte)
        for q, pontas in serie.items():
            x0 = esquerda + (direita - esquerda) * q / total
            d.rectangle([x0, y0, max(x0 + 1, esquerda + (direita - esquerda) * (q + 1) / total), y1],
                        fill=CORES[pontas[nome][0]])
        if k in serie:
            estado, onde = serie[k][nome]
            texto = {"apoiado": f"apoiado: {onde}", "parado": "parado (só possível)", "solto": "solto",
                     "nao_sei": "não sei"}[estado]
            d.text((direita + 12, y0), texto, fill=CORES[estado] if estado != "solto" else (150, 155, 170), font=fonte)
    x = esquerda + (direita - esquerda) * (k + .5) / total
    d.line([x, 0, x, altura], fill=(255, 255, 255), width=2)
    return img
