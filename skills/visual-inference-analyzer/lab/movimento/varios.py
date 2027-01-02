"""Várias pessoas num vídeo: detecta, segue cada uma entre os cortes e diz o que recusou. EXPERIMENTAL.

Uso: python varios.py VIDEO --saida DIR [--modelos DIR] [--de S --ate S] [--cada 8]
                      [--altura-minima 60] [--inclinacao-maxima 60]

A confiança do modelo não separa pessoa de invenção em multidão distante; por isso um esqueleto só é
aceito se for alto o bastante e estiver quase em pé na primeira vez. Depois de aceito, pode inclinar.
Quem já aparece deitado ou de ponta-cabeça fica de fora até se levantar.
"""
import argparse
import colorsys
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import camera
import chao
import coerencia
import confianca
import contato
import curvas
import enquadramento as enq
import limpeza
import roupa
import testemunha
import malha
import medidas as md
import rastreio
import saida
import volumes
from detector import Detector, DetectorYolox, iou

CORTE = 0.35            # diferença de histograma (0–1) que encerra todas as pessoas seguidas
MESMA_CENA = 0.85       # correlação entre quadros pequenos acima da qual só o brilho mudou: não é corte
ALTURA_ESTIMADO = 120   # abaixo disso, em pixels do vídeo lido, os ângulos saem como baixa confiança
VIDA_MINIMA = 8         # quadros; quem dura menos é descartado
OSSOS = ([11, 13, 15], [12, 14, 16], [11, 12, 24, 23, 11], [23, 25, 27], [24, 26, 28])
JUNTAS = {"cotovelo_e": (11, 13, 15), "cotovelo_d": (12, 14, 16), "quadril_e": (11, 23, 25),
          "quadril_d": (12, 24, 26), "ombro_e": (23, 11, 13), "ombro_d": (24, 12, 14),
          "joelho_e": (23, 25, 27), "joelho_d": (24, 26, 28)}


def cortes(quadros):
    """True no primeiro quadro de cada tomada nova.

    Vale qualquer um dos dois sinais: o histograma de cinza muda muito, ou a imagem muda num pico isolado
    (corte entre tomadas no mesmo lugar, em que o histograma quase não muda).
    """
    pequenos = [np.asarray(Image.fromarray(q).convert("L").resize((64, 36), Image.BOX), float) for q in quadros]
    hist = [np.histogram(p, 32, (0, 256))[0] / p.size for p in pequenos]
    mudanca = np.array([np.abs(b - a).mean() for a, b in zip(pequenos, pequenos[1:])])
    fora = [False]
    for i, d in enumerate(mudanca):
        vizinhos = np.r_[mudanca[max(0, i - 8):i], mudanca[i + 1:i + 9]]
        pico = d > 25 and (not len(vizinhos) or d > 1.8 * np.percentile(vizinhos, 80))
        corte_ = pico or np.abs(hist[i + 1] - hist[i]).sum() / 2 > CORTE
        if corte_ and pequenos[i].std() > 8 and pequenos[i + 1].std() > 8:
            # filtro ligando ou clarão: os contornos ficam no lugar, só o brilho muda
            corte_ = np.corrcoef(pequenos[i].ravel(), pequenos[i + 1].ravel())[0, 1] < MESMA_CENA
        fora.append(bool(corte_))
    return fora


def medida(r):
    """Altura em pixels, centro do quadril e inclinação do tronco (0 = em pé) de um resultado."""
    p = r["pontos"][:, :2]
    quadril = p[23:25].mean(0)
    v = p[11:13].mean(0) - quadril
    return float(np.ptp(p[:33, 1])), quadril, float(np.degrees(np.arctan2(v[0], -v[1])))


def motivo_recusa(r, largura, altura_quadro, altura_minima, inclinacao_maxima):
    """None se o esqueleto é aceitável; senão, o motivo."""
    if r["presenca"] < 0.5:
        return "sem pessoa"
    alt, quadril, incl = medida(r)
    if alt < altura_minima:
        return "pequena demais"
    if abs(incl) > inclinacao_maxima:
        return "deitada ou invertida"
    if r["visivel"][[11, 12, 23, 24]].mean() < 0.5:
        return "tronco encoberto"
    if not (0 <= quadril[0] < largura and 0 <= quadril[1] < altura_quadro):
        return "fora do quadro"
    return None


def mesma_pessoa(a, b):
    """Dois esqueletos com quadris a menos de um quarto da altura do menor são a mesma pessoa."""
    ha, ca, _ = medida(a)
    hb, cb, _ = medida(b)
    return float(np.linalg.norm(ca - cb)) < 0.25 * min(ha, hb)


def seguir(quadros, detector, modelo, cada, altura_minima, inclinacao_maxima):
    """Devolve as trilhas {quadro: resultado}, as recusas por quadro de detecção e os cortes."""
    h, w = quadros[0].shape[:2]
    limite = (w, h, altura_minima, inclinacao_maxima)
    corte = cortes(quadros)
    ativas, todas, recusas = [], [], {}
    for k, q in enumerate(quadros):
        imagem = Image.fromarray(q)
        if corte[k]:
            ativas = []
        vivas = []
        for trilha in ativas:
            antes = trilha[k - 1]
            r = modelo.rodar(imagem, *modelo.proxima_regiao(antes))
            alt, centro, _ = medida(antes)
            if motivo_recusa(r, w, h, altura_minima, 180) or np.linalg.norm(medida(r)[1] - centro) > 0.3 * alt:
                continue
            if any(mesma_pessoa(r, outra[k]) for outra in vivas):
                continue
            trilha[k] = r
            vivas.append(trilha)
        ativas = vivas
        if k % cada == 0 or corte[k]:
            recusas[k] = []
            for p in detector.pessoas(imagem):
                r = modelo.rodar(imagem, p["centro"], p["lado"], p["angulo"])
                if r["presenca"] >= 0.5:
                    r = modelo.rodar(imagem, *modelo.proxima_regiao(r))
                motivo = motivo_recusa(r, *limite)
                if motivo:
                    recusas[k].append((p["centro"], motivo))
                elif not any(mesma_pessoa(r, t[k]) for t in ativas):
                    trilha = {k: r}
                    ativas.append(trilha)
                    todas.append(trilha)
    return [t for t in todas if len(t) >= VIDA_MINIMA], recusas, corte


def coerente(r, caixa):
    """O esqueleto pertence à caixa: quadril dentro dela e quase todos os pontos vistos também."""
    x0, y0, x1, y1 = caixa
    fx, fy = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    p = r["pontos"][:33, :2]
    dentro = (p[:, 0] >= x0 - fx) & (p[:, 0] <= x1 + fx) & (p[:, 1] >= y0 - fy) & (p[:, 1] <= y1 + fy)
    vistos = r["visivel"] >= 0.5
    if not vistos.any() or dentro[vistos].mean() < 0.7:
        return False
    quadril = p[23:25].mean(0)
    grande = max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) >= 0.4 * max(x1 - x0, y1 - y0)
    return bool(x0 <= quadril[0] <= x1 and y0 <= quadril[1] <= y1 and grande)


def na_caixa(modelo, imagem, caixa, angulo=0.0):
    """Roda o modelo de corpo a partir de uma caixa de pessoa e refina uma vez."""
    x0, y0, x1, y1 = caixa
    r = modelo.rodar(imagem, np.array([(x0 + x1) / 2, (y0 + y1) / 2]), float(1.25 * max(x1 - x0, y1 - y0)), angulo)
    if r["presenca"] >= 0.5:
        r2 = modelo.rodar(imagem, *modelo.proxima_regiao(r))
        if coerente(r2, caixa):
            return r2
    return r


def caixas_declaradas(especificacao, inicio_s, fps, k, largura, altura):
    """Caixas "alvo" declaradas para o quadro k, em pixels: quem marca a tomada diz onde está a pessoa que o
    detector não acha. Quadros-chave [s, x0, y0, x1, y1] em % da imagem, interpolados em linha reta."""
    t, fora = inicio_s + k / fps, []
    for trecho in especificacao.get("tomadas", []) + especificacao.get("sem_chao", []):
        chaves = np.array(trecho.get("alvo", []), float)
        if len(chaves) and chaves[0, 0] - 0.5 / fps <= t <= chaves[-1, 0] + 0.5 / fps:
            fora.append(np.array([np.interp(t, chaves[:, 0], chaves[:, i]) for i in range(1, 5)])
                        * np.array([largura, altura, largura, altura]) / 100.0)
    return fora


def juntar_alvo(trilhas, quadros, especificacao, inicio_s, fps, modelo, altura_minima):
    """Segue quem foi declarado em "alvo" e tira das outras trilhas a mesma pessoa. O alvo vira a primeira trilha.

    Cada quadro aceito é marcado com `caixa_declarada`. Quadro em que o modelo não vê pessoa fica sem esqueleto.
    Devolve (trilhas, quadros do alvo).
    """
    h, w = quadros[0].shape[:2]
    alvo = {}
    for k, q in enumerate(quadros):
        for caixa in caixas_declaradas(especificacao, inicio_s, fps, k, w, h)[:1]:
            r = na_caixa(modelo, Image.fromarray(q), caixa)
            if coerente(r, caixa) and not motivo_recusa(r, w, h, altura_minima, 180):
                alvo[k] = dict(r, caixa_declarada=True)
    if not alvo:
        return trilhas, 0
    outras = [{k: r for k, r in t.items() if k not in alvo or not mesma_pessoa(r, alvo[k])} for t in trilhas]
    return [alvo] + [t for t in outras if len(t) >= VIDA_MINIMA], len(alvo)


def seguir_caixas(quadros, detector, modelo, cada, altura_minima, espera=12, rosto=None):
    """Como `seguir`, mas guiado pelas caixas de pessoa: aceita corpo deitado e mantém o número por mais tempo.

    Uma pessoa sem esqueleto continua reservada por `espera` quadros, para voltar com o mesmo número.
    Com `rosto` (um `Detector`), caixa cortada embaixo (close, meio corpo) usa o recorte calculado a partir do rosto
    e do tronco, ver `enquadramento.py`.
    """
    h, w = quadros[0].shape[:2]
    corte = cortes(quadros)
    ativas, todas, recusas = [], [], {}
    for k, q in enumerate(quadros):
        imagem = Image.fromarray(q)
        if corte[k]:
            ativas = []
        busca = k % cada == 0 or corte[k]
        livres = [c for _, c in detector.caixas(imagem)] if busca else []
        if busca:
            recusas[k] = []
        usadas = []
        candidatos = None                                   # detector de rosto: só roda se alguma caixa pedir

        def serve(r, caixa):
            if rosto is not None and enq.cortada_embaixo(caixa, h):
                return caixa[3] - caixa[1] >= altura_minima and enq.aceita_cortada(r, caixa, w, h)
            return coerente(r, caixa) and not motivo_recusa(r, w, h, altura_minima, 180)

        def novo(caixa):
            nonlocal candidatos
            if rosto is not None and enq.cortada_embaixo(caixa, h) and caixa[3] - caixa[1] >= altura_minima:
                if candidatos is None:
                    candidatos = rosto.pessoas(imagem, niveis=(1, 2))
                r = enq.pelo_rosto(modelo, imagem, caixa, candidatos)
                if r is not None:
                    return r
            return na_caixa(modelo, imagem, caixa)

        for t in ativas:
            caixa = t["caixa"]
            if livres:
                melhor = max(range(len(livres)), key=lambda i: iou(livres[i], caixa))
                if iou(livres[melhor], caixa) >= 0.2:
                    caixa = t["caixa"] = livres.pop(melhor)
            r = None
            if t["ultimo"] is not None:
                r = modelo.rodar(imagem, *modelo.proxima_regiao(t["ultimo"]))
            if r is None or not serve(r, caixa):
                r = novo(caixa) if busca else None
            if r is not None and serve(r, caixa) and not any(mesma_pessoa(r, outro) for outro in usadas):
                t["quadros"][k] = t["ultimo"] = r
                t["perdida"] = 0
                usadas.append(r)
            else:
                t["ultimo"] = None
                t["perdida"] += 1
        ativas = [t for t in ativas if t["perdida"] <= espera]
        for caixa in livres:
            if any(iou(caixa, t["caixa"]) >= 0.45 for t in ativas):
                continue
            r = novo(caixa)
            motivo = None
            if not serve(r, caixa):
                motivo = motivo_recusa(r, w, h, altura_minima, 180) or "esqueleto não bate com a caixa"
            if motivo:
                recusas[k].append((np.array([(caixa[0] + caixa[2]) / 2, (caixa[1] + caixa[3]) / 2]), motivo))
            elif not any(mesma_pessoa(r, outro) for outro in usadas):
                t = {"quadros": {k: r}, "ultimo": r, "caixa": caixa, "perdida": 0}
                ativas.append(t)
                todas.append(t)
                usadas.append(r)
    return [t["quadros"] for t in todas if len(t["quadros"]) >= VIDA_MINIMA], recusas, corte


def resumir(r, largura, altura_quadro):
    """Plano, altura do que aparece, estado e ângulos; junta não vista ou fora do quadro fica fora."""
    p = r["pontos"]
    visto = volumes.vistos(r, largura, altura_quadro)
    alt = enq.altura_vista(visto, p)
    _, quadril, _ = medida(r)
    mundo = md.alinhar_no_plano(r["mundo"], p[:len(r["mundo"])])
    juntas = {n: round(md.angulo(mundo[a], mundo[b], mundo[c]), 1)
              for n, (a, b, c) in JUNTAS.items() if visto[a] and visto[b] and visto[c]}
    pernas = bool(visto[[23, 24, 25, 26, 27, 28]].all())
    return {"plano": enq.plano(visto, alt, ALTURA_ESTIMADO), "altura_px": round(alt),
            "centro": [round(float(quadril[0])), round(float(quadril[1]))],
            "estado": "estimado" if alt >= ALTURA_ESTIMADO and pernas else "baixa_confianca",
            "juntas_graus": juntas}


def cor(i):
    return tuple(int(255 * c) for c in colorsys.hsv_to_rgb((i * 0.381966) % 1, 0.75, 1.0))


def medir_chao(quadros, trilhas, especificacao, inicio_s, fps):
    """Grade por quadro, relato das tomadas e {(trilha, quadro): distância e alturas} de quem está calibrado."""
    h, w = quadros[0].shape[:2]
    grades, relatos = chao.preparar(quadros, especificacao, inicio_s, fps, trilhas)
    medidas, proporcoes = {}, {}
    altura_pessoa = especificacao.get("altura_pessoa_m", 1.7)
    for i, t in enumerate(trilhas):
        visto = {k: volumes.vistos(r, w, h) for k, r in t.items()}
        pontos = {k: volumes.pontos_3d(r) for k, r in t.items() if k in grades}
        tronco = tronco_na_referencia(grades, pontos, especificacao, inicio_s, fps, (w, h))
        if tronco:
            proporcoes[i] = round(tronco, 3)
        distancia = chao.distancias(t, pontos, visto, grades, altura_pessoa, tronco=tronco or chao.TRONCO_POR_ALTURA)
        for k, z in distancia.items():
            camera, matriz = grades[k]
            limite = chao.limite_do_chao(camera, matriz, t[k], visto[k])
            if pe_no_chao(especificacao, inicio_s + k / fps):
                if not limite:                              # pés escondidos: sem eles não há distância
                    continue
                z = limite
            elif limite and z > limite:     # além disto o pé ficaria abaixo do piso: o pé no piso manda
                z = limite
            partes = chao.alturas(camera, matriz, z, t[k], visto[k], pontos[k])
            if inclinacao_do_tronco(pontos[k]) > DEITADO_GRAUS:   # deitado não é um plano em pé: só os pés valem
                partes = {n: v for n, v in partes.items() if n.startswith("pé")}
            massa = centro_de_massa(t[k]["pontos"][:33, :2])
            partes["centro de massa"] = chao.altura_de(camera, matriz, z, massa)
            if inclinacao_do_tronco(pontos[k]) > DEITADO_GRAUS:
                del partes["centro de massa"]
            partes = {n: (max(v[0], 0.0) if n.startswith("pé") else v[0], *v[1:]) for n, v in partes.items()}
            medidas[i, k] = (z, partes)
    if proporcoes:
        print("  tronco medido na pessoa de referência (fração da altura):", proporcoes)
    return grades, relatos, medidas


def base_do_piso(camera):
    """Linhas: os eixos direita, para cima e para longe (sobre o piso) escritos nos eixos da câmera (x, baixo, z)."""
    if not hasattr(camera, "n"):
        return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    return np.stack((np.cross(-camera.n, camera.g), camera.n, camera.g))


def gravar_pontos(caminho, trilhas, medicao, largura, altura):
    """Dado bruto para o pos_processo.py: por pessoa, os quadros com grade, os pontos, o 3D do modelo e, de cada
    ponto, o raio da câmera (onde ele cruza a distância de 1 m: direita e altura), quanto 1 m no eixo da câmera
    anda sobre o piso nesse raio ("fator") e a profundidade estimada em pixels ("fundo_px")."""
    grades = medicao[0]
    saida = {}
    for i, t in enumerate(trilhas):
        q = [k for k in sorted(t) if k in grades]
        if not q:
            continue
        camera = grades[q[0]][0]
        q = [k for k in q if grades[k][0] is camera]          # uma câmera por pessoa
        raios, fator, mexeu = [], [], 0.0
        meio = np.array([largura / 2, altura / 2])
        for k in q:
            volta = np.linalg.inv(grades[k][1])
            ref = chao.transferir(volta, t[k]["pontos"][:33, :2].astype(float))
            espaco = camera.no_espaco(ref, 1.0, 1.0)
            raios.append(espaco[..., :2])
            fator.append(np.broadcast_to(espaco[..., 2], (33,)))     # câmera nivelada: 1; inclinada: raio · chão
            mexeu = max(mexeu, float(np.linalg.norm(chao.transferir(grades[k][1], meio) - meio)))
        p = f"p{i + 1}_"
        saida.update({p + "q": np.array(q), p + "raios": np.array(raios),
                      p + "pontos": np.array([t[k]["pontos"][:33, :2] for k in q]),
                      p + "fator": np.array(fator), p + "fundo_px": np.array([volumes.pontos_3d(t[k])[:, 2] for k in q]),
                      p + "base": base_do_piso(camera),
                      p + "mundo": np.array([md.alinhar_no_plano(t[k]["mundo"], t[k]["pontos"][:33, :2].astype(float))[:33]
                                             for k in q]),
                      p + "visivel": np.array([t[k]["visivel"][:33] for k in q]),
                      p + "dentro": np.array([volumes.no_quadro(t[k], largura, altura) for k in q]),
                      p + "altura_camera": float(camera.h), p + "focal_px": float(camera.f),
                      p + "camera_mexeu_px": mexeu})
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(caminho, **saida)


def gravar_maos(caminho, trilhas, estados, quadros, modelos):
    """Acrescenta ao varios_pontos.npz, por pessoa, a leitura do modelo de mão em cada quadro (ver dedos.py). A
    confiança do corpo (`estados`) decide se a mão é procurada; a numeração é a das trilhas."""
    import dedos
    npz = np.load(caminho)
    saida = {k: npz[k] for k in npz.files}
    for i, t in enumerate(trilhas):
        if f"p{i + 1}_q" not in saida:
            continue
        q = saida[f"p{i + 1}_q"]
        F = len(quadros)
        pontos = np.zeros((F, 33, 2))
        pesos = np.zeros((F, 33))
        for k, r in t.items():
            pontos[k] = np.asarray(r["pontos"])[:33, :2]
            vistos_ = np.asarray(r["visivel"])[:33]
            pesos[k] = np.where(vistos_ >= 0.5, vistos_, 0.0)
        m = dedos.rastrear([quadros[int(k)] for k in q], pontos[q], pesos[q], modelos, log=print)
        for nome in ("px", "presenca", "lateral", "mundo"):
            saida[f"p{i + 1}_maos_{nome}"] = m[nome]
    np.savez_compressed(caminho, **saida)


def pe_no_chao(especificacao, instante):
    """A tomada daquele instante pede a distância pelo pé mais baixo ("pe_no_chao": true)?

    Serve para gente andando, que tem sempre um pé apoiado: no meio da multidão o tronco é pequeno demais e
    encoberto para dar a distância.
    """
    return any(t.get("pe_no_chao") and t["de_s"] <= instante <= t["ate_s"] for t in especificacao.get("tomadas", []))


DEITADO_GRAUS = 50


def inclinacao_do_tronco(p):
    """Graus entre o tronco (quadril → ombros) e a vertical do quadro."""
    v = (p[11] + p[12]) / 2 - (p[23] + p[24]) / 2
    return float(np.degrees(np.arccos(np.clip(-v[1] / max(np.linalg.norm(v), 1e-9), -1, 1))))


# (peso na massa do corpo, juntas cujo meio dá o centro do pedaço); frações usuais de tabelas antropométricas
SEGMENTOS = ((0.07, (0,)), (0.43, (11, 12, 23, 24)), (0.027, (11, 13)), (0.027, (12, 14)), (0.022, (13, 15)),
             (0.022, (14, 16)), (0.142, (23, 25)), (0.142, (24, 26)), (0.059, (25, 27)), (0.059, (26, 28)))


def centro_de_massa(p):
    """Ponto na tela do centro de massa aproximado, pelos pedaços do corpo."""
    return sum(peso * p[list(j)].mean(0) for peso, j in SEGMENTOS) / sum(peso for peso, _ in SEGMENTOS)


def tronco_na_referencia(grades, pontos, especificacao, inicio_s, fps, tamanho):
    """Para quem é a referência em pé de uma tomada ("pessoa": true), a proporção do tronco medida nela."""
    pct = np.array(tamanho) / 100
    for t in especificacao.get("tomadas", []):
        ref = t.get("referencia")
        k = int(round((t.get("quadro_s", 0) - inicio_s) * fps))
        if not isinstance(ref, dict) or not ref.get("pessoa") or k not in pontos:
            continue
        pe, topo = np.array(ref["pe"]) * pct, np.array(ref["topo"]) * pct
        quadril = pontos[k][[23, 24], :2].mean(0)
        if abs(quadril[0] - pe[0]) < 0.3 * abs(pe[1] - topo[1]):     # é esta pessoa que está sobre a marca
            return chao.tronco_da_referencia(*grades[k], pe, pontos[k], ref["metros"])
    return None


def so_o_confiavel(medidas, membros):
    """Tira as alturas de pé e mão cujo membro está em "não sei": sem ponto confiável não há medida."""
    parte = {"pé E": "perna_esq", "pé D": "perna_dir", "mão E": "braco_esq", "mão D": "braco_dir"}
    return {(i, k): (z, {n: v for n, v in alturas.items()
                         if n not in parte or membros[i][k][parte[n]][0] != "nao_sei"})
            for (i, k), (z, alturas) in medidas.items()}


def pe_mais_baixo(alturas):
    pes = [v for n, v in alturas.items() if n.startswith("pé")]
    return min(pes, key=lambda v: v[0]) if pes else None


def segunda_opiniao(quadros, trilhas, modelo):
    """Para cada pessoa e quadro, os pontos de outro modelo no recorte derivado do primeiro."""
    imagens = {}

    def imagem(k):
        if k not in imagens:
            imagens[k] = Image.fromarray(quadros[k])
        return imagens[k]

    return [{k: modelo.rodar(imagem(k), *modelo.proxima_regiao(r))["pontos"] for k, r in t.items()}
            for t in trilhas]


def vista_de(especificacao, inicio_s, fps, k):
    """A vista declarada ("costas" ou "frente") no quadro k, ou None."""
    # a vista não depende do chão; "vistas" serve quando a pessoa se vira dentro de uma mesma grade
    trechos = [t for chave in ("tomadas", "sem_chao", "vistas") for t in especificacao.get(chave, [])]
    return next((t["vista"] for t in trechos
                 if t.get("vista") and t["de_s"] <= inicio_s + k / fps <= t["ate_s"]), None)


def corrigir_vista(trilhas, especificacao, inicio_s, fps):
    """Nas tomadas com "vista" declarada, desfaz a troca frente/costas do modelo de pontos, antes de qualquer medida.

    A vista é informada por quem marca a tomada: o modelo de pontos sozinho não decide isso com segurança. Cada
    quadro corrigido fica marcado em `r["lados_corrigidos"]`. Devolve quantos quadros-pessoa mudaram.
    """
    mudou = 0
    for trilha in trilhas:
        for k, r in trilha.items():
            vista = vista_de(especificacao, inicio_s, fps, k)
            if vista:
                novo, corrigido = md.corrigir_lados(r, vista)
                if corrigido:
                    trilha[k] = dict(novo, lados_corrigidos=True)
                    mudou += 1
    return mudou


def corrigir_segunda(segundas, especificacao, inicio_s, fps):
    """A mesma regra nos pontos da segunda opinião, senão os dois modelos "discordam" só por causa da troca."""
    for segunda in segundas:
        for k, pontos in (segunda or {}).items():
            vista = vista_de(especificacao, inicio_s, fps, k)
            if not vista:
                continue
            pares = [p for a, b, lista in ((11, 12, md.PARES_SUPERIORES), (23, 24, md.PARES_INFERIORES))
                     if md.lados_invertidos(pontos, a, b, vista) for p in lista]
            if pares:
                pontos = segunda[k] = np.array(pontos)
                for a, b in pares:
                    pontos[[a, b]] = pontos[[b, a]]


def corrigir_pernas(trilhas, especificacao, inicio_s, fps):
    """Desfaz a troca entre as duas pernas nas tomadas com "vista" declarada. Devolve quantos quadros-pessoa mudaram."""
    mudou = 0
    for trilha in trilhas:
        vistas = {k: vista_de(especificacao, inicio_s, fps, k) for k in trilha}
        for k in md.pernas_trocadas(trilha, vistas):
            trilha[k] = dict(md.trocar_pares(trilha[k], md.PARES_DA_PERNA), pernas_corrigidas=True)
            mudou += 1
    return mudou


def filtrar_profundidade(trilhas, quadros, especificacao, inicio_s, fps):
    """Nas tomadas com "filtro_profundidade", tira os pulos isolados de braços e pernas. Devolve quadros-pessoa mudados."""
    pedem = [t for t in especificacao.get("tomadas", []) if t.get("filtro_profundidade")]
    if not pedem:
        return 0
    novos = quadros_novos(quadros)
    mudou = 0
    for trilha in trilhas:
        for k, mundo in md.picos_de_profundidade(trilha, novos).items():
            if any(t["de_s"] <= inicio_s + k / fps <= t["ate_s"] for t in pedem):
                trilha[k] = dict(trilha[k], mundo=mundo, profundidade_filtrada=True)
                mudou += 1
    return mudou


def quadros_novos(quadros):
    """Quadros que não repetem o anterior.

    Repetido é o que mudou pouco na tela (média até 0,5) E bem menos que os vizinhos (um quarto do que mudam os
    mais movimentados em meio segundo). Só a média não serve: num vídeo escuro com a pessoa pequena ela fica sempre
    abaixo de 0,5, e o clipe inteiro era dado como parado: sem contato, sem coerência e sem conferência da VIA.
    Olha 1 pixel em 4 (era 1 em 64, e um movimento pequeno passava entre eles).
    """
    muda = np.array([np.abs(b[::2, ::2].astype(np.int16) - a[::2, ::2]).mean() for a, b in zip(quadros, quadros[1:])])
    novos = {0}
    for k, m in enumerate(muda, 1):
        perto = np.percentile(muda[max(0, k - 16):k + 15], 75)
        if m > 0.5 or (m > 0.01 and m > 0.25 * perto):
            novos.add(k)
    return novos


def calibrar(quadros, trilha, ordem):
    """A conferência da VIA pelos pixels para uma pessoa: os pontos andaram como a imagem?"""
    if len(trilha) < 2:
        return None
    pontos = {k: np.asarray(r["pontos"])[:33, :2] for k, r in trilha.items()}
    vis = {k: np.asarray(r["visivel"])[:33] >= 0.5 for k, r in trilha.items()}
    escala = np.median([np.linalg.norm(p[[11, 12]].mean(0) - p[[23, 24]].mean(0)) for p in pontos.values()])
    r = testemunha.resumir(testemunha.comparar(quadros, pontos, ordem, vis), float(escala))
    return r


def o_que_nao_mediu(pessoa):
    """Conferências que rodaram e não disseram nada sobre a pessoa. Lista vazia = todas mediram alguma coisa."""
    linhas, faltou = pessoa["quadros"], []
    via = pessoa.get("calibragem_via")
    if not via:
        faltou.append("VIA: nenhum ponto conferido pelos pixels")
    elif via["cobertura"] < testemunha.MINIMO_NO_QUADRO:
        faltou.append(f"VIA: só {via['cobertura']:.0%} dos pontos conferidos")
    if not pessoa.get("coerencia"):
        faltou.append("coerência das pernas: não medida")
    sem = np.mean([all(l.get("contatos", {}).get(f"pé {s}", {}).get("estado", "nao_sei") == "nao_sei" for s in "ED")
                   for l in linhas]) if linhas else 1.0
    if sem > 0.5:
        faltou.append(f"contato dos pés: 'não sei' em {sem:.0%} dos quadros")
    return faltou


def avisar_nao_medido(pessoas):
    faltas = [(p["id"], f) for p in pessoas for f in p.get("nao_medido", [])]
    if faltas:
        print("\n" + "!" * 78 + "\nATENÇÃO: conferência que NÃO mediu nada. O resultado saiu, mas sem esta prova:")
        for i, f in faltas:
            print(f"  P{i} · {f}")
        print("!" * 78)


def alinhar_segunda(trilhas, segundas):
    """Põe as pernas da segunda opinião na mesma rotulagem da primeira, senão a troca vira "modelos discordam"."""
    juntas = [j for par in md.PARES_DA_PERNA for j in par]
    outras = [j for a, b in md.PARES_DA_PERNA for j in (b, a)]
    for trilha, segunda in zip(trilhas, segundas):
        for k, pontos in (segunda or {}).items():
            if k not in trilha or not (trilha[k].get("pernas_corrigidas") or trilha[k].get("lados_corrigidos")):
                continue
            ref, outro = np.asarray(trilha[k]["pontos"])[:, :2], np.array(pontos)
            if np.linalg.norm(outro[outras, :2] - ref[juntas], axis=1).sum() < \
                    np.linalg.norm(outro[juntas, :2] - ref[juntas], axis=1).sum():
                outro[juntas] = outro[outras]
                segunda[k] = outro


def principais(trilhas, corte, largura, altura, medidas=()):
    """{quadro: índice da pessoa principal da tomada}, entre dois cortes: a com mais quadros medidos no chão e,
    no empate (ou sem chão), a que mais aparece (soma das alturas).

    O gráfico, as faixas e as vistas acompanham UMA pessoa; "a maior de cada quadro" pulava de uma para outra.
    """
    if not trilhas:
        return {}
    tomada = np.cumsum(np.asarray(corte, int))
    peso = {}
    for i, t in enumerate(trilhas):
        for k, r in t.items():
            chave = int(tomada[k]), i
            medidos, soma = peso.get(chave, (0, 0.0))
            peso[chave] = (medidos + ((i, k) in medidas),
                           soma + enq.altura_vista(volumes.vistos(r, largura, altura), r["pontos"]))
    dono = {}
    for (n, i), valor in peso.items():
        if n not in dono or valor > dono[n][0]:
            dono[n] = valor, i
    return {k: dono[int(n)][1] for k, n in enumerate(tomada) if int(n) in dono}


def desenhista_volumes(quadros, trilhas, recusas, cada, medicao=None, montar=volumes.corpo, estados=None,
                       contatos=None, camera_trechos=(), sem_grade=(), corte=None):
    """Vídeo com o corpo em blocos (ou a malha humana) por cima e, embaixo, a pessoa principal da tomada vista de lado e de cima."""
    h, w = quadros[0].shape[:2]
    escala = 1280 / max(w, h)
    tamanho = (round(w * escala / 2) * 2, round(h * escala / 2) * 2)
    if h > w:                                            # em pé: vídeo à esquerda, as duas vistas empilhadas ao lado
        largura_tela, base_y = 1280, tamanho[1]
        lado_w = largura_tela - tamanho[0] - 6
        vistas = (((tamanho[0] + 6, 0), (lado_w, base_y // 2 - 3)),
                  ((tamanho[0] + 6, base_y // 2 + 3), (lado_w, base_y // 2 - 3)))
    else:                                                # deitado: as duas vistas lado a lado, embaixo
        largura_tela, base_y = tamanho[0], tamanho[1] + 480
        vistas = (((0, tamanho[1] + 6), (tamanho[0] // 2 - 3, 480)),
                  ((tamanho[0] // 2 + 3, tamanho[1] + 6), (tamanho[0] // 2 - 3, 480)))
    fonte, pequena = saida.fonte(22, True), saida.fonte(17)
    tridimensional = []                                  # por trilha: {quadro: pontos 3D suavizados}
    for t in trilhas:
        cru = {k: volumes.pontos_3d(r) for k, r in t.items()}
        liso = {}
        for k, p in cru.items():                         # média 1-2-1, só para o desenho não tremer
            viz = [(cru[j], p_) for j, p_ in ((k - 1, 1.0), (k, 2.0), (k + 1, 1.0)) if j in cru]
            liso[k] = sum(v * p_ for v, p_ in viz) / sum(p_ for _, p_ in viz)
        tridimensional.append(liso)

    grades, relatos, medidas = medicao or ({}, [], {})
    com_tecido = [i for i, t in enumerate(trilhas) if sum("coberta" in r for r in t.values()) > len(t) / 4]
    intervalos = [r["quadros"] for r in relatos if "quadros" in r]
    linhas = {}                                          # as linhas da grade, por câmera
    foco = principais(trilhas, corte if corte is not None else [False] * len(quadros), w, h, medidas)
    serie = {}                                           # da pessoa principal: (quadril, pé)
    if medicao:
        for k in grades:
            if (foco.get(k), k) in medidas:
                partes = medidas[foco[k], k][1]
                pe = pe_mais_baixo(partes)
                serie[k] = (partes["quadril"][0] if "quadril" in partes else None, pe[0] if pe else None)

    da_maior, apoios = {}, {}                            # da pessoa principal: membros e contatos
    if estados:
        for k in range(len(quadros)):
            i = foco.get(k)
            if i is not None and k in trilhas[i]:
                da_maior[k] = estados[i][k]
                if contatos:
                    apoios[k] = contatos[i][k]
    faixa_h = (100 if estados else 0) + (100 if contatos else 0)

    def desenhar(k):
        base = Image.fromarray(quadros[k]).resize(tamanho, Image.BILINEAR)
        d = ImageDraw.Draw(base, "RGBA")
        if k in grades:
            camera, matriz = grades[k]
            if id(camera) not in linhas:
                linhas[id(camera)] = chao.linhas_da_grade(camera, longe=10.0)
            chao.desenhar(d, camera, matriz, escala, linhas[id(camera)], tamanho[0])
        if sem_grade and sem_grade[k] != "grade":
            d.text((10, 38), f"SEM GRADE: {sem_grade[k]}", fill=(255, 90, 90), font=fonte,
                   stroke_width=3, stroke_fill=(0, 0, 0))
        presentes = []
        for i, t in enumerate(trilhas):
            if k not in t:
                continue
            visto, dentro = volumes.vistos(t[k], w, h), volumes.no_quadro(t[k], w, h)
            altura = enq.altura_vista(visto, t[k]["pontos"])
            presentes.append((altura, i, montar(tridimensional[i][k] * escala, visto, dentro),
                              enq.plano(visto, altura, ALTURA_ESTIMADO)))
        for i in com_tecido:
            if k in trilhas[i] and "silhueta" in trilhas[i][k]:
                roupa.contorno(d, trilhas[i][k], tamanho, escala)
        presentes.sort(key=lambda x: x[0])
        volumes.pintar(d, [p for _, _, p, _ in presentes], lambda pontos: pontos.copy())
        for _, i, _, nome_plano in presentes:
            p = trilhas[i][k]["pontos"][:33, :2] * escala
            for nome, (_, meio_, _) in confianca.MEMBROS.items():
                if estados and estados[i][k][nome][0] == "baixa_confianca":
                    x, y = p[meio_]
                    d.ellipse([x - 11, y - 11, x + 11, y + 11], fill=(240, 150, 40, 255), outline=(0, 0, 0, 255))
                    d.text((x, y), "!", fill=(0, 0, 0), font=fonte, anchor="mm")
            for nome, (indices, _) in contato.PONTAS.items():
                if contatos and contatos[i][k][nome][0] in ("apoiado", "parado"):
                    x, y = contato._ponto(p, indices[-1])
                    tinta = contato.CORES[contatos[i][k][nome][0]] + (255,)
                    d.ellipse([x - 15, y - 6, x + 15, y + 6], outline=tinta,
                              width=4 if contatos[i][k][nome][0] == "apoiado" else 1)
            onde = (max(4, p[:, 0].min()), max(40, p[:, 1].min() - 30))
            d.text(onde, f"P{i + 1} · {nome_plano}", fill=cor(i), font=fonte,
                   stroke_width=2, stroke_fill=(0, 0, 0))
        apoio_vista = {}                                 # o que a vista de lado e de cima precisa do chão
        principal = next((p for p in presentes if p[1] == foco.get(k)), None)
        if principal and (principal[1], k) in medidas:
            z, partes = medidas[principal[1], k]
            escolhidas = [("quadril", partes.get("quadril")), ("pé", pe_mais_baixo(partes))]
            i = principal[1]
            camera, matriz = grades[k]
            visto = volumes.vistos(trilhas[i][k], w, h)
            pes = tridimensional[i][k][[j for j in volumes.PES_INDICES if visto[j]]] * escala
            baixo = pe_mais_baixo(partes)
            apoio_vista = {"no_piso": chao.para_o_piso(camera, matriz, z, tridimensional[i][k][[23, 24]].mean(0),
                                                       escala),
                           "pes": pes, "pe_m": baixo[0] if baixo else None}
            for nome, valor in escolhidas:
                if valor is None:
                    continue
                altura_m, ponto, no_chao = valor
                a_, b_ = ponto * escala, no_chao * escala
                for f in np.arange(0, 1, 0.08):            # prumo tracejado até o chão
                    d.line([tuple(a_ + (b_ - a_) * f), tuple(a_ + (b_ - a_) * min(1, f + 0.045))],
                           fill=(255, 255, 255, 230), width=2)
                d.ellipse([b_[0] - 16, b_[1] - 6, b_[0] + 16, b_[1] + 6], outline=(255, 255, 255, 255), width=2)
                meio_ = (a_ + b_) / 2
                d.text((meio_[0] + 8, meio_[1] - 10 + (20 if nome == "pé" else -20)),
                       f"{nome} {chao.metros(altura_m)}", fill=(255, 255, 255), font=fonte,
                       stroke_width=3, stroke_fill=(0, 0, 0))
        trecho = next((x["camera"] for x in camera_trechos if x["de_q"] <= k <= x["ate_q"]), None)
        d.text((10, 8), f"quadro {k}   seguidas {len(presentes)}" + (f"   câmera {trecho}" if trecho else ""),
               fill=(255, 255, 255), font=fonte,
               stroke_width=3, stroke_fill=(0, 0, 0))
        graf_h = 170 if medicao else 0
        tela = Image.new("RGB", (largura_tela, base_y + graf_h + faixa_h + 40), saida.FUNDO)
        if medicao:
            tomada = next((x for x in intervalos if x[0] <= k <= x[1]), None)
            quem_graf = f"P{foco[k] + 1}" if k in foco and len(trilhas) > 1 else ""
            tela.paste(chao.grafico(serie, k, largura_tela, graf_h, tomada=tomada, quem=quem_graf), (0, base_y + 6))
        tela.paste(base, (0, 0))
        if estados:
            tela.paste(confianca.faixa(da_maior, k, largura_tela, 94, pequena), (0, base_y + graf_h + 6))
        if contatos:
            tela.paste(contato.faixa(apoios, k, largura_tela, 94, pequena), (0, base_y + graf_h + 106))
        maior = principal[2] if principal else None
        quem = f"P{principal[1] + 1} ({principal[3]})" if principal else (f"P{foco[k] + 1}" if k in foco else "")
        for (onde, (larg_v, alt_v)), tipo, titulo in zip(
                vistas, ("lado", "cima"), ("de lado · câmera à esquerda", "de cima · câmera embaixo")):
            tela.paste(volumes.vista(maior, tipo, larg_v, alt_v, f"{quem} {titulo}", **apoio_vista), onde)
        ImageDraw.Draw(tela).text((10, base_y + graf_h + faixa_h + 12),
                                  "amarelo: tronco · azul: esquerda · rosa: direita · cinza: não visto"
                                  + (" · !: baixa confiança" if estados else "") + (" · anel: parado" if contatos else "")
                                  + (" · roxo: silhueta de quem está com perna coberta" if com_tecido else "")
                                  + " · fundo estimado", fill=(190, 195, 210), font=pequena)
        return tela

    return desenhar


def desenhista(quadros, trilhas, recusas, cada):
    h, w = quadros[0].shape[:2]
    escala = 1280 / max(w, h)
    tamanho = (round(w * escala / 2) * 2, round(h * escala / 2) * 2)
    fonte, pequena = saida.fonte(22, True), saida.fonte(16)

    def desenhar(k):
        base = Image.fromarray(quadros[k]).resize(tamanho, Image.BILINEAR)
        d = ImageDraw.Draw(base)
        deteccao = max((q for q in recusas if q <= k), default=None)
        recusadas = recusas[deteccao] if deteccao is not None and k - deteccao < cada else []
        for centro, _ in recusadas:
            x, y = centro * escala
            d.line([x - 6, y - 6, x + 6, y + 6], fill=(255, 60, 60), width=2)
            d.line([x - 6, y + 6, x + 6, y - 6], fill=(255, 60, 60), width=2)
        seguidas = 0
        for i, t in enumerate(trilhas):
            if k not in t:
                continue
            seguidas += 1
            info = resumir(t[k], w, h)
            p = t[k]["pontos"][:, :2] * escala
            firme = info["estado"] == "estimado"
            tinta = cor(i) if firme else (170, 170, 170)
            for osso in OSSOS:
                d.line([tuple(p[j]) for j in osso], fill=tinta, width=4 if firme else 2)
            x, y = p[:33, 0].min(), p[:33, 1].min() - 24
            d.text((x, y), f"P{i + 1} {info['altura_px']}px", fill=cor(i), font=pequena,
                   stroke_width=2, stroke_fill=(0, 0, 0))
        d.text((10, 8), f"quadro {k}   seguidas {seguidas}   recusadas {len(recusadas)}", fill=(255, 255, 255),
               font=fonte, stroke_width=3, stroke_fill=(0, 0, 0))
        return base

    return desenhar


SEM_CHAO = """A grade de perspectiva é obrigatória. Passe --chao ARQUIVO.json com:
  "tomadas": [{"nome", "de_s", "ate_s", "quadro_s", marcas do chão e uma altura conhecida}]
     câmera nivelada: "linhas" e "referencia" (ver tomadas/parkour_mesa.json)
     câmera inclinada: "piso": {"a": [...], "b": [...]} e "referencia" (ver tomadas/sala_s24.json)
     multidão: "pessoas" (caixas; ver marcar_pessoas.py) e "pe_no_chao": true (ver tomadas/shibuya.json)
  "sem_chao": [{"de_s", "ate_s", "motivo"}] para trechos sem piso à vista; eles saem marcados SEM GRADE."""


def soltar_no_voo(pessoas, contatos, fps):
    """No alto do salto o pé quase para e passa por apoiado. Voo confirmado pela gravidade: os dois pés soltos."""
    for i, pessoa in enumerate(pessoas):
        if not any("centro de massa" in x.get("chao", {}).get("alturas_m", {}) for x in pessoa["quadros"]):
            continue
        for salto in curvas.analisar({"fps": fps, "pessoas": pessoas}, i + 1)[2]:
            if not salto.get("confere_com_a_gravidade"):
                continue
            for x in pessoa["quadros"]:
                if salto["saida_q"] <= x["q"] <= salto["chegada_q"]:
                    for pe in ("pé E", "pé D"):
                        x["contatos"][pe] = {"estado": "solto", "superficie": None}
                        contatos[i][x["q"]][pe] = ("solto", None)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("video")
    a.add_argument("--saida", required=True)
    a.add_argument("--modelos", default=str(Path(__file__).parent / "modelos"))
    a.add_argument("--de", type=float, default=0.0)
    a.add_argument("--ate", type=float)
    a.add_argument("--cada", type=int, default=2, help="quadros entre duas buscas por pessoas")
    a.add_argument("--detector", choices=("yolox", "mediapipe"), default="yolox")
    a.add_argument("--pontos", choices=("heavy", "full"), default="heavy",
                   help="modelo de pontos: heavy erra menos e leva cerca de 4 vezes mais por esqueleto")
    a.add_argument("--altura-minima", type=int, default=60)
    a.add_argument("--inclinacao-maxima", type=float, default=60.0)
    a.add_argument("--desenho", choices=("volumes", "malha", "palito3d", "palitos"), default="volumes",
                   help="malha = corpo humano base do MPFB (arquivos baixados por obter_modelos.py); "
                        "palito3d = ossos finos com as vistas de lado e de cima; palitos = só linhas no vídeo")
    a.add_argument("--sem-segunda-opiniao", action="store_true",
                   help="não rodar o outro modelo de pontos (mais rápido, sem o sinal 'modelos discordam')")
    a.add_argument("--chao", help="obrigatório: JSON das tomadas (grade de perspectiva); ver tomadas/")
    a.add_argument("--sem-maos", action="store_true",
                   help="não rastrear os dedos (21 pontos por mão com o modelo de mão; ver dedos.py)")
    a = a.parse_args(argv)
    if a.cada < 1:
        raise SystemExit("--cada precisa ser 1 ou mais.")

    if not a.chao:
        raise SystemExit(SEM_CHAO)
    especificacao = json.loads(Path(a.chao).read_text(encoding="utf-8"))
    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    h, w = quadros[0].shape[:2]
    cobertura = chao.cobertura(especificacao, a.de, fps, len(quadros))
    if chao.faltando(cobertura, a.de, fps):               # antes de rodar os modelos, que levam minutos
        raise SystemExit(f"Trechos (s) sem grade e sem motivo: {chao.faltando(cobertura, a.de, fps)}\n{SEM_CHAO}")
    modelo = rastreio.Modelo("corpo", a.modelos, a.pontos)
    if a.detector == "yolox":
        trilhas, recusas, corte = seguir_caixas(quadros, DetectorYolox(a.modelos), modelo, a.cada, a.altura_minima,
                                                rosto=Detector(a.modelos))
    else:
        trilhas, recusas, corte = seguir(quadros, Detector(a.modelos), modelo, a.cada,
                                         a.altura_minima, a.inclinacao_maxima)
    trilhas, declarados = juntar_alvo(trilhas, quadros, especificacao, a.de, fps, modelo, a.altura_minima)
    if declarados:
        print(f"  alvo declarado na tomada: {declarados} quadros medidos a partir da caixa marcada")
    trilhas, limpos = limpeza.limpar(trilhas, VIDA_MINIMA)
    if any(limpos.values()):
        print("  retirado antes de medir:", limpos)
    lados = corrigir_vista(trilhas, especificacao, a.de, fps)
    if lados:
        print(f"  frente/costas corrigido pela vista declarada em {lados} quadros-pessoa")
    pernas = corrigir_pernas(trilhas, especificacao, a.de, fps)
    if pernas:
        print(f"  pernas trocadas entre si, desfeitas em {pernas} quadros-pessoa")
    filtrados = filtrar_profundidade(trilhas, quadros, especificacao, a.de, fps)
    if filtrados:
        print(f"  pulo de profundidade em braço ou perna filtrado em {filtrados} quadros-pessoa")
    cobertas = roupa.marcar(trilhas)
    if cobertas["perna_esq"] or cobertas["perna_dir"]:
        print(f"  perna coberta (não entra como medida): esquerda em {cobertas['perna_esq']}, direita em "
              f"{cobertas['perna_dir']} de {cobertas['quadros_pessoa']} quadros-pessoa")
    camera_trechos = camera.trechos(camera.deslocamentos(quadros, trilhas, corte, fps), fps, corte)
    for t in especificacao.get("tomadas", []):                # câmera que segue: o fluxo a lê como "parada"
        if t.get("camera_segue"):
            for x in camera_trechos:
                if t["de_s"] <= a.de + (x["de_q"] + x["ate_q"]) / 2 / fps <= t["ate_s"]:
                    x["camera"] = "segue a pessoa (declarado)"
    segundas = [None] * len(trilhas)
    if not a.sem_segunda_opiniao:
        outro = "full" if a.pontos == "heavy" else "heavy"
        if (Path(a.modelos) / f"pose_landmark_{outro}.tflite").is_file():
            segundas = segunda_opiniao(quadros, trilhas, rastreio.Modelo("corpo", a.modelos, outro))
        else:
            print(f"  sem o modelo {outro}: a discordância entre modelos não será medida")
    corrigir_segunda(segundas, especificacao, a.de, fps)
    alinhar_segunda(trilhas, segundas)
    estados = [confianca.estados(t, w, h, s) for t, s in zip(trilhas, segundas)]
    pessoas, motivos = [], {}
    for i, t in enumerate(trilhas):
        linhas = [dict(q=k, t=round(k / fps, 3), **resumir(t[k], w, h),
                       membros={n: {"estado": e, "motivos": m,
                                    "serve_para_velocidade": confianca.para_velocidade(estados[i], k, n)}
                                for n, (e, m) in estados[i][k].items()})
                  for k in sorted(t)]
        for linha in linhas:
            r = t[linha["q"]]
            if r.get("lados_corrigidos"):
                linha["lados_corrigidos"] = True
            if r.get("pernas_corrigidas"):
                linha["pernas_corrigidas"] = True
            if r.get("profundidade_filtrada"):
                linha["profundidade_filtrada"] = True
            if r.get("caixa_declarada"):
                linha["caixa_declarada"] = True
            if "coberta" in r:
                linha["coberta"] = sorted(r["coberta"])
        pessoas.append({"id": i + 1, "de_q": linhas[0]["q"], "ate_q": linhas[-1]["q"],
                        "altura_px_mediana": int(np.median([x["altura_px"] for x in linhas])),
                        "fracao_estimado": round(float(np.mean([x["estado"] == "estimado" for x in linhas])), 2),
                        "quadros": linhas})
    for lista in recusas.values():
        for _, motivo in lista:
            motivos[motivo] = motivos.get(motivo, 0) + 1

    destino = Path(a.saida)
    destino.mkdir(parents=True, exist_ok=True)

    def gravar_dados():
        (destino / "varios_dados.json").write_text(json.dumps(
            {"quadros": len(quadros), "fps": round(fps, 3), "inicio_s": a.de, "tamanho_lido": [w, h],
             "cortes": [k for k, c in enumerate(corte) if c], "recusas_na_deteccao": motivos,
             "camera": camera_trechos, "retirado": limpos, "cobertas": cobertas,
             "pessoas": pessoas}, ensure_ascii=False), encoding="utf-8")
    novos = quadros_novos(quadros)
    for pessoa, t in zip(pessoas, trilhas):
        pessoa["coerencia"] = coerencia.medir(t, {k: vista_de(especificacao, a.de, fps, k) for k in t}, novos)
        aviso = coerencia.resumo(f"P{pessoa['id']}", pessoa["coerencia"])
        if aviso:
            print(aviso)
    for pessoa, t in zip(pessoas, trilhas):
        pessoa["calibragem_via"] = calibrar(quadros, t, sorted(novos))
        print(testemunha.linha(f"P{pessoa['id']}", pessoa["calibragem_via"]))
    medicao = medir_chao(quadros, trilhas, especificacao, a.de, fps)
    superficies = contato.superficies_marcadas(especificacao, w, h)
    for relato in medicao[1]:
        print("  chão:", relato)
    sem = [k for k, e in enumerate(cobertura) if e == "grade" and k not in medicao[0]]
    if sem:
        raise SystemExit(f"A grade não saiu em {len(sem)} quadros (do quadro {sem[0]} ao {sem[-1]}, "
                         f"{a.de + sem[0] / fps:.2f} a {a.de + sem[-1] / fps:.2f} s). Sem junta do piso à vista o "
                         f"acompanhamento para: declare o trecho em 'sem_chao', com o motivo. Relato: {medicao[1]}")
    gravar_pontos(Path(a.saida) / "varios_pontos.npz", trilhas, medicao, w, h)
    if not a.sem_maos:
        gravar_maos(Path(a.saida) / "varios_pontos.npz", trilhas, estados, quadros, a.modelos)
    contatos = contato.estados(quadros, trilhas, estados, medicao, superficies,
                               any(t.get("contato") == "pixels" for t in especificacao.get("tomadas", [])))
    medicao = (medicao[0], medicao[1], so_o_confiavel(medicao[2], estados))
    for pessoa, por_quadro in zip(pessoas, contatos):
        for linha in pessoa["quadros"]:
            linha["contatos"] = {n: {"estado": e, "superficie": s} for n, (e, s) in por_quadro[linha["q"]].items()}
            medida_ = medicao[2].get((pessoa["id"] - 1, linha["q"]))
            if medida_:
                tronco_ = inclinacao_do_tronco(volumes.pontos_3d(trilhas[pessoa["id"] - 1][linha["q"]]))
                linha["chao"] = {"distancia_m": round(float(medida_[0]), 2), "tronco_graus": round(tronco_, 1),
                                 "alturas_m": {n: round(float(v[0]), 3) for n, v in medida_[1].items()}}
    soltar_no_voo(pessoas, contatos, fps)
    for pessoa, t in zip(pessoas, trilhas):
        apoiados = [l["q"] for l in pessoa["quadros"] if l["q"] in novos
                    and all(l["contatos"].get(f"pé {s}", {}).get("estado") == "apoiado" for s in "ED")]
        medida_pes = coerencia.contra_o_chao(t, apoiados, medicao[0])
        if medida_pes:
            pessoa["pes_contra_a_grade"] = medida_pes
            print(coerencia.resumo_chao(f"P{pessoa['id']}", medida_pes))
    linhas_ = [(pessoa["id"] - 1, linha) for pessoa in pessoas for linha in pessoa["quadros"]]
    if a.desenho != "palitos":
        for i, linha in linhas_:
            desvio = volumes.cabeca_no_limite(volumes.pontos_3d(trilhas[i][linha["q"]]))[1]
            linha["cabeca_movida_no_desenho_troncos"] = round(desvio, 3)
        movidas = np.array([l["cabeca_movida_no_desenho_troncos"] for _, l in linhas_])
        if movidas.size:
            print(f"cabeça corrigida em profundidade no desenho: mediana {np.median(movidas):.2f} tronco, mais de 0.10 tronco "
                  f"(~5 cm) em {(movidas > 0.10).sum()} de {movidas.size} quadros-pessoa; cabeça para frente/trás "
                  "vista de lado não é medida confiável (as medidas não mudam)")
    for pessoa in pessoas:
        pessoa["nao_medido"] = o_que_nao_mediu(pessoa)
    gravar_dados()
    if a.desenho != "palitos":
        montar = (malha.Molde(a.modelos).corpo if a.desenho == "malha"
                  else volumes.palito if a.desenho == "palito3d" else volumes.corpo)
        desenhar = desenhista_volumes(quadros, trilhas, recusas, a.cada, medicao, montar, estados, contatos, camera_trechos, cobertura, corte)
    else:
        desenhar = desenhista(quadros, trilhas, recusas, a.cada)
    saida.gravar_video(destino / "varios_analise.mp4", desenhar, len(quadros), fps)
    saida.folha(destino / "varios_folha.png", desenhar,
                [int(x) for x in np.linspace(0, len(quadros) - 1, 16)])
    for i, t in enumerate(trilhas):
        if sum("coberta" in r for r in t.values()) > len(t) / 4:
            roupa.grafico(roupa.series(t, len(quadros)), fps, f"Tecido · P{i + 1}").save(destino / f"roupa_P{i + 1}.png")
    print(f"{len(pessoas)} trilhas, {sum(corte)} quadros de corte, recusas: {motivos}")
    for p in pessoas:
        print(f"  P{p['id']}: q{p['de_q']}-{p['ate_q']} altura {p['altura_px_mediana']} px "
              f"estimado {p['fracao_estimado']:.0%}")
    avisar_nao_medido(pessoas)


if __name__ == "__main__":
    main()
