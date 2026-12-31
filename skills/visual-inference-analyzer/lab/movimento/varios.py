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
import confianca
import contato
import enquadramento as enq
import malha
import medidas as md
import rastreio
import saida
import volumes
from detector import Detector, DetectorYolox, iou

CORTE = 0.35            # diferença de histograma (0–1) que encerra todas as pessoas seguidas
ALTURA_ESTIMADO = 120   # abaixo disso, em pixels do vídeo lido, os ângulos saem como baixa confiança
VIDA_MINIMA = 8         # quadros; quem dura menos é descartado
OSSOS = ([11, 13, 15], [12, 14, 16], [11, 12, 24, 23, 11], [23, 25, 27], [24, 26, 28])
JUNTAS = {"cotovelo_e": (11, 13, 15), "cotovelo_d": (12, 14, 16),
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
        fora.append(bool(pico or np.abs(hist[i + 1] - hist[i]).sum() / 2 > CORTE))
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
    medidas = {}
    for i, t in enumerate(trilhas):
        visto = {k: volumes.vistos(r, w, h) for k, r in t.items()}
        pontos = {k: volumes.pontos_3d(r) for k, r in t.items() if k in grades}
        for k, z in chao.distancias(t, pontos, visto, grades, especificacao.get("altura_pessoa_m", 1.7)).items():
            camera, matriz = grades[k]
            medidas[i, k] = (z, chao.alturas(camera, matriz, z, t[k], visto[k]))
    return grades, relatos, medidas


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


def desenhista_volumes(quadros, trilhas, recusas, cada, medicao=None, montar=volumes.corpo, estados=None,
                       contatos=None, camera_trechos=()):
    """Vídeo com o corpo em blocos (ou a malha humana) por cima e, embaixo, a pessoa maior vista de lado e de cima."""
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
    intervalos = [r["quadros"] for r in relatos if "quadros" in r]
    linhas = {}                                          # as linhas da grade, por câmera
    serie = {}                                           # da maior pessoa de cada quadro: (quadril, pé)
    if medicao:
        for k in grades:
            vivos = [(enq.altura_vista(volumes.vistos(t[k], w, h), t[k]["pontos"]), i)
                     for i, t in enumerate(trilhas) if k in t and (i, k) in medidas]
            if vivos:
                partes = medidas[max(vivos)[1], k][1]
                pe = pe_mais_baixo(partes)
                serie[k] = (partes["quadril"][0] if "quadril" in partes else None, pe[0] if pe else None)

    da_maior, apoios = {}, {}                            # da maior pessoa de cada quadro: membros e contatos
    if estados:
        for k in range(len(quadros)):
            vivos = [(enq.altura_vista(volumes.vistos(t[k], w, h), t[k]["pontos"]), i)
                     for i, t in enumerate(trilhas) if k in t]
            if vivos:
                da_maior[k] = estados[max(vivos)[1]][k]
                if contatos:
                    apoios[k] = contatos[max(vivos)[1]][k]
    faixa_h = (100 if estados else 0) + (100 if contatos else 0)

    def desenhar(k):
        base = Image.fromarray(quadros[k]).resize(tamanho, Image.BILINEAR)
        d = ImageDraw.Draw(base, "RGBA")
        if k in grades:
            camera, matriz = grades[k]
            if id(camera) not in linhas:
                linhas[id(camera)] = chao.linhas_da_grade(camera, longe=10.0)
            chao.desenhar(d, camera, matriz, escala, linhas[id(camera)], tamanho[0])
        presentes = []
        for i, t in enumerate(trilhas):
            if k not in t:
                continue
            visto, dentro = volumes.vistos(t[k], w, h), volumes.no_quadro(t[k], w, h)
            altura = enq.altura_vista(visto, t[k]["pontos"])
            presentes.append((altura, i, montar(tridimensional[i][k] * escala, visto, dentro),
                              enq.plano(visto, altura, ALTURA_ESTIMADO)))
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
        chao_y = None
        if presentes and (presentes[-1][1], k) in medidas:
            z, partes = medidas[presentes[-1][1], k]
            escolhidas = [("quadril", partes.get("quadril")), ("pé", pe_mais_baixo(partes))]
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
                if nome == "quadril":
                    chao_y = float(b_[1])
        trecho = next((x["camera"] for x in camera_trechos if x["de_q"] <= k <= x["ate_q"]), None)
        d.text((10, 8), f"quadro {k}   seguidas {len(presentes)}" + (f"   câmera {trecho}" if trecho else ""),
               fill=(255, 255, 255), font=fonte,
               stroke_width=3, stroke_fill=(0, 0, 0))
        graf_h = 170 if medicao else 0
        tela = Image.new("RGB", (largura_tela, base_y + graf_h + faixa_h + 40), saida.FUNDO)
        if medicao:
            tomada = next((x for x in intervalos if x[0] <= k <= x[1]), None)
            tela.paste(chao.grafico(serie, k, largura_tela, graf_h, tomada=tomada), (0, base_y + 6))
        tela.paste(base, (0, 0))
        if estados:
            tela.paste(confianca.faixa(da_maior, k, largura_tela, 94, pequena), (0, base_y + graf_h + 6))
        if contatos:
            tela.paste(contato.faixa(apoios, k, largura_tela, 94, pequena), (0, base_y + graf_h + 106))
        maior = presentes[-1][2] if presentes else None
        quem = f"P{presentes[-1][1] + 1} ({presentes[-1][3]})" if presentes else ""
        for (onde, (larg_v, alt_v)), tipo, titulo, chao_ in zip(
                vistas, ("lado", "cima"), ("de lado · câmera à esquerda", "de cima · câmera embaixo"), (chao_y, None)):
            tela.paste(volumes.vista(maior, tipo, larg_v, alt_v, f"{quem} {titulo}", chao_), onde)
        ImageDraw.Draw(tela).text((10, base_y + graf_h + faixa_h + 12),
                                  "amarelo: tronco · azul: esquerda · rosa: direita · cinza: não visto"
                                  + (" · !: baixa confiança" if estados else "") + (" · anel: parado" if contatos else "")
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
    a.add_argument("--desenho", choices=("volumes", "malha", "palitos"), default="volumes",
                   help="malha = corpo humano base do MPFB (arquivos baixados por obter_modelos.py)")
    a.add_argument("--sem-segunda-opiniao", action="store_true",
                   help="não rodar o outro modelo de pontos (mais rápido, sem o sinal 'modelos discordam')")
    a.add_argument("--chao", help="JSON com as tomadas marcadas (ver tomadas/parkour_mesa.json): grade e alturas")
    a = a.parse_args(argv)
    if a.cada < 1:
        raise SystemExit("--cada precisa ser 1 ou mais.")

    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    h, w = quadros[0].shape[:2]
    modelo = rastreio.Modelo("corpo", a.modelos, a.pontos)
    if a.detector == "yolox":
        trilhas, recusas, corte = seguir_caixas(quadros, DetectorYolox(a.modelos), modelo, a.cada, a.altura_minima,
                                                rosto=Detector(a.modelos))
    else:
        trilhas, recusas, corte = seguir(quadros, Detector(a.modelos), modelo, a.cada,
                                         a.altura_minima, a.inclinacao_maxima)
    camera_trechos = camera.trechos(camera.deslocamentos(quadros, trilhas, corte), fps, corte)
    segundas = [None] * len(trilhas)
    if not a.sem_segunda_opiniao:
        outro = "full" if a.pontos == "heavy" else "heavy"
        if (Path(a.modelos) / f"pose_landmark_{outro}.tflite").is_file():
            segundas = segunda_opiniao(quadros, trilhas, rastreio.Modelo("corpo", a.modelos, outro))
        else:
            print(f"  sem o modelo {outro}: a discordância entre modelos não será medida")
    estados = [confianca.estados(t, w, h, s) for t, s in zip(trilhas, segundas)]
    pessoas, motivos = [], {}
    for i, t in enumerate(trilhas):
        linhas = [dict(q=k, t=round(k / fps, 3), **resumir(t[k], w, h),
                       membros={n: {"estado": e, "motivos": m,
                                    "serve_para_velocidade": confianca.para_velocidade(estados[i], k, n)}
                                for n, (e, m) in estados[i][k].items()})
                  for k in sorted(t)]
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
            {"quadros": len(quadros), "fps": round(fps, 3), "tamanho_lido": [w, h],
             "cortes": [k for k, c in enumerate(corte) if c], "recusas_na_deteccao": motivos,
             "camera": camera_trechos,
             "pessoas": pessoas}, ensure_ascii=False), encoding="utf-8")
    medicao, superficies = None, []
    if a.chao:
        especificacao = json.loads(Path(a.chao).read_text(encoding="utf-8"))
        medicao = medir_chao(quadros, trilhas, especificacao, a.de, fps)
        superficies = contato.superficies_marcadas(especificacao, w, h)
        for relato in medicao[1]:
            print("  chão:", relato)
    contatos = contato.estados(quadros, trilhas, estados, medicao, superficies)
    for pessoa, por_quadro in zip(pessoas, contatos):
        for linha in pessoa["quadros"]:
            linha["contatos"] = {n: {"estado": e, "superficie": s} for n, (e, s) in por_quadro[linha["q"]].items()}
    gravar_dados()
    if a.desenho in ("volumes", "malha"):
        montar = malha.Molde(a.modelos).corpo if a.desenho == "malha" else volumes.corpo
        desenhar = desenhista_volumes(quadros, trilhas, recusas, a.cada, medicao, montar, estados, contatos, camera_trechos)
    else:
        desenhar = desenhista(quadros, trilhas, recusas, a.cada)
    saida.gravar_video(destino / "varios_analise.mp4", desenhar, len(quadros), fps)
    saida.folha(destino / "varios_folha.png", desenhar,
                [int(x) for x in np.linspace(0, len(quadros) - 1, 16)])
    print(f"{len(pessoas)} trilhas, {sum(corte)} quadros de corte, recusas: {motivos}")
    for p in pessoas:
        print(f"  P{p['id']}: q{p['de_q']}-{p['ate_q']} altura {p['altura_px_mediana']} px "
              f"estimado {p['fracao_estimado']:.0%}")


if __name__ == "__main__":
    main()
