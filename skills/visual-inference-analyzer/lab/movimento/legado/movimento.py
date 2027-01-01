"""VIA Movimento (laboratório): vídeo → rastreio → vídeo de análise, folha de quadros e dados.

  python movimento.py mao   VIDEO --saida PASTA [--mao esquerda|direita]
  python movimento.py corpo VIDEO --saida PASTA [--de 7 --ate 12] [--inicio X,Y,LADO] [--vista costas|frente]

Experimental. A profundidade é sempre estimada (uma câmera só) e nada aqui foi validado contra captura 3D.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import medidas as md
import rastreio
import saida as sd
import testemunha

DEDOS = {"polegar": [1, 2, 3, 4], "indicador": [0, 5, 6, 7, 8], "medio": [0, 9, 10, 11, 12],
         "anelar": [0, 13, 14, 15, 16], "minimo": [0, 17, 18, 19, 20]}
LIGA_MAO = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
LIGA_CORPO = [[11, 13, 15], [12, 14, 16], [11, 12], [23, 24], [11, 23], [12, 24],
              [23, 25, 27, 29, 31, 27], [24, 26, 28, 30, 32, 28]]
# articulações do corpo: nome -> três pontos (flexão no do meio)
CORPO = {"cotovelo_esq": (11, 13, 15), "cotovelo_dir": (12, 14, 16), "quadril_esq": (11, 23, 25),
         "quadril_dir": (12, 24, 26), "joelho_esq": (23, 25, 27), "joelho_dir": (24, 26, 28)}
TRONCO = (11, 12, 23, 24)


def visto(r, i):
    """O ponto conta como visto: o modelo o dá por visível e ele está dentro do quadro."""
    return bool(r["visivel"][i] >= 0.5 and ("dentro" not in r or r["dentro"][i]))


def medir(tipo, resultados, unicos, fps, mao=None, vista=None):
    """Calcula tudo só nos quadros únicos, com o tempo real de cada um."""
    rs = [resultados[k] for k in unicos]
    corrigido = [False] * len(rs)
    if tipo == "corpo" and vista:
        rs, corrigido = map(list, zip(*(md.corrigir_lados(r, vista) for r in rs)))
    tempos = np.array(unicos) / fps
    mundos = [md.alinhar_no_plano(r["mundo"], r["pontos"][:len(r["mundo"])]) for r in rs]
    if tipo == "mao":
        lateral = float(np.median([r["lateral"] for r in rs]))
        # convenção conferida num único vídeo (mão esquerda dava valor baixo); --mao corrige
        mao = mao or ("esquerda" if lateral < 0.5 else "direita")
        brutos = np.array([md.triedro_mao(w, mao) for w in mundos])
    else:
        brutos = np.array([md.triedro_tronco(w) for w in mundos])
    presenca = np.array([r["presenca"] for r in rs])
    salto = md.saltos(brutos)
    lisos = md.suavizar_triedros(brutos)
    if tipo == "mao":
        duvidoso = lisos[:, 2, 2] > -0.3                       # dorso ou de lado
        juntas = {n: [sum(md.angulo(w[a], w[b], w[c]) for a, b, c in zip(i, i[1:], i[2:])) for w in mundos]
                  for n, i in DEDOS.items()}
    else:
        duvidoso = np.array([not all(visto(r, i) for i in TRONCO) for r in rs])
        juntas = {n: [md.angulo(w[a], w[b], w[c]) for w in mundos] for n, (a, b, c) in CORPO.items()}
    estado = md.estados(presenca, salto, duvidoso)
    motivo = []
    for k, e in enumerate(estado):
        perto = salto[max(0, k - md.VIZINHOS):k + md.VIZINHOS + 1].max() > md.SALTO_MAXIMO
        motivo.append("" if e != "baixa_confianca" else
                      "salto brusco" if perto else ("dorso ou de lado" if tipo == "mao" else "tronco coberto"))
        if corrigido[k] and e != "nao_sei":
            estado[k], motivo[k] = "baixa_confianca", "lados corrigidos"
    juntas = {n: md.suavizar(v) for n, v in juntas.items()}
    conf = {}
    for n, v in juntas.items():
        if tipo == "mao":
            conf[n] = list(estado)
        else:
            conf[n] = [e if e == "nao_sei" else
                       ("estimado" if min(visto(r, i) for i in CORPO[n]) and not c else "baixa_confianca")
                       for e, r, c in zip(estado, rs, corrigido)]
    vel, eixo = md.velocidade_angular(lisos, tempos)
    return {"mao": mao, "motivo": motivo, "resultados": rs, "corrigidos": int(sum(corrigido)), "vista": vista,
            "tempos": tempos, "mundos": mundos, "triedro": lisos, "estado": estado,
            "juntas": juntas, "conf": conf, "vel": vel, "eixo": eixo, "salto": salto}


def avisos(tipo, m):
    fora = []
    if tipo != "corpo":
        return fora
    ordem = [bool(r["pontos"][11][0] < r["pontos"][12][0]) for r in m["resultados"] if r["presenca"] >= 0.5]
    if not m["vista"] and len(set(ordem)) > 1:
        fora.append("O modelo alternou entre frente e costas. Declare --vista costas ou frente; sem isso, "
                    "esquerda e direita podem estar trocadas.")
    if m["corrigidos"]:
        fora.append(f"Lados corrigidos em {m['corrigidos']} de {len(m['estado'])} quadros únicos pela vista declarada.")
    pulsos = [r["visivel"][i] for r in m["resultados"] for i in (15, 16)]
    if np.median(pulsos) < 0.5:
        fora.append("Pulsos pouco visíveis para o modelo: não use os ângulos dos braços.")
    return fora


CORES_CURVA = [(120, 200, 255), (255, 120, 200)]


def trechos(curva, indice, sem_dado, x0, y0, passo, h, topo):
    """Pontos da curva partidos onde não houve detecção: ali não se desenha número nenhum."""
    atual = []
    for j in range(len(indice)):
        i = int(indice[j])
        if sem_dado[i]:
            if len(atual) > 1:
                yield atual
            atual = []
        else:
            atual.append((x0 + j * passo, y0 + h - curva[i] / topo * h))
    if len(atual) > 1:
        yield atual


def grafico(d, curvas, cores, estados, indice, k, caixa, sem_dado):
    """Curvas do vídeo inteiro com marcas de baixa confiança e o cursor no quadro k."""
    x0, y0, largura, h = caixa
    total = len(indice)
    passo = largura / total
    for j in range(total):
        if estados[int(indice[j])] != "estimado":
            d.rectangle([x0 + j * passo, y0, x0 + (j + 1) * passo, y0 + h], fill=(60, 45, 25))
    topo = max(max(float(np.max(c)) for c in curvas), 1e-6)
    for c, cor in zip(curvas, cores):
        for pontos in trechos(c, indice, sem_dado, x0, y0, passo, h, topo):
            d.line(pontos, fill=cor, width=2)
    d.line([(x0 + k * passo, y0), (x0 + k * passo, y0 + h)], fill="white", width=2)


def montar_desenho(tipo, quadros, resultados, unicos, m, fps):
    """Devolve uma função que desenha o quadro k do vídeo original."""
    altura, largura = quadros[0].shape[:2]
    painel = (720, 520) if tipo == "mao" else (400, 712)
    caixa = sd.recorte_fixo(resultados, largura, altura, painel[0] / painel[1])
    indice = np.searchsorted(unicos, np.arange(len(quadros)), side="right") - 1
    total = len(quadros)
    sem_dado = [e == "nao_sei" for e in m["estado"]]

    def base(k):
        i = int(indice[k])
        img = Image.new("RGB", (sd.LARGURA, sd.ALTURA), sd.FUNDO)
        ligacoes = LIGA_MAO if tipo == "mao" else LIGA_CORPO
        img.paste(sd.original(quadros[k], m["resultados"][i], ligacoes, caixa, painel), (0, 0))
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 396, 40], fill=(0, 0, 0))
        repetido = " · repetido" if unicos[i] != k else ""
        d.text((10, 8), f"quadro {k:04d} · {k / fps:.2f}s{repetido}", font=sd.fonte(21, True), fill="white")
        return i, img, d

    def situacao(d, i, y):
        estado = m["estado"][i]
        texto, cor = sd.ROTULO[estado]
        if m["motivo"][i]:
            texto += f": {m['motivo'][i]}"
        d.text((360, y), texto, font=sd.fonte(23, True), fill=cor, anchor="ma")
        if estado != "nao_sei":
            rotulo = "velocidade de giro" if estado == "estimado" else "giro (não confiável)"
            d.text((360, y + 32), f"{rotulo}: {m['vel'][i]:.0f}°/s", font=sd.fonte(21), fill="white", anchor="ma")

    def esfera(d, i, x, y, raio, vista):
        if m["estado"][i] != "nao_sei":
            rastro = [m["triedro"][j][:, 1] for j in range(max(0, i - 30), i + 1)]
            sd.esfera(d, m["triedro"][i], rastro, m["eixo"][i], m["vel"][i], m["estado"][i] != "estimado", x, y, raio, vista)

    def mao(k):
        i, img, d = base(k)
        for titulo, vista, x in (("vista da câmera", sd.CAMERA, 180), ("vista de cima (câmera embaixo)", sd.DE_CIMA, 540)):
            d.text((x, 532), titulo, font=sd.fonte(19), fill=(200, 200, 210), anchor="ma")
            esfera(d, i, x, 717, 125, vista)
        situacao(d, i, 892)
        d.text((360, 954), "X polegar · Y dedos · Z sai da palma · rastro: ponta do Y", font=sd.fonte(16),
               fill=(170, 175, 190), anchor="ma")
        curvas = [m["vel"], np.mean([m["juntas"][n] for n in list(DEDOS)[1:]], 0)]
        grafico(d, curvas[:1], [(255, 235, 90)], m["estado"], indice, k, (20, 990, 680, 254), sem_dado)
        grafico_sobre(d, curvas[1], (120, 200, 255), k, (20, 990, 680, 254))
        d.text((20, 1250), "amarelo: giro · azul: dedos dobrados · marrom: baixa confiança", font=sd.fonte(16),
               fill=(170, 175, 190))
        return img

    def grafico_sobre(d, curva, cor, k, caixa_g):
        x0, y0, larg, h = caixa_g
        topo = max(float(np.max(curva)), 1e-6)
        for pontos in trechos(curva, indice, sem_dado, x0, y0, larg / total, h, topo):
            d.line(pontos, fill=cor, width=2)

    def corpo(k):
        i, img, d = base(k)
        d.text((560, 10), "tronco, de cima", font=sd.fonte(19), fill=(200, 200, 210), anchor="ma")
        d.text((560, 34), "(câmera embaixo)", font=sd.fonte(15), fill=(150, 155, 170), anchor="ma")
        esfera(d, i, 560, 188, 105, sd.DE_CIMA)
        d.text((560, 336), "corpo de lado (3D estimado)", font=sd.fonte(17), fill=(200, 200, 210), anchor="ma")
        boneco(d, m["mundos"][i], m["resultados"][i], 560, 530)
        situacao(d, i, 722)
        d.text((360, 784), "esfera: X lado esquerdo · Y para cima · Z sai do peito", font=sd.fonte(16),
               fill=(170, 175, 190), anchor="ma")
        for titulo, nomes, y in (("joelhos dobrados", ("joelho_esq", "joelho_dir"), 812),
                                 ("cotovelos dobrados", ("cotovelo_esq", "cotovelo_dir"), 1040)):
            d.text((20, y), f"{titulo}: azul esq., rosa dir. · marrom: não confiar", font=sd.fonte(17), fill=(200, 200, 210))
            # a faixa marrom é a confiança destas juntas, não a do tronco
            fraco = ["estimado" if all(m["conf"][n][j] == "estimado" for n in nomes) else "baixa_confianca"
                     for j in range(len(unicos))]
            grafico(d, [m["juntas"][n] for n in nomes], CORES_CURVA, fraco, indice, k, (20, y + 28, 680, 184), sem_dado)
        return img

    return mao if tipo == "mao" else corpo


def boneco(d, mundo, resultado, cx, cy):
    """Esqueleto 3D estimado visto de lado: mostra a passada que a vista de costas esconde."""
    if resultado["presenca"] < 0.5:
        return
    centro = (mundo[23] + mundo[24]) / 2
    p = (mundo - centro) @ sd.DE_LADO.T
    escala = 165
    for cadeia in LIGA_CORPO:
        for a, b in zip(cadeia, cadeia[1:]):
            esquerdo = a % 2 == 1 and b % 2 == 1
            cor = (120, 200, 255) if esquerdo else (255, 120, 200) if a % 2 == 0 and b % 2 == 0 else (190, 190, 200)
            if min(resultado["visivel"][a], resultado["visivel"][b]) < 0.5:
                cor = tuple(c // 2 for c in cor)
            d.line([(cx + p[a][0] * escala, cy + p[a][1] * escala), (cx + p[b][0] * escala, cy + p[b][1] * escala)],
                   fill=cor, width=5)


def resumo(tipo, m, total, unicos, fps):
    cont = {e: m["estado"].count(e) for e in ("estimado", "baixa_confianca", "nao_sei")}
    por_quadro = []
    for i, k in enumerate(unicos):
        item = {"q": int(k), "t": round(float(m["tempos"][i]), 3), "estado": m["estado"][i]}
        if m["motivo"][i]:
            item["motivo"] = m["motivo"][i]
        if m["estado"][i] != "nao_sei":
            t = m["triedro"][i]
            item["eixos"] = {n: [round(float(v), 3) for v in t[:, j]] for j, n in enumerate(
                ("polegar", "dedos", "palma") if tipo == "mao" else ("esquerda", "cima", "peito"))}
            item["giro_graus_s"] = round(float(m["vel"][i]))
            item["juntas_graus"] = {n: round(float(v[i])) for n, v in m["juntas"].items()}
            if tipo == "corpo":
                item["juntas_baixa_confianca"] = [n for n in m["conf"] if m["conf"][n][i] != "estimado"]
        por_quadro.append(item)
    return {"tipo": tipo, "fps": round(fps, 3), "quadros_no_video": total, "quadros_unicos": len(unicos),
            "quadros_repetidos": total - len(unicos), "estados": cont,
            **({"mao": m["mao"]} if tipo == "mao" else {"vista_declarada": m["vista"]}),
            "avisos": avisos(tipo, m),
            "convencao": "camera: X direita, Y baixo, Z para longe. Profundidade sempre estimada.",
            "por_quadro": por_quadro}


def calibrar(tipo, quadros, m, unicos, dados):
    """Acrescenta aos dados a conferência da VIA pelos pixels e o piso de ruído do próprio vídeo."""
    n = 21 if tipo == "mao" else 33
    achou = {k: r for k, r in zip(unicos, m["resultados"]) if r["presenca"] >= 0.5}
    pontos = {k: r["pontos"][:n, :2] for k, r in achou.items()}
    vis = None if tipo == "mao" else {k: np.array([visto(r, i) for i in range(n)]) for k, r in achou.items()}
    if tipo == "mao":
        escala = np.median([np.linalg.norm(p[9] - p[0]) for p in pontos.values()])
    else:
        escala = np.median([np.linalg.norm(p[[11, 12]].mean(0) - p[[23, 24]].mean(0)) for p in pontos.values()])
    pares = testemunha.comparar(quadros, pontos, unicos, vis)
    r = testemunha.resumir(pares, float(escala))
    giro = {x["q"]: x["giro_graus_s"] for x in dados["por_quadro"] if "giro_graus_s" in x}
    ruido = testemunha.piso(pares, giro)
    for x in dados["por_quadro"]:
        if r and x["q"] in r["sobra_por_quadro_px"]:
            x["sobra_via_px"] = r["sobra_por_quadro_px"][x["q"]]
        if ruido and x["q"] in giro:
            x["giro_dentro_do_ruido"] = bool(giro[x["q"]] <= ruido["p95"])
    if r:
        del r["sobra_por_quadro_px"]
    dados["calibragem_via"] = {"pontos": r, "ruido_do_giro_graus_s": ruido}
    print(testemunha.linha(tipo, r))


def escolher_quadros(total, quantos=8):
    return [int(round(v)) for v in np.linspace(0, total - 1, min(quantos, total))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("tipo", choices=("mao", "corpo"))
    p.add_argument("video")
    p.add_argument("--saida", required=True)
    p.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    p.add_argument("--de", type=float, default=0.0)
    p.add_argument("--ate", type=float)
    p.add_argument("--inicio", help="X,Y,LADO da região inicial, em pixels do vídeo")
    p.add_argument("--mao", choices=("esquerda", "direita"))
    p.add_argument("--vista", choices=("costas", "frente"), help="corpo: de que lado a câmera vê a pessoa o trecho todo")
    a = p.parse_args(argv)
    quadros, fps, fator = rastreio.ler_video(a.video, a.de, a.ate)
    if len(quadros) < 2:
        raise SystemExit("O trecho tem menos de 2 quadros.")
    unicos = md.quadros_unicos([q[::8, ::8].mean(2).astype(np.uint8) for q in quadros])
    modelo = rastreio.Modelo(a.tipo, a.modelos)
    inicio = [float(v) * fator for v in a.inicio.split(",")] if a.inicio else None   # X,Y,LADO no vídeo original
    achados = rastreio.rastrear(modelo, [quadros[k] for k in unicos], inicio)
    if not any(r["presenca"] >= 0.5 for r in achados):
        raise SystemExit("Nada detectado. Tente --inicio X,Y,LADO ou outro trecho.")
    indice = np.searchsorted(unicos, np.arange(len(quadros)), side="right") - 1
    resultados = [achados[i] for i in indice]
    m = medir(a.tipo, resultados, unicos, fps, a.mao, a.vista)
    desenhar = montar_desenho(a.tipo, quadros, resultados, unicos, m, fps)
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    sd.gravar_video(pasta / f"{a.tipo}_analise.mp4", desenhar, len(quadros), fps)
    sd.folha(pasta / f"{a.tipo}_folha.png", desenhar, escolher_quadros(len(quadros)))
    dados = resumo(a.tipo, m, len(quadros), unicos, fps)
    calibrar(a.tipo, quadros, m, unicos, dados)
    (pasta / f"{a.tipo}_dados.json").write_text(json.dumps(dados, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(json.dumps({k: v for k, v in dados.items() if k != "por_quadro"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
