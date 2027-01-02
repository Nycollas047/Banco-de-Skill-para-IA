"""Acha os trechos bons de um vídeo e captura corpo e rosto. Use pelo via_mov.py. EXPERIMENTAL.

    vídeo ─► VIA (cortes) ─► planos ─► pessoa e nota de cada plano ─► achados.json + achados.png
          └► trecho escolhido ─► corpo (modo livre) + rosto ─► captura.npz ─► clipe.py

    python capturar.py achar   VIDEO --saida DIR                     # só procura: barato, rode primeiro
    python capturar.py trecho  VIDEO --de S --ate S --saida DIR      # captura um trecho

Modo livre: não pede grade do chão nem câmera parada, então serve para vídeo de celular na mão, jogo e cortes
curtos. Em troca, não mede deslocamento no piso nem contato dos pés: o corpo sai no lugar, com o pé mais baixo no
chão. Para andar medido, com câmera parada, use varios.py + pos_processo.py.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import estabilidade
import medidas as md
import rastreio
import saida
import via_normal

CORPO = {"ombros": (11, 12), "cotovelos": (13, 14), "punhos": (15, 16), "quadris": (23, 24), "joelhos": (25, 26),
         "tornozelos": (27, 28)}
TODOS = [i for par in CORPO.values() for i in par]
MINIMO_S = 0.4
# osso: (de, para), com o par do outro lado; da bacia para fora
CADEIA = (((23, 25), (24, 26)), ((25, 27), (26, 28)), ((27, 29), (28, 30)), ((27, 31), (28, 32)),
          ((11, 13), (12, 14)), ((13, 15), (14, 16)), ((15, 17), (16, 18)), ((15, 19), (16, 20)), ((15, 21), (16, 22)))


def planos(video, pasta):
    """[(início, fim)] em segundos entre os cortes que a VIA achou."""
    via = via_normal.script()
    subprocess.run([sys.executable, "-B", str(via), "--video", str(video), "--scan", "--out-dir", str(pasta / "via")],
                   check=True, stdout=subprocess.DEVNULL)
    d = json.loads(next((pasta / "via").glob("*_varredura.json")).read_text(encoding="utf-8"))
    fim = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                str(video)], check=True, capture_output=True, text=True).stdout)
    c = [0.0, *d["cuts_s"], fim]
    return [(a + 0.034 if a else a, b - 0.034) for a, b in zip(c, c[1:]) if b - a >= MINIMO_S]


def _regiao(c):
    return np.array([(c[0] + c[2]) / 2, (c[1] + c[3]) / 2]), 1.25 * max(c[2] - c[0], c[3] - c[1]), 0.0


def _marcar(x, caixas, tamanho):
    """Acrescenta "dentro" (no quadro) e "bom" (presença alta e pontos dentro de alguém que o detector viu)."""
    largura, altura = tamanho
    t = x["pontos"][:len(x["visivel"])]
    x["dentro"] = (t[:, 0] >= 0) & (t[:, 0] < largura) & (t[:, 1] >= 0) & (t[:, 1] < altura)
    p = x["pontos"][TODOS, :2][(x["visivel"][TODOS] >= 0.5) & x["dentro"][TODOS]]
    dentro = 0.0
    for c in caixas:
        fx, fy = 0.1 * (c[2] - c[0]), 0.1 * (c[3] - c[1])
        if len(p):
            dentro = max(dentro, np.mean((p[:, 0] > c[0] - fx) & (p[:, 0] < c[2] + fx)
                                         & (p[:, 1] > c[1] - fy) & (p[:, 1] < c[3] + fy)))
    x["bom"] = bool(x["presenca"] >= 0.5 and dentro >= 0.7)
    return x


def _maior(caixas):
    return max(caixas, key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))


def seguir(quadros, modelos):
    """Pontos da maior pessoa, quadro a quadro. Detector a cada 3 quadros: confere e recomeça quando o alvo se perde."""
    from detector import DetectorYolox
    detector, modelo = DetectorYolox(modelos), rastreio.Modelo("corpo", modelos, "heavy")
    r, regiao, caixas = [], None, []
    for k, q in enumerate(quadros):
        im = Image.fromarray(q)
        if k % 3 == 0 or not caixas:
            caixas = [c for _, c in detector.caixas(im)]
        x = None
        for tenta in ([regiao] if regiao else []) + ([_regiao(_maior(caixas))] if caixas else []):
            x = modelo.rodar(im, *tenta)
            if x["presenca"] >= 0.5:
                x = modelo.rodar(im, *modelo.proxima_regiao(x))          # segunda passada no recorte que ela indica
            if _marcar(x, caixas, im.size)["bom"]:
                break
        if x is None:
            x = _marcar({"pontos": np.zeros((39, 2)), "mundo": np.zeros((33, 3)), "presenca": 0.0,
                         "visivel": np.zeros(33)}, [], im.size)
        regiao = modelo.proxima_regiao(x) if x["bom"] else None
        r.append(x)
    return r if any(x["bom"] for x in r) else None


def destrocar_pernas(r, muda=0.05, voto=0.05, teto=1.0):
    """(r com esquerda e direita no lugar, quadros trocados). Cada perna continua de onde vinha, na velocidade em que vinha; o nome que o modelo
    deu a cada quadro também vota. Serve para qualquer movimento, e não resolve duas pernas desenhadas em cima da mesma."""
    bom = np.array([x["bom"] for x in r])
    if len(r) < 4 or bom.sum() < 4:
        return r, np.zeros(len(r), bool)
    de, para, pesos = [26, 28, 30, 32, 25, 27, 29, 31], [25, 27, 29, 31, 26, 28, 30, 32], np.array([1, 1.5, 0.7, 0.7] * 2) / 7.8
    x = np.array([q["pontos"][:33, :2] for q in r], float)
    quadril = x[:, [23, 24]].mean(1)
    tronco = max(float(np.median(np.linalg.norm(x[:, [11, 12]].mean(1) - quadril, axis=1)[bom])), 1.0)
    a = np.stack([x[:, de], x[:, para]]) / tronco - quadril[:, None] / tronco       # [como veio, trocado]
    custo, passos = muda * np.array([[0.0, 1.0], [1.0, 2.0]]), []
    for k in range(2, len(r)):                                              # estado = (troca no quadro anterior, troca neste)
        novo, qual = np.zeros((2, 2)), np.zeros((2, 2), int)
        for s1 in (0, 1):
            for s2 in (0, 1):
                c = []
                for s0 in (0, 1):
                    salto = np.linalg.norm(a[s2, k] - a[s1, k - 1] - 0.9 * (a[s1, k - 1] - a[s0, k - 2]), axis=1) @ pesos
                    c.append(custo[s0, s1] + (min(teto, salto) if bom[k] else 0) + voto * s2)
                qual[s1, s2], novo[s1, s2] = int(np.argmin(c)), min(c)
        custo = novo
        passos.append(qual)
    s1, s2 = np.unravel_index(custo.argmin(), (2, 2))
    estados = [s2, s1]
    for qual in passos[::-1]:
        estados.append(qual[estados[-1], estados[-2]])
    troca, sai = np.array(estados[::-1], bool), list(r)
    for k in np.nonzero(troca)[0]:
        sai[k] = dict(r[k])
        for n in ("pontos", "mundo", "visivel", "dentro"):
            v = np.array(r[k][n])
            v[de] = v[para]
            sai[k][n] = v
    return sai, troca


def nota(r, tempos):
    """Nota de um plano pelas amostras `r` nos instantes `tempos` (s): o maior pedaço seguido com a mesma pessoa."""
    ks = np.nonzero([x["bom"] for x in r])[0]
    if len(ks) < 2:
        return None
    pedaco = max(np.split(ks, np.nonzero(np.diff(ks) > 1)[0] + 1), key=len)
    s = tempos[pedaco[-1]] - tempos[pedaco[0]]
    if len(pedaco) < 2 or s <= 0:
        return None
    r = [r[k] for k in pedaco]
    visto = np.array([(x["visivel"][TODOS] >= 0.5) & x["dentro"][TODOS] for x in r])
    partes = {n: round(float(visto[:, 2 * i:2 * i + 2].mean()), 2) for i, n in enumerate(CORPO)}
    m = np.array([x["mundo"][TODOS] for x in r])
    anda = float(np.median(np.linalg.norm(np.diff(m, axis=0), axis=2).mean(1) / np.diff(tempos[pedaco])))
    corpo = float(np.mean(list(partes.values())))
    return {"de_s": round(float(tempos[pedaco[0]]), 2), "ate_s": round(float(tempos[pedaco[-1]]), 2), "corpo": round(corpo, 2),
            "partes": partes, "movimento_m_s": round(anda, 2),
            "nota": round(corpo ** 2 * min(s, 3.0) * (0.3 + min(anda, 1.0)), 3)}


AMOSTRA_S = 0.15         # a busca olha um quadro a cada isto, e no máximo 10 por plano


def achar(video, pasta, modelos, quantos=8):
    """Só procura: amostra cada plano. Não captura nada."""
    from detector import DetectorYolox
    import rosto
    detector, modelo, cara = DetectorYolox(modelos), rastreio.Modelo("corpo", modelos, "full"), rosto.Rosto(modelos)
    quadros, fps, _ = rastreio.ler_video(video)
    achados, ver = [], []
    for a, b in planos(video, pasta):
        ks = np.unique(np.linspace(a * fps, min(b * fps, len(quadros) - 1),
                                   int(np.clip((b - a) / AMOSTRA_S, 4, 10))).astype(int))
        r, medidas = [], []
        for n, k in enumerate(ks):
            im = Image.fromarray(quadros[k])
            caixas = [c for _, c in detector.caixas(im)]
            if caixas:
                x = modelo.rodar(im, *_regiao(_maior(caixas)))
                r.append(_marcar(modelo.rodar(im, *modelo.proxima_regiao(x)) if x["presenca"] >= 0.5 else x, caixas, im.size))
            else:
                r.append({"bom": False})
            if n % 3 == 0:
                d = cara.detectar(im)
                p, presenca = cara.pontos(im, *d[1:]) if d else (None, 0)
                medidas.append(rosto.medir(quadros[k], p) if presenca >= 0.5 else None)
        item = {"de_s": round(a, 2), "ate_s": round(b, 2), "rosto": {
            "serve": round(float(np.mean([bool(m and not m["perfil"] and not m["cortado"]) for m in medidas])), 2),
            "altura_px": int(np.median([m["altura_px"] for m in medidas if m])) if any(medidas) else 0}}
        n = nota(r, ks / fps)
        if n:
            item["corpo"] = n
            i = next(i for i, x in enumerate(r) if x["bom"] and ks[i] / fps >= n["de_s"] - 0.01)
            ver.append((item, quadros[ks[i]], r[i]))
        achados.append(item)
    ver.sort(key=lambda v: -v[0]["corpo"]["nota"])
    w, h = 220, int(220 * quadros[0].shape[0] / quadros[0].shape[1])
    folha = Image.new("RGB", (w * 6, (h + 34) * max(1, -(-min(len(ver), 12) // 6))), saida.FUNDO)
    for i, (x, q, r) in enumerate(ver[:12]):
        im = Image.fromarray(q).convert("RGB")
        d = ImageDraw.Draw(im)
        for s, t in ((11, 12), (23, 24), (11, 23), (12, 24), *(par[l] for par in CADEIA[:6] for l in (0, 1))):
            d.line([tuple(r["pontos"][s, :2]), tuple(r["pontos"][t, :2])], fill=(80, 255, 120), width=max(2, q.shape[1] // 120))
        x0, y0 = i % 6 * w, i // 6 * (h + 34)
        folha.paste(im.resize((w, h)), (x0, y0))
        ImageDraw.Draw(folha).text((x0 + 4, y0 + h + 2), f"{i + 1}. {x['corpo']['de_s']}-{x['corpo']['ate_s']} s\n"
                                   f"nota {x['corpo']['nota']} corpo {x['corpo']['corpo']:.0%}", fill="white", font=saida.fonte(12))
    folha.save(pasta / "achados.png")
    tudo = {"corpo": [v[0] for v in ver[:quantos]],
            "rosto": sorted((x for x in achados if x["rosto"]["serve"] >= 0.5 and x["rosto"]["altura_px"] >= 60),
                            key=lambda x: -x["rosto"]["serve"] * (x["ate_s"] - x["de_s"]))[:quantos]}
    (pasta / "achados.json").write_text(json.dumps(tudo, ensure_ascii=False, indent=1), encoding="utf-8")
    return tudo


VICIO_DO_JOELHO = 20.0   # graus: o 3D do modelo dobra o joelho disto em quem está de perna reta (medido de 15° a 29°
                         # na garagem e no ator de zumbi)


def endireitar_joelhos(p):
    """Desconta o vício: gira a canela em direção à linha da coxa, até VICIO_DO_JOELHO. Dobra maior só diminui."""
    import malha
    p = p.copy()
    for q, j, t, pe in ((23, 25, 27, (29, 31)), (24, 26, 28, (30, 32))):
        for k in range(len(p)):
            coxa, canela = md.unit(p[k, j] - p[k, q]), p[k, t] - p[k, j]
            dobra = np.degrees(np.arccos(np.clip(coxa @ md.unit(canela), -1, 1)))
            if dobra < 1e-3:
                continue
            eixo = np.cross(md.unit(canela), coxa)
            nova = malha.girar_em(eixo, np.radians(min(dobra, VICIO_DO_JOELHO))) @ canela
            p[k, [t, *pe]] += p[k, j] + nova - p[k, t]
    return p


def pela_imagem(m, px, pesos):
    """Troca o x e o y do 3D do modelo pelos da imagem, na escala que melhor casa os dois. A profundidade fica.

    O 3D do modelo entortava: cabeça e ombros uns 11° tombados em quem estava reto na imagem. A escala é uma por
    quadro, então perspectiva forte (mão esticada para a lente) ainda sai exagerada."""
    m = m.copy()
    escalas = np.full(len(m), np.nan)
    for k in range(len(m)):
        v = pesos[k] > 0
        if v.sum() < 6:
            continue
        a, b = m[k, v, :2] - m[k, v, :2].mean(0), px[k, v] - px[k, v].mean(0)
        escalas[k] = np.sqrt((a ** 2).sum() / max((b ** 2).sum(), 1e-9))
    ok = np.isfinite(escalas)
    if not ok.any():
        return m
    escalas = estabilidade._mediana(np.interp(np.arange(len(m)), np.nonzero(ok)[0], escalas[ok]), 5)
    for k in np.nonzero(ok)[0]:
        v = pesos[k] > 0
        novo = px[k] * escalas[k]
        novo += m[k, v, :2].mean(0) - novo[v].mean(0)
        m[k, v, :2] = novo[v]
    return m


def corpo_livre(r):
    """(pontos33 (F, 33, 3) em metros no eixo da imagem, pesos, relato) sem grade: 3D do modelo alisado, com ossos de
    tamanho fixo e iguais dos dois lados. Quem não foi visto fica com o que o modelo supôs, e o peso diz isso."""
    vis = np.array([x["visivel"][:33] for x in r])
    dentro = np.array([x["dentro"][:33] for x in r])
    pesos = estabilidade.pesos_estaveis(vis, dentro)
    pesos = pesos * np.array([x["bom"] for x in r])[:, None]
    m = np.array([md.alinhar_no_plano(x["mundo"], x["pontos"][:33, :2].astype(float))[:33] for x in r])
    m = pela_imagem(m, np.array([x["pontos"][:33, :2] for x in r], float), pesos)
    m = estabilidade.suavizar_serie(m, pesos)
    novo = m.copy()
    for par in CADEIA:
        medidos = [np.linalg.norm(m[:, b] - m[:, a], axis=1)[(pesos[:, a] > 0) & (pesos[:, b] > 0)] for a, b in par]
        medidos = np.concatenate(medidos)
        if not len(medidos):
            medidos = np.concatenate([np.linalg.norm(m[:, b] - m[:, a], axis=1) for a, b in par])
        l = float(np.median(medidos))
        for a, b in par:
            v = m[:, b] - m[:, a]
            novo[:, b] = novo[:, a] + v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) * l
    novo = endireitar_joelhos(novo)
    nao = [n for n, par in CORPO.items() if (pesos[:, list(par)] > 0).mean() < 0.6]
    return novo, pesos, {"partes_inventadas": nao, "quadros_sem_pessoa": int(sum(not x["bom"] for x in r))}


def pela_via(quadros, r, px):
    """A VIA como testemunha: (sobra (F, 33) em troncos entre o que o ponto andou e o que os pixels andaram, resumo)."""
    if not via_normal.combina(via_normal.versao()):
        print("  sem a VIA normal: a captura segue, mas sem a conferência pelos pixels")
        return np.full((len(r), 33), np.nan, np.float32), None
    import testemunha
    novos = md.quadros_unicos([q[::8, ::8].mean(2).astype(np.uint8) for q in quadros])
    bons = [k for k in novos if r[k]["bom"]]
    sobra = np.full((len(r), 33), np.nan, np.float32)
    if len(bons) < 2:
        return sobra, None
    escala = float(np.median([np.linalg.norm(px[k][[11, 12]].mean(0) - px[k][[23, 24]].mean(0)) for k in bons]))
    visto = {k: (np.asarray(r[k]["visivel"][:33]) >= 0.5) & np.asarray(r[k]["dentro"][:33], bool) for k in bons}
    pares = testemunha.comparar(quadros, {k: px[k] for k in bons}, novos, visto)
    for k, p in pares.items():
        sobra[k, p["ok"]] = np.linalg.norm(p["modelo"] - p["pixel"], axis=1)[p["ok"]] / max(escala, 1)
    resumo = testemunha.resumir(pares, escala)
    print(testemunha.linha("corpo", resumo))
    if resumo:
        del resumo["sobra_por_quadro_px"]
    return sobra, resumo


def giro_da_cabeca(quadros, px, pontos33, bom, modelos):
    """{cabeca_rede, cabeca_duvida} da segunda testemunha, ou {} sem ela."""
    import cabeca as cb
    import minecraft as mc
    try:
        import rede_cabeca
        rede = rede_cabeca.Rede(modelos)
    except Exception as e:                                                     # opcional: falta o arquivo ou o onnxruntime
        print(f"cabeça só pelas orelhas, menos precisa (sem whenet.onnx ou onnxruntime: {type(e).__name__})")
        return {}
    vira, tamanho = np.diag((-1.0, -1.0, 1.0)), quadros[0].shape[1::-1]
    r = cb.pelo_video(px, tamanho, np.stack([vira @ x["corpo"] @ vira for x in mc.rotacoes(pontos33)]), bom)
    if r is None:
        return {}
    escala = r[2]["escala_px_m"]
    w = np.maximum(cb.no_quadro(px, tamanho), 1e-6)
    R, duvida = rede.video(quadros, cb.pontos(r[0], px, w, escala)[:, 7:9].mean(1), escala)
    return {"cabeca_rede": R, "cabeca_duvida": np.where(r[1] > 0, duvida, 180.0)}


def trecho(video, de, ate, pasta, modelos, com_rosto=True):
    """Captura um trecho e grava captura.npz, captura.json e captura.mp4. Devolve (pontos33, curvas do rosto, fps)."""
    import rosto
    quadros, fps, _ = rastreio.ler_video(video, de, ate)
    r = seguir(quadros, modelos)
    if r is None:
        raise SystemExit("ninguém encontrado neste trecho")
    r, trocado = destrocar_pernas(r)
    pontos, pesos, relato = corpo_livre(r)
    relato["pernas_destrocadas"] = int(trocado.sum())
    px = np.array([x["pontos"][:33, :2] for x in r], np.float32)
    sobra, relato["via"] = pela_via(quadros, r, px)
    curvas, giro = {}, giro_da_cabeca(quadros, px, pontos, pesos[:, 0] > 0, modelos)
    if com_rosto:
        cabecas = []
        for x in r:
            c, l = x["pontos"][[0, 7, 8], :2].mean(0), np.linalg.norm(x["pontos"][11, :2] - x["pontos"][12, :2])
            cabecas.append((c[0], c[1], max(l, 40)) if x["bom"] else None)
        *_, curvas, relato["rosto"] = rosto.capturar(quadros, fps, modelos, cabecas)
    relato.update(video=str(Path(video).resolve()), de_s=de, ate_s=ate, fps=fps, quadros=len(quadros), estimativa=True, modo="livre (sem chão)")
    pasta.mkdir(parents=True, exist_ok=True)
    np.savez(pasta / "captura.npz", pontos33=pontos, pesos=pesos, pontos_px=px, pernas_trocadas=trocado, via_sobra=sobra, fps=fps, tamanho=quadros[0].shape[1::-1], **giro, **{f"rosto_{k}": v for k, v in curvas.items()})
    (pasta / "captura.json").write_text(json.dumps(relato, ensure_ascii=False, indent=1), encoding="utf-8")
    for p in relato["partes_inventadas"]:
        print(f"ATENÇÃO: {p} quase não aparecem; o que sair deles é invenção do modelo")
    for p in relato.get("rosto", {}).get("avisos", []):
        print("rosto:", p)
    return quadros, r, pontos, curvas, fps


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("modo", choices=("achar", "trecho"))
    a.add_argument("video")
    a.add_argument("--de", type=float, default=0.0)
    a.add_argument("--ate", type=float)
    a.add_argument("--saida", required=True)
    a.add_argument("--modelos", default=str(Path(__file__).parent / "modelos"))
    a = a.parse_args(argv)
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    if a.modo == "achar":
        s = achar(a.video, pasta, a.modelos)
        for x in s["corpo"]:
            c = x["corpo"]
            print(f"corpo {c['de_s']:.2f}-{c['ate_s']:.2f} s  nota {c['nota']}  visto {c['corpo']:.0%}  movimento {c['movimento_m_s']} m/s")
        for x in s["rosto"]:
            print(f"rosto {x['de_s']:.2f}-{x['ate_s']:.2f} s  serve {x['rosto']['serve']:.0%}  {x['rosto']['altura_px']} px")
    else:
        trecho(a.video, a.de, a.ate, pasta, a.modelos)


if __name__ == "__main__":
    main()
