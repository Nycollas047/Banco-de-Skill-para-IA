"""Primeira pessoa: o que dá para medir de quem grava. EXPERIMENTAL.

Como as partes se encaixam:
    imagem de fundo ── fluxo óptico (VIA) ──► movimento da câmera  (≈ cabeça)     MEDIDO na imagem
    marcas da tomada ── modelo de mão ──────► 21 pontos de cada mão               ESTIMADO pelo modelo
    marcas da tomada ───────────────────────► tênis                               MARCADO à mão
                     └─ testemunha (VIA) ───► os pontos andaram como os pixels?
    tudo isso ──────────────────────────────► corpo.py: o corpo provável          INFERIDO

  python pov.py VIDEO --tomada tomadas/pov_muro.json --saida PASTA
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import corpo
import rastreio
import saida
import testemunha
from via_normal import core, optical_flow

LADOS = ("esq", "dir")


def marca(trechos, k):
    """Valores interpolados no quadro k, ou None fora dos trechos (nunca atravessa um sumiço)."""
    for trecho in trechos:
        c = np.array(trecho, float)
        if c[0, 0] <= k <= c[-1, 0]:
            return np.array([np.interp(k, c[:, 0], c[:, i]) for i in range(1, c.shape[1])])
    return None


def camera(a, b, fora, reduzir=2, passo=20):
    """Semelhança entre dois quadros pelo fundo: {dx, dy (px), giro (graus), zoom, cobertura} ou None.

    `fora` = caixas (x0, y0, x1, y1) de mãos e pés, que não são fundo. O corpo que sobra é tratado pelo ajuste robusto.
    """
    h, w = a.shape[:2]
    luma = [np.asarray(Image.fromarray(core.to_luma(q), mode="F").resize((w // reduzir, h // reduzir), Image.Resampling.BOX),
                       np.float32) for q in (a, b)]
    tam = (w // reduzir, h // reduzir)
    pontos, _ = optical_flow.grid_points(*tam, passo)
    livre = np.ones(len(pontos), bool)
    for x0, y0, x1, y1 in fora:
        x, y = pontos[:, 0] * reduzir, pontos[:, 1] * reduzir
        livre &= ~((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    pontos = pontos[livre]
    cheia = [core.to_luma(q) for q in (a, b)]
    bloco = testemunha.arrasto(*cheia, (0.2 * w, 0.2 * h, 0.8 * w, 0.8 * h), n=8)   # movimento grande da cabeça
    partida = (0.0, 0.0) if bloco is None else tuple(bloco / reduzir)
    fluxo, ok = optical_flow.track(*(optical_flow.pyramid(x) for x in luma), pontos, partida)
    if ok.sum() < max(40, 0.15 * len(pontos)):
        return None
    params = optical_flow.fit_global(pontos[ok], fluxo[ok], tam)
    if params is None:
        return None
    erro = np.linalg.norm(optical_flow.global_flow(params, pontos[ok], tam) - fluxo[ok], axis=1)
    p, q, tx, ty = params
    return {"dx": float(tx * reduzir), "dy": float(ty * reduzir), "giro": float(np.degrees(np.arctan2(q, p))),
            "zoom": float(np.hypot(p, q)), "cobertura": float(ok.mean()), "explica": float((erro < 1.5).mean())}


def mao(modelo, imagem, punho, base):
    """Os 21 pontos da mão a partir de punho e base do dedo médio marcados. None se o modelo não vê mão ali.

    Tenta alguns recortes (tamanho e giro) e fica com o que mais concorda com a marcação.
    """
    v = base - punho
    tamanho = float(np.linalg.norm(v))
    ang = float(np.degrees(np.arctan2(v[0], -v[1])))
    limite = max(45.0, 0.6 * tamanho)        # o modelo fugiu para outra coisa: não vale
    melhor, erro = None, np.inf
    for escala in (3.4, 2.6, 4.4):
        for giro in (0.0, -25.0, 25.0):
            r = modelo.rodar(imagem, punho + 0.8 * v, escala * tamanho, ang + giro)
            if r["presenca"] >= 0.5:
                r2 = modelo.rodar(imagem, *modelo.proxima_regiao(r))
                r = r2 if r2["presenca"] >= 0.5 else r
                e = (np.linalg.norm(r["pontos"][0] - punho) + np.linalg.norm(r["pontos"][9] - base)) / 2
                if e <= limite and e < erro:
                    melhor, erro = r, e
        if erro <= 0.5 * limite:
            break
    return melhor


def medir(quadros, especificacao, modelo):
    """Por quadro: câmera (em relação ao anterior não repetido), mãos e pés."""
    h, w = quadros[0].shape[:2]
    esc = np.array([w, h]) / 100.0
    saida, anterior = [], None
    for k, quadro in enumerate(quadros):
        item = {"q": k, "repetido": False, "camera": None, "maos": {}, "pes": {}, "apoio": False}
        item["apoio"] = any(a <= k <= b for a, b in especificacao.get("apoio_das_maos", []))
        if anterior is not None and np.abs(quadro[::8, ::8].astype(np.int16) - quadros[anterior][::8, ::8]).mean() <= 0.6:
            item["repetido"] = True
        imagem = Image.fromarray(quadro)
        fora = []
        for lado in LADOS:
            m = marca(especificacao["maos"].get(lado, []), k)
            if m is not None:
                punho, base = m[:2] * esc, m[2:] * esc
                raio = 2.0 * np.linalg.norm(base - punho)
                fora.append((*(punho - raio), *(punho + raio)))
                r = mao(modelo, imagem, punho, base)
                item["maos"][lado] = {"marca": [punho.tolist(), base.tolist()],
                                      "pontos": None if r is None else r["pontos"], "mundo": None if r is None else r["mundo"]}
            p = marca(especificacao["pes"].get(lado, []), k)
            if p is not None:
                item["pes"][lado] = (p[:2] * esc).tolist()
                item.setdefault("tamanho_pe", {})[lado] = float(p[2] * esc[0]) if len(p) > 2 else None
                p = p[:2]
                fora.append((*(p * esc - 0.07 * w), *(p * esc + 0.07 * w)))
        if anterior is not None and not item["repetido"]:
            item["camera"] = camera(quadros[anterior], quadro, fora)
        if not item["repetido"]:
            anterior = k
        saida.append(item)
    return saida


def conferir_maos(quadros, medidas):
    """A testemunha da VIA para cada mão, só entre quadros seguidos sem repetição."""
    ordem = [m["q"] for m in medidas if not m["repetido"]]
    saida = {}
    for lado in LADOS:
        pontos = {m["q"]: m["maos"][lado]["pontos"][:21, :2] for m in medidas
                  if not m["repetido"] and m["maos"].get(lado) and m["maos"][lado]["pontos"] is not None}
        if len(pontos) < 2:
            saida[lado] = None
            continue
        escala = np.median([np.linalg.norm(p[9] - p[0]) for p in pontos.values()])
        saida[lado] = testemunha.resumir(testemunha.comparar(quadros, pontos, ordem, longe=True), float(escala))
    return saida


PUNHO_DEDO_M, TENIS_M = 0.085, 0.27     # tamanhos supostos de um adulto
CADEIAS = ([0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20])
CORES = {"esq": (0, 200, 255), "dir": (255, 80, 180)}


def ponto_3d(u, v, z, focal, tam, baixo_graus):
    """Pixel + distância → metros, alinhado com a gravidade (câmera na origem, inclinada `baixo_graus`)."""
    x, y = (u - tam[0] / 2) * z / focal, (v - tam[1] / 2) * z / focal
    a = np.radians(baixo_graus)
    return np.array([x, y * np.cos(a) + z * np.sin(a), -y * np.sin(a) + z * np.cos(a)])


def distancia_da_mao(mao_medida, focal):
    """Distância pelo tamanho aparente: com o modelo (mão inteira) ou, sem ele, pela marca punho–dedo médio."""
    if mao_medida["pontos"] is not None and mao_medida.get("mundo") is not None:
        p = np.asarray(mao_medida["pontos"])[:21, :2]
        m = np.asarray(mao_medida["mundo"])[:21, :2]
        por_metro = np.sqrt(((p - p.mean(0)) ** 2).sum() / max(((m - m.mean(0)) ** 2).sum(), 1e-9))
        return float(np.clip(focal / por_metro, 0.15, 0.9)), "modelo"
    punho, base = (np.array(v) for v in mao_medida["marca"])
    return float(np.clip(focal * PUNHO_DEDO_M / max(np.linalg.norm(base - punho), 1.0), 0.15, 0.9)), "marca"


def levantar(medidas, especificacao, tam, suavizar=0.5):
    """Para cada quadro: mãos e pés em 3D (aproximados) e o corpo INFERIDO por corpo.inferir."""
    focal = tam[0] / 2 / np.tan(np.radians(especificacao["campo_de_visao_graus"]) / 2)
    curva = np.array(especificacao["olhar_para_baixo_graus"], float)
    saida_, antes = [], {}
    for m in medidas:
        baixo = float(np.interp(m["q"], curva[:, 0], curva[:, 1]))
        maos, pes, origem = {}, {}, {}
        for lado, v in m["maos"].items():
            u = v["pontos"][0][:2] if v["pontos"] is not None else v["marca"][0]
            z, origem[lado] = distancia_da_mao(v, focal)
            maos[lado] = ponto_3d(u[0], u[1], z, focal, tam, baixo)
        for lado, (u, w) in m["pes"].items():
            comprimento = (m.get("tamanho_pe") or {}).get(lado)
            z = float(np.clip(focal * TENIS_M / comprimento, 0.4, 1.6)) if comprimento else 1.0
            pes[lado] = ponto_3d(u, w, z, focal, tam, baixo)
        juntas = corpo.inferir(np.zeros(3), np.array([0.0, 0.0, 1.0]), maos, pes)
        juntas = {n: (suavizar * antes[n] + (1 - suavizar) * p if n in antes else p) for n, p in juntas.items()}
        antes = juntas
        saida_.append({"baixo": baixo, "maos": maos, "pes": pes, "juntas": juntas, "origem_mao": origem})
    return saida_


def _tracejada(d, a, b, cor, largura=3, passo=10):
    a, b = np.array(a, float), np.array(b, float)
    n = max(int(np.linalg.norm(b - a) // passo), 1)
    for i in range(0, n + 1, 2):
        d.line([tuple(a + (b - a) * i / (n + 1)), tuple(a + (b - a) * min(i + 1, n + 1) / (n + 1))], fill=cor, width=largura)


def desenhar(quadros, medidas, volumes_3d, k):
    """Esquerda: o que se mede na imagem. Direita: o corpo inferido, visto de lado e de frente (tracejado = palpite)."""
    from PIL import ImageDraw
    m, c = medidas[k], volumes_3d[k]
    w0 = quadros[k].shape[1]
    esc = 960 / w0
    foto = Image.fromarray(quadros[k]).resize((960, 540), Image.Resampling.BILINEAR)
    d = ImageDraw.Draw(foto)
    for lado, v in m["maos"].items():
        if v["pontos"] is None:
            x, y = np.array(v["marca"][0]) * esc
            d.ellipse([x - 9, y - 9, x + 9, y + 9], outline=CORES[lado], width=2)
        else:
            p = np.asarray(v["pontos"])[:, :2] * esc
            for cadeia in CADEIAS:
                d.line([tuple(p[j]) for j in cadeia], fill=CORES[lado], width=4)
    for lado, (x, y) in m["pes"].items():
        x, y = x * esc, y * esc
        d.rectangle([x - 14, y - 14, x + 14, y + 14], outline=CORES[lado], width=4)
    if m["camera"]:
        a = np.array([480.0, 270.0])
        b = a + np.array([m["camera"]["dx"], m["camera"]["dy"]]) * esc * 3
        d.line([tuple(a), tuple(b)], fill=(255, 230, 0), width=4)
        d.ellipse([b[0] - 5, b[1] - 5, b[0] + 5, b[1] + 5], fill=(255, 230, 0))
    d.rectangle([0, 0, 960, 30], fill=(0, 0, 0))
    letra = saida.fonte(13)
    d.text((8, 4), "medido na imagem: mãos (linhas = modelo, círculo = só a marca), tênis (quadrado, marcado à mão), "
           "fundo andando (amarelo, x3)", fill=(255, 255, 255), font=letra)
    d.text((8, 17), "APOIO DAS MÃOS (marcado)" if m["apoio"] else "", fill=(255, 230, 0), font=letra)

    tela = Image.new("RGB", (1600, 540), (18, 20, 26))
    tela.paste(foto, (0, 0))
    d = ImageDraw.Draw(tela)
    d.text((972, 6), "corpo INFERIDO (palpite), tracejado", fill=(255, 180, 80), font=letra)
    j = c["juntas"]
    for titulo, eixo, origem in (("de lado", 2, (1100, 100)), ("de frente", 0, (1460, 100))):
        d.text((origem[0] - 60, 30), titulo, fill=(200, 200, 200), font=letra)
        def xy(p, eixo=eixo, origem=origem):
            return (origem[0] + float(p[eixo]) * 225, origem[1] + float(p[1]) * 225)      # mesma escala nos dois eixos
        cor_corpo = (170, 170, 185)
        ligacoes = [("ombro_{l}", "cotovelo_{l}"), ("quadril_{l}", "joelho_{l}"), ("pescoco", "ombro_{l}")]
        for lado in LADOS:
            for a, b in ligacoes:
                a, b = a.format(l=lado), b.format(l=lado)
                if a in j and b in j:
                    _tracejada(d, xy(j[a]), xy(j[b]), cor_corpo)
            if lado in c["maos"] and f"cotovelo_{lado}" in j:
                _tracejada(d, xy(j[f"cotovelo_{lado}"]), xy(c["maos"][lado]), CORES[lado])
            if lado in c["pes"] and f"joelho_{lado}" in j:
                _tracejada(d, xy(j[f"joelho_{lado}"]), xy(c["pes"][lado]), CORES[lado])
            for q, r in ((c["maos"].get(lado), 7), (c["pes"].get(lado), 7)):
                if q is not None:
                    x, y = xy(q)
                    d.ellipse([x - r, y - r, x + r, y + r], fill=CORES[lado])
        if "quadril_esq" in j:       # uma coluna só, para o tronco não parecer um par de pernas
            _tracejada(d, xy(j["pescoco"]), xy((j["quadril_esq"] + j["quadril_dir"]) / 2), cor_corpo, 5)
            _tracejada(d, xy(j["quadril_esq"]), xy(j["quadril_dir"]), cor_corpo)
        x, y = xy(np.zeros(3))
        d.ellipse([x - 16, y - 16, x + 16, y + 16], outline=(255, 255, 255), width=3)
        if eixo == 2:
            a = np.radians(c["baixo"])
            d.line([(x, y), (x + 55 * np.cos(a), y + 55 * np.sin(a))], fill=(255, 230, 0), width=3)
    d.text((972, 490), "azul = esquerda, rosa = direita; sem pé à vista, não há perna", fill=(150, 150, 160), font=letra)
    d.text((972, 505), "distâncias: pelo tamanho aparente (campo de visão suposto 100°)", fill=(150, 150, 160), font=letra)
    d.text((972, 520), f"quadro {m['q']}", fill=(150, 150, 160), font=letra)
    return tela


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--tomada", required=True)
    p.add_argument("--saida", required=True)
    p.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    a = p.parse_args(argv)
    esp = json.loads(Path(a.tomada).read_text(encoding="utf-8"))
    quadros, fps, fator = rastreio.ler_video(a.video, esp["de_s"], esp["ate_s"])
    medidas = medir(quadros, esp, rastreio.Modelo("mao", a.modelos))
    via = conferir_maos(quadros, medidas)
    cams = [m["camera"] for m in medidas if m["camera"]]
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    pedidos = {l: sum(1 for m in medidas if l in m["maos"]) for l in LADOS}
    achados = {l: sum(1 for m in medidas if m["maos"].get(l) and m["maos"][l]["pontos"] is not None) for l in LADOS}
    resumo = {"quadros": len(quadros), "fps": round(fps, 3), "repetidos": sum(m["repetido"] for m in medidas),
              "camera_medida": len(cams),
              "maos_marcadas": pedidos, "maos_achadas": achados,
              "via_maos": {l: (None if r is None else {k: v for k, v in r.items() if k != "sobra_por_quadro_px"})
                           for l, r in via.items()}}
    for l, r in via.items():
        print(testemunha.linha(f"mão {l}", r))
    print(json.dumps({k: v for k, v in resumo.items() if k != "via_maos"}, ensure_ascii=False))
    limpo = [dict(m, maos={l: {"marca": v["marca"], "pontos": None if v["pontos"] is None else
                               np.round(v["pontos"][:, :2], 1).tolist()} for l, v in m["maos"].items()})
             for m in medidas]
    volumes_3d = levantar(medidas, esp, (quadros[0].shape[1], quadros[0].shape[0]))
    for item, v in zip(limpo, volumes_3d):
        item["corpo_inferido_m"] = {n: np.round(p, 3).tolist() for n, p in v["juntas"].items()}
    saida.gravar_video(pasta / "primeira_pessoa.mp4", lambda k: desenhar(quadros, medidas, volumes_3d, k),
                       len(quadros), fps / 3)
    (pasta / "pov_dados.json").write_text(json.dumps(dict(resumo, por_quadro=limpo), ensure_ascii=False,
                                                     separators=(",", ":")), encoding="utf-8")
    return medidas, quadros, fps, resumo


if __name__ == "__main__":
    main()
