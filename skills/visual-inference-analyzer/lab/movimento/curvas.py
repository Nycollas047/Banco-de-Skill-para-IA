"""Curvas de um salto (etapa 6): o que o corpo faz antes, durante e depois de sair do chão.

    python curvas.py SAIDA/varios_dados.json --saida DIR [--de-q 508 --ate-q 620] [--voo 529:537,580:588] [--video V]

Como as partes se encaixam:
    varios_dados.json (grade do piso → alturas; pontos → ângulos; confiança por membro)
      → voo: centro de massa acima do nível em pé (ou --voo, marcado a olho)
      → conferência pela física: no ar, o centro de massa tem de descrever uma parábola com g = 9,81 m/s²
      → fases, números por salto, gráfico e tira de quadros

A conferência da gravidade testa a escala (grade + altura informada). Se der longe de 9,81, o trecho não é um voo
livre ou a escala está errada: não use os números de altura.
"""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import saida

G = 9.81
ACIMA_DO_NIVEL_M = 0.05      # centro de massa acima disto do nível em pé: candidato a voo
MINIMO_VOO = 5               # quadros
TOLERANCIA_G = 0.25          # fração: até aqui a parábola "confere" com a gravidade
SUBIU_M = 0.06               # depois do fundo, subir mais que isto encerra a procura
JANELA_S = 1.0               # onde procurar a preparação antes e o amortecimento depois
LADOS = (("E", "_e", "esq", (42, 120, 214)), ("D", "_d", "dir", (227, 73, 72)))
TINTA, SUAVE, GRADE, FUNDO = (25, 25, 25), (102, 102, 102), (226, 226, 226), (255, 255, 255)
VOO_FUNDO = (255, 243, 214)


def series(linhas, fps):
    """Vetores por quadro (NaN onde não há medida confiável), do primeiro ao último quadro pedido."""
    primeiro, ultimo = linhas[0]["q"], linhas[-1]["q"]
    n = ultimo - primeiro + 1
    s = {nome: np.full(n, np.nan) for nome in ("centro de massa", "tronco", "joelho_e", "joelho_d",
                                                "quadril_e", "quadril_d")}
    for x in linhas:
        k = x["q"] - primeiro
        chao = x.get("chao", {})
        if "centro de massa" in chao.get("alturas_m", {}):
            s["centro de massa"][k] = chao["alturas_m"]["centro de massa"]
        s["tronco"][k] = chao.get("tronco_graus", np.nan)
        for _, sufixo, lado, _ in LADOS:
            if x["membros"][f"perna_{lado}"]["estado"] == "estimado":
                for junta in ("joelho", "quadril"):
                    s[junta + sufixo][k] = x["juntas_graus"].get(junta + sufixo, np.nan)
    s["t"] = (np.arange(n) + primeiro) / fps
    s["q"] = np.arange(n) + primeiro
    s["velocidade"] = derivada(suavizar(s["centro de massa"]), fps)
    return s


def suavizar(v):
    """Média 1-2-1; um buraco continua buraco."""
    r = v.copy()
    r[1:-1] = (v[:-2] + 2 * v[1:-1] + v[2:]) / 4
    r[np.isnan(r)] = v[np.isnan(r)]
    return r


def derivada(v, fps):
    r = np.full(len(v), np.nan)
    r[1:-1] = (v[2:] - v[:-2]) * fps / 2
    return r


def trechos(marca):
    """[(a, b), ...] dos índices seguidos em que `marca` é verdadeira."""
    saida_, inicio = [], None
    for k, m in enumerate(list(marca) + [False]):
        if m and inicio is None:
            inicio = k
        elif not m and inicio is not None:
            saida_.append((inicio, k - 1))
            inicio = None
    return saida_


def nivel_em_pe(s):
    """Altura do centro de massa com a pessoa de pé: joelhos quase retos e tronco ereto."""
    joelhos = np.fmax(s["joelho_e"], s["joelho_d"])
    em_pe = (joelhos < 30) & (s["tronco"] < 15) & ~np.isnan(s["centro de massa"])
    base = s["centro de massa"][em_pe] if em_pe.sum() >= 5 else s["centro de massa"]
    return float(np.nanmedian(base))


def achar_voos(s):
    nivel = nivel_em_pe(s)
    return [(a, b) for a, b in trechos(s["centro de massa"] > nivel + ACIMA_DO_NIVEL_M) if b - a + 1 >= MINIMO_VOO]


def parabola(s, a, b):
    """g medido e resíduo (mm) no trecho; None se faltar ponto."""
    t, y = s["t"][a:b + 1], s["centro de massa"][a:b + 1]
    ok = ~np.isnan(y)
    if ok.sum() < MINIMO_VOO:
        return None
    c = np.polyfit(t[ok], y[ok], 2)
    residuo = float(np.sqrt(np.mean((y[ok] - np.polyval(c, t[ok])) ** 2)))
    return {"g": float(-2 * c[0]), "residuo_mm": residuo * 1000, "c": c}


def _extremo(s, nome, a, b, func):
    """(índice, valor) do mínimo ou máximo em [a, b], ou (None, None) sem dado."""
    v = s[nome][max(a, 0):min(b, len(s["t"]) - 1) + 1]
    if not len(v) or np.isnan(v).all():
        return None, None
    k = int(func(v))
    return k + max(a, 0), float(v[k])


def _vale(s, partida, passo, limite):
    """Primeiro fundo do centro de massa andando de `partida` para um lado: para quando ele volta a subir."""
    y, melhor, valor = suavizar(s["centro de massa"]), None, np.inf     # suavizado: um quadro ruim não engana
    for k in range(partida, partida + passo * (limite + 1), passo):
        if not 0 <= k < len(y):
            break
        if np.isnan(y[k]):
            continue
        if y[k] < valor:
            melhor, valor = k, float(y[k])
        elif y[k] > valor + SUBIU_M:
            break
    return (melhor, float(s["centro de massa"][melhor])) if melhor is not None else (None, None)


def salto(s, a, b, fps):
    """Fases e números de um voo entre os índices a e b."""
    j = int(round(JANELA_S * fps))
    fundo, baixo = _vale(s, a, -1, j)
    depois, amortecido = _vale(s, b, 1, j)
    apice, alto = _extremo(s, "centro de massa", a, b, np.nanargmax)
    ajuste = parabola(s, a, b)
    dados = {"saida_q": int(s["q"][a]), "chegada_q": int(s["q"][b]), "duracao_voo_s": round((b - a + 1) / fps, 2),
             "apice_q": None if apice is None else int(s["q"][apice])}
    if ajuste:
        desvio = abs(ajuste["g"] - G) / G
        dados.update(g_medido=round(ajuste["g"], 1), residuo_mm=round(ajuste["residuo_mm"], 1),
                     confere_com_a_gravidade=bool(desvio <= TOLERANCIA_G))
    if alto is not None and baixo is not None:
        dados.update(preparacao_q=int(s["q"][fundo]), agachou_m=round(nivel_em_pe(s) - baixo, 2),
                     impulso_s=round((a - fundo) / fps, 2), subida_do_fundo_ao_apice_m=round(alto - baixo, 2))
    if amortecido is not None:
        dados.update(amortecimento_q=int(s["q"][depois]), amortecimento_s=round((depois - b) / fps, 2),
                     afundou_na_chegada_m=round(nivel_em_pe(s) - amortecido, 2))
    for rotulo, ini, fim in (("joelho_max_preparacao", a - j if fundo is None else fundo - 3, a),
                             ("joelho_max_amortecimento", b, b + j if depois is None else depois + 3)):
        maiores = [v for v in (_extremo(s, f"joelho{x}", ini, fim, np.nanargmax)[1] for x in ("_e", "_d"))
                   if v is not None]
        dados[rotulo] = round(max(maiores), 0) if maiores else None
    if not dados.get("confere_com_a_gravidade"):             # não é voo livre, ou a escala está errada
        for chave in ("agachou_m", "subida_do_fundo_ao_apice_m", "afundou_na_chegada_m"):
            dados.pop(chave, None)
    return dados


# ---------------------------------------------------------------- desenho

PAINEIS = (("Altura do centro de massa (m)", ("centro de massa",)),
           ("Velocidade vertical (m/s)", ("velocidade",)),
           ("Joelho dobrado (graus, 0 = reto)", ("joelho_e", "joelho_d")),
           ("Quadril dobrado (graus, 0 = reto)", ("quadril_e", "quadril_d")),
           ("Tronco inclinado na tela (graus, 0 = vertical na imagem, não no mundo)", ("tronco",)))


def _limites(vs):
    v = np.concatenate(vs)
    v = v[~np.isnan(v)]
    if not len(v):
        return 0.0, 1.0
    a, b = float(v.min()), float(v.max())
    folga = max((b - a) * 0.12, 0.05)
    return a - folga, b + folga


def grafico(s, voos, saltos, largura=1280):
    alt_painel, topo, esq, dir_ = 190, 66, 78, 24
    img = Image.new("RGB", (largura, topo + alt_painel * len(PAINEIS) + 36), FUNDO)
    d = ImageDraw.Draw(img)
    d.text((esq, 8), "Curvas do salto", fill=TINTA, font=saida.fonte(24, True))
    d.text((esq, 40), "faixa amarela = no ar · tracejado = parábola ajustada · buraco na linha = sem medida",
           fill=SUAVE, font=saida.fonte(15))
    for i, (rotulo, _, _, cor) in enumerate(LADOS):
        x = largura - 190 + 90 * i
        d.line([x, 20, x + 26, 20], fill=cor, width=3)
        d.text((x + 32, 11), {"E": "esq.", "D": "dir."}[rotulo], fill=TINTA, font=saida.fonte(16))
    t0, t1 = s["t"][0], s["t"][-1]
    px = lambda t: esq + (largura - esq - dir_) * (t - t0) / max(t1 - t0, 1e-9)
    for p, (titulo, nomes) in enumerate(PAINEIS):
        y0, y1 = topo + p * alt_painel + 26, topo + (p + 1) * alt_painel - 8
        lo, hi = _limites([s[n] for n in nomes])
        py = lambda v: y1 - (y1 - y0) * (v - lo) / (hi - lo)
        for a, b in voos:
            d.rectangle([px(s["t"][a]), y0, px(s["t"][b]), y1], fill=VOO_FUNDO)
        d.text((esq, y0 - 22), titulo, fill=TINTA, font=saida.fonte(16, True))
        casas = 1 if hi - lo > 1 else 2
        for v in np.linspace(lo, hi, 4):
            d.line([esq, py(v), largura - dir_, py(v)], fill=GRADE, width=1)
            d.text((8, py(v) - 8), (f"{v:.0f}" if hi - lo > 10 else f"{v:.{casas}f}").replace(".", ","),
                   fill=SUAVE, font=saida.fonte(13))
        for n in nomes:
            cor = next((c for _, sufixo, _, c in LADOS if n.endswith(sufixo)), TINTA)
            anterior = None
            for t, v in zip(s["t"], s[n]):
                if np.isnan(v):
                    anterior = None
                    continue
                atual = (px(t), py(v))
                if anterior:
                    d.line([anterior, atual], fill=cor, width=2)
                anterior = atual
        if p == 0:
            for (a, b), dados in zip(voos, saltos):
                ajuste = parabola(s, a, b)
                if not ajuste:
                    continue
                ts = np.linspace(s["t"][a], s["t"][b], 40)
                pontos = [(px(t), py(np.polyval(ajuste["c"], t))) for t in ts]
                for k in range(0, len(pontos) - 1, 3):
                    d.line(pontos[k:k + 2], fill=(227, 73, 72), width=3)
                texto = f"g = {ajuste['g']:.1f} m/s²".replace(".", ",")
                if not dados.get("confere_com_a_gravidade"):
                    texto += "  NÃO CONFERE: apoio no meio ou escala errada"
                d.text((px(s["t"][a]), y1 - 20), texto, fill=TINTA, font=saida.fonte(15, True))
    y = topo + alt_painel * len(PAINEIS)
    for t in np.arange(np.ceil(t0 * 2) / 2, t1 + 1e-9, 0.5):
        d.line([px(t), y, px(t), y + 5], fill=SUAVE)
        d.text((px(t) - 16, y + 8), f"{t:.1f} s".replace(".", ","), fill=SUAVE, font=saida.fonte(13))
    return img


def tira(video, inicio_s, fps, saltos, largura=1280, altura=330):
    """Os quadros dos momentos de cada salto, para conferir as curvas olhando."""
    momentos = (("preparação", "preparacao_q"), ("saída", "saida_q"), ("ápice", "apice_q"),
                ("chegada", "chegada_q"), ("amortecimento", "amortecimento_q"))
    linhas = []
    for i, dados in enumerate(saltos):
        linha = Image.new("RGB", (largura, altura + 24), FUNDO)
        d = ImageDraw.Draw(linha)
        for j, (nome, chave) in enumerate(momentos):
            q = dados.get(chave)
            if q is None:
                continue
            bruto = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{inicio_s + q / fps:.4f}", "-i", str(video),
                                    "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
                                   capture_output=True, check=True).stdout
            import io
            quadro = Image.open(io.BytesIO(bruto)).convert("RGB")
            quadro.thumbnail((largura // 5 - 8, altura))
            linha.paste(quadro, (j * largura // 5 + 4, 24))
            d.text((j * largura // 5 + 6, 3), f"{i + 1} · {nome} · q{q}", fill=TINTA, font=saida.fonte(14, True))
        linhas.append(linha)
    return linhas


def analisar(dados, pessoa=1, de_q=None, ate_q=None, voo=None):
    linhas = dados["pessoas"][pessoa - 1]["quadros"]
    linhas = [x for x in linhas if (de_q is None or x["q"] >= de_q) and (ate_q is None or x["q"] <= ate_q)]
    if not linhas:
        raise SystemExit("Nenhum quadro nessa faixa para essa pessoa.")
    s = series(linhas, dados["fps"])
    if np.isnan(s["centro de massa"]).all():
        raise SystemExit("Sem altura nessa faixa: o trecho precisa estar coberto pela grade do piso.")
    if voo:
        base = int(s["q"][0])
        voos = [(max(a - base, 0), min(b - base, len(s["q"]) - 1)) for a, b in voo]
    else:
        voos = achar_voos(s)
    return s, voos, [salto(s, a, b, dados["fps"]) for a, b in voos]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("dados")
    a.add_argument("--saida", required=True)
    a.add_argument("--pessoa", type=int, default=1)
    a.add_argument("--de-q", type=int)
    a.add_argument("--ate-q", type=int)
    a.add_argument("--voo", help="trechos no ar marcados a olho, ex. 529:537,580:588")
    a.add_argument("--video", help="o mesmo vídeo lido pelo varios.py: acrescenta a tira de quadros")
    a = a.parse_args(argv)
    dados = json.loads(Path(a.dados).read_text(encoding="utf-8"))
    voo = [tuple(int(v) for v in p.split(":")) for p in a.voo.split(",")] if a.voo else None
    s, voos, saltos = analisar(dados, a.pessoa, a.de_q, a.ate_q, voo)
    destino = Path(a.saida)
    destino.mkdir(parents=True, exist_ok=True)
    partes = [grafico(s, voos, saltos)]
    if a.video:
        partes += tira(a.video, dados.get("inicio_s", 0.0), dados["fps"], saltos)
    folha = Image.new("RGB", (partes[0].width, sum(p.height for p in partes)), FUNDO)
    y = 0
    for p in partes:
        folha.paste(p, (0, y))
        y += p.height
    folha.save(destino / "curvas.png")
    limpo = lambda v: [None if np.isnan(x) else round(float(x), 3) for x in v]
    (destino / "curvas.json").write_text(json.dumps(
        {"voo_marcado": "a olho" if voo else "pelo programa", "nivel_em_pe_m": round(nivel_em_pe(s), 3),
         "saltos": saltos, "series": {n: limpo(v) for n, v in s.items() if n != "q"}, "quadros": [int(q) for q in s["q"]]},
        ensure_ascii=False), encoding="utf-8")
    print(f"{len(saltos)} salto(s)")
    for x in saltos:
        print(" ", x)


if __name__ == "__main__":
    main()
