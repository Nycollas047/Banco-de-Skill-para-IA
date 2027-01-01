"""Rosto: boca, pálpebras, sobrancelhas, giro da cabeça e olhar, quadro a quadro. EXPERIMENTAL.

Como as partes se encaixam:
    detector de rosto (ou a cabeça do rastreio do corpo) ─► recorte ─► 468 pontos (MediaPipe Face Mesh)
        ├─► medidas geométricas: boca, olhos, sobrancelhas, rotação da cabeça
        └─► pupila: centro da mancha escura entre as pálpebras, pelos pixels (o modelo de pontos não dá a íris)
    └─► series(): curvas alisadas de 0 a 1, com buraco onde não deu para medir

    python rosto.py VIDEO --de S --ate S --saida DIR

O que sai são movimentos (quanto a boca abre, para onde o olho aponta), não quem é a pessoa nem o que ela sente.
Limites: de perfil metade do rosto é inventada pelo modelo; óculos, sombra e rosto pequeno derrubam o olhar; o olhar
é a posição da pupila no olho, não o ponto do mundo para onde se olha.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from via_normal import precisa

LADO = 192
OLHOS = {"d": dict(canto=(33, 133), cima=(159, 158, 160), baixo=(145, 153, 144), sobrancelha=(105, 66, 107)),
         "e": dict(canto=(263, 362), cima=(386, 385, 387), baixo=(374, 380, 373), sobrancelha=(334, 296, 336))}
OLHO_MINIMO_PX = 12       # largura do olho na imagem: abaixo disto não há pupila para medir
PERFIL_GRAUS = 32         # rosto a mais que isto da câmera (somando virar e erguer): boca e olhos são chute do modelo.
                          # Visto em dois atores gritando: boca escancarada saiu "fechada" com presença alta


def _interprete(pasta, nome):
    Interpreter = precisa("ai_edge_litert.interpreter", "ai-edge-litert").Interpreter
    caminho = Path(pasta) / nome
    if not caminho.is_file():
        raise SystemExit(f"Falta {caminho}. Rode: python obter_modelos.py {pasta}")
    it = Interpreter(str(caminho))
    it.allocate_tensors()
    return it, it.get_input_details()[0]["index"], {d["name"]: d["index"] for d in it.get_output_details()}


def _ancoras():
    saida = []
    for passo, por_celula in ((8, 2), (16, 6)):
        n = 128 // passo
        for y in range(n):
            for x in range(n):
                saida += [((x + 0.5) / n, (y + 0.5) / n)] * por_celula
    return np.array(saida)


class Rosto:
    def __init__(self, pasta):
        self.det, self.det_e, self.det_s = _interprete(pasta, "face_detection_short_range.tflite")
        fina = Path(pasta) / "face_attention.tflite"                        # vê pálpebra, sobrancelha e íris de cada lado
        if fina.is_file():
            import malha_fina
            self.fina = malha_fina.MalhaFina(fina)
        else:
            self.fina = None
            self.malha, self.malha_e, self.malha_s = _interprete(pasta, "face_landmark.tflite")
        self.ancoras = _ancoras()

    def detectar(self, imagem, caixa=None):
        """(nota, centro, lado, ângulo) do rosto mais certo na `caixa` (x0, y0, lado), ou na imagem toda e em
        quadrados dela (o detector só vê rosto que ocupe boa parte do recorte)."""
        w, h = imagem.size
        if caixa is not None:
            caixas = [caixa]
        else:
            m = min(w, h)
            caixas = [((w - max(w, h)) / 2, (h - max(w, h)) / 2, max(w, h))]
            for f in (1.0, 0.55):
                l = m * f
                xs = np.unique(np.linspace(0, w - l, int(np.ceil(1.5 * (w / l) - 0.5)) or 1))
                ys = np.unique(np.linspace(0, h - l, int(np.ceil(1.5 * (h / l) - 0.5)) or 1))
                caixas += [(x, y, l) for x in xs for y in ys]
        melhor = None
        for x0, y0, l in caixas:
            rec = imagem.transform((128, 128), Image.AFFINE, (l / 128, 0, x0, 0, l / 128, y0), resample=Image.BILINEAR)
            self.det.set_tensor(self.det_e, np.asarray(rec, np.float32)[None] / 127.5 - 1)
            self.det.invoke()
            notas = 1 / (1 + np.exp(-np.clip(self.det.get_tensor(self.det_s["classificators"])[0, :, 0], -50, 50)))
            k = int(notas.argmax())
            if notas[k] < 0.5 or (melhor and notas[k] <= melhor[0]):
                continue
            r = self.det.get_tensor(self.det_s["regressors"])[0, k] / 128
            escala, origem = l, np.array([x0, y0])
            centro = (self.ancoras[k] + r[:2]) * escala + origem
            olho_d, olho_e = (self.ancoras[k] + r[4:6]), (self.ancoras[k] + r[6:8])
            v = (olho_e - olho_d)
            melhor = (float(notas[k]), centro, float(max(r[2], r[3]) * escala * 1.5), float(np.degrees(np.arctan2(v[1], v[0]))))
        return melhor

    def pontos(self, imagem, centro, lado, angulo):
        """(468 × 3 em pixels da imagem, presença). `angulo`: inclinação da linha dos olhos, em graus."""
        a = np.radians(angulo)
        k = lado / LADO
        m = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * k
        t = np.asarray(centro, float) - m @ (LADO / 2, LADO / 2)
        rec = imagem.transform((LADO, LADO), Image.AFFINE, (m[0, 0], m[0, 1], t[0], m[1, 0], m[1, 1], t[1]),
                               resample=Image.BILINEAR)
        if self.fina:
            import malha_fina
            s = self.fina(np.asarray(rec, np.float32) / 255.0)
            p, bruto = malha_fina.juntar(s), float(s["conv_faceflag"][0])
            return np.column_stack((p[:, :2] @ m.T + t, p[:, 2] * k)), float(1 / (1 + np.exp(-np.clip(bruto, -50, 50))))
        self.malha.set_tensor(self.malha_e, np.asarray(rec, np.float32)[None] / 255.0)
        self.malha.invoke()
        p = self.malha.get_tensor(self.malha_s["conv2d_21"]).reshape(468, 3)
        bruto = float(self.malha.get_tensor(self.malha_s["conv2d_31"]).ravel()[0])
        presenca = bruto if 0 <= bruto <= 1 else 1 / (1 + np.exp(-bruto))
        return np.column_stack((p[:, :2] @ m.T + t, p[:, 2] * k)), presenca

    def seguir(self, quadros, cabecas=None):
        """Por quadro: {"p": pontos, "presenca"} ou None. `cabecas` = (x, y, lado) por quadro, do rastreio do corpo."""
        saida, regiao = [], None
        for k, q in enumerate(quadros):
            im = Image.fromarray(q)
            tentar = [regiao] if regiao else []
            achou = None
            for passo in range(2):
                for r in tentar:
                    p, pres = self.pontos(im, *r)
                    if pres >= 0.5:
                        p, pres = self.pontos(im, *proxima(p))               # segunda passada no recorte que ela indica
                    if pres >= 0.5:
                        achou = {"p": p, "presenca": pres}
                        break
                if achou or passo:
                    break
                d = None
                if cabecas is not None and cabecas[k] is not None:
                    x, y, l = cabecas[k]
                    d = self.detectar(im, (x - l, y - l, 2 * l))
                d = d or self.detectar(im)
                tentar = [d[1:]] if d else []
            regiao = proxima(achou["p"]) if achou else None
            saida.append(achou)
        return saida


def proxima(p):
    v = p[263, :2] - p[33, :2]
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    return (lo + hi) / 2, float(max(hi - lo) * 1.5), float(np.degrees(np.arctan2(v[1], v[0])))


def rotacao_da_cabeca(p):
    """Matriz com colunas [direita dele → esquerda da imagem invertida, para baixo, para trás], dos pontos da malha."""
    x = p[454] - p[234]                                                    # da face direita dele para a esquerda
    y = p[152] - p[10]
    x = x / np.linalg.norm(x)
    y = y - x * (y @ x)
    y = y / np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def angulos_da_cabeca(r):
    """(virar, erguer, tombar) em graus. virar > 0: para a esquerda dele; erguer > 0: queixo para cima; tombar > 0:
    a cabeça cai para a esquerda dele."""
    f = -r[:, 2]                                                           # para onde o rosto aponta (z: longe)
    return (float(np.degrees(np.arctan2(f[0], -f[2]))), float(np.degrees(np.arcsin(np.clip(-f[1], -1, 1)))),
            float(np.degrees(np.arctan2(r[1, 0], np.hypot(r[0, 0], r[2, 0])))))


def pupila(luma, p, olho):
    """(x, y, confiança): posição da pupila no olho. x de -1 (direita dele) a 1, y de -1 (baixo) a 1; None se não dá."""
    o = OLHOS[olho]
    a, b = p[o["canto"][0], :2], p[o["canto"][1], :2]
    if olho == "e":
        a, b = b, a                                                        # a: lado direito dele, b: esquerdo
    cima, baixo = p[list(o["cima"]), :2].mean(0), p[list(o["baixo"]), :2].mean(0)
    largura, abertura = np.linalg.norm(b - a), np.linalg.norm(cima - baixo)
    if largura < OLHO_MINIMO_PX or abertura < 0.14 * largura:
        return None
    ex = (b - a) / largura
    ey = np.array([ex[1], -ex[0]])                                         # para cima na imagem
    meio = (a + b) / 2
    xs, ys = np.meshgrid(np.linspace(-0.42, 0.42, 43), np.linspace(-0.42, 0.42, 19))
    pos = meio + xs[..., None] * largura * ex + (ys[..., None] * abertura + ((cima + baixo) / 2 - meio) @ ey) * ey
    h, w = luma.shape
    ix, iy = np.round(pos[..., 0]).astype(int), np.round(pos[..., 1]).astype(int)
    if ix.min() < 0 or iy.min() < 0 or ix.max() >= w or iy.max() >= h:
        return None
    v = luma[iy, ix].astype(float)
    claro, escuro = np.percentile(v, 90), np.percentile(v, 5)
    if claro - escuro < 18:
        return None
    peso = np.clip((escuro + 0.35 * (claro - escuro) - v) / (claro - escuro), 0, None)
    # a íris é uma mancha compacta: fica a janela de largura de uma íris com mais escuro
    coluna = np.convolve(peso.sum(0), np.ones(17), "same")
    c = int(coluna.argmax())
    faixa = slice(max(0, c - 9), c + 10)
    soma = peso[:, faixa].sum()
    if soma <= 0:
        return None
    x = float((peso[:, faixa] * xs[:, faixa]).sum() / soma)
    y = float((peso[:, faixa] * ys[:, faixa]).sum() / soma)
    return np.clip(x / 0.28, -1, 1), np.clip(y / 0.3, -1, 1), float(min(1.0, (claro - escuro) / 60) * coluna[c] / peso.sum())


def iris(p, olho):
    """(x, y, confiança) como em `pupila`, mas pelo centro da íris que o modelo refinado dá."""
    o = OLHOS[olho]
    a, b = p[o["canto"][0], :2], p[o["canto"][1], :2]
    if olho == "e":
        a, b = b, a
    largura = np.linalg.norm(b - a)
    abertura = np.linalg.norm(p[list(o["cima"]), :2].mean(0) - p[list(o["baixo"]), :2].mean(0))
    if largura < OLHO_MINIMO_PX or abertura < 0.14 * largura:
        return None
    ex = (b - a) / largura
    d = p[468 if olho == "d" else 473, :2] - (a + b) / 2
    return float(np.clip(d @ ex / (0.28 * largura), -1, 1)), float(np.clip(d @ (ex[1], -ex[0]) / (0.16 * largura), -1, 1)), 1.0


def medir(quadro, p):
    """Medidas de um quadro, sem alisar. Razões entre distâncias do próprio rosto, no espaço 3D da malha."""
    d = lambda a, b: float(np.linalg.norm(p[a] - p[b]))
    largura_boca, altura_rosto = d(78, 308), d(10, 152)
    virar, erguer, tombar = angulos_da_cabeca(rotacao_da_cabeca(p))
    m = {"boca_aberta": d(13, 14) / max(d(168, 2), 1e-6), "boca_larga": largura_boca / max(d(234, 454), 1e-6),
         "virar": virar, "erguer": erguer, "tombar": tombar, "altura_px": altura_rosto, "cortado": bool((p[:, :2] < 0).any() or (p[:, 0] >= quadro.shape[1]).any() or (p[:, 1] >= quadro.shape[0]).any())}
    fora = np.degrees(np.arccos(np.clip(np.cos(np.radians(virar)) * np.cos(np.radians(erguer)), -1, 1)))
    m["perfil"] = bool(fora > PERFIL_GRAUS)
    luma = np.asarray(Image.fromarray(quadro).convert("L"))
    olhares = []
    for s, o in OLHOS.items():
        cima, baixo = p[list(o["cima"])].mean(0), p[list(o["baixo"])].mean(0)
        m[f"olho_{s}"] = float(np.linalg.norm(cima - baixo)) / max(d(*o["canto"]), 1e-6)
        m[f"sobrancelha_{s}"] = float(np.linalg.norm(p[list(o["sobrancelha"])].mean(0) - cima)) / max(altura_rosto, 1e-6)
        if not m["perfil"] and not (virar > 25 and s == "e") and not (virar < -25 and s == "d"):
            olhares.append(iris(p, s) if len(p) > 468 else pupila(luma, p, s))
    olhares = [o for o in olhares if o and o[2] > 0.5]
    if m["perfil"] or m["cortado"]:                                        # não medido é diferente de fechado
        if m["cortado"] or fora > 55:
            m["virar"] = m["erguer"] = m["tombar"] = np.nan
        for c in ("boca_aberta", "olho_e", "olho_d", "sobrancelha_e", "sobrancelha_d"):
            m[c] = np.nan
        olhares = []
    m["olhar_x"], m["olhar_y"] = (float(np.mean([o[i] for o in olhares])) for i in (0, 1)) if olhares else (np.nan, np.nan)
    return m


CURVAS = ("boca_aberta", "olho_e", "olho_d", "sobrancelha_e", "sobrancelha_d", "virar", "erguer", "tombar",
          "olhar_x", "olhar_y")


def _preencher(v, buraco):
    """Interpola buracos de até `buraco` quadros; maiores ficam NaN."""
    v, ok = np.array(v, float), np.isfinite(v)
    if ok.sum() < 2:
        return v
    cheio = np.interp(np.arange(len(v)), np.nonzero(ok)[0], v[ok])
    ruins = np.nonzero(~ok)[0]
    for trecho in np.split(ruins, np.nonzero(np.diff(ruins) > 1)[0] + 1):
        if len(trecho) and len(trecho) <= buraco and trecho[0] > 0 and trecho[-1] < len(v) - 1:
            v[trecho] = cheio[trecho]
    return v


def series(medidas, fps):
    """{curva: (F,)} prontas para animar: boca, olhos e sobrancelhas de 0 a 1; cabeça em graus; olhar de -1 a 1.
    A boca é alisada pouco (estalo é rápido) e a piscada também. NaN onde não deu para medir."""
    import estabilidade
    bruto = {c: np.array([m[c] if m else np.nan for m in medidas], float) for c in CURVAS}
    for c in bruto:
        bruto[c] = _preencher(bruto[c], int(round(0.2 * fps)))
        ok = np.isfinite(bruto[c])
        for t in np.split(np.nonzero(ok)[0], np.nonzero(np.diff(np.nonzero(ok)[0]) > 1)[0] + 1):
            if len(t) >= 5:
                x = bruto[c][t]
                if c.startswith("olhar"):
                    x = estabilidade._mediana(x, 5)
                bruto[c][t] = estabilidade._savitzky(x, 5, 2)
    s = {"boca": np.clip((bruto["boca_aberta"] - 0.03) / 0.85, 0, 1)}
    for l in "ed":
        o = bruto[f"olho_{l}"]
        aberto = np.nanpercentile(o, 80) if np.isfinite(o).any() else 1.0
        s[f"palpebra_{l}"] = np.clip(1 - (o - 0.12) / max(aberto - 0.12, 0.06), 0, 1)       # 1 = fechado
        b = bruto[f"sobrancelha_{l}"]
        meio = np.nanmedian(b) if np.isfinite(b).any() else 0.0
        s[f"sobrancelha_{l}"] = np.clip((b - meio) / 0.03, -1, 1)
    s.update({c: bruto[c] for c in ("virar", "erguer", "tombar", "olhar_x", "olhar_y")})
    return s


def relato(leituras, medidas):
    """O que deu para medir, em frações do trecho, e avisos."""
    n = max(len(leituras), 1)
    com = [m for m in medidas if m]
    f = lambda c: sum(c(m) for m in com) / n
    r = {"rosto": len(com) / n, "perfil": f(lambda m: m["perfil"]), "olhar": f(lambda m: np.isfinite(m["olhar_x"])),
         "altura_px_mediana": float(np.median([m["altura_px"] for m in com])) if com else 0.0}
    r["avisos"] = ([f"rosto achado só em {r['rosto']:.0%} dos quadros"] if r["rosto"] < 0.6 else []) + \
        ([f"rosto virado demais em {r['perfil']:.0%}: boca e olhos não medidos ali"] if r["perfil"] > 0.3 else []) + \
        ([f"olhar medido só em {r['olhar']:.0%} dos quadros"] if r["olhar"] < 0.5 else [])
    return r


def desenhar(quadro, leitura, medida, curvas, k):
    im = Image.fromarray(quadro).convert("RGB")
    d = ImageDraw.Draw(im)
    if leitura:
        p = leitura["p"]
        for i in range(0, 468, 3):
            d.point([tuple(p[i, :2])], fill=(90, 220, 255))
        for ciclo in ((78, 81, 13, 311, 308, 402, 14, 178, 78), (33, 160, 158, 133, 153, 144, 33),
                      (362, 385, 387, 263, 373, 380, 362), (105, 66, 107), (334, 296, 336)):
            d.line([tuple(p[i, :2]) for i in ciclo], fill=(255, 210, 60), width=2)
        r = rotacao_da_cabeca(p)
        n = p[1]
        d.line([tuple(n[:2]), tuple((n - r[:, 2] * medida["altura_px"] * 0.5)[:2])], fill=(255, 70, 70), width=3)
    v = lambda c: "--" if not np.isfinite(curvas[c][k]) else f"{curvas[c][k]:.2f}" if abs(curvas[c][k]) <= 1 else f"{curvas[c][k]:.0f}"
    d.rectangle((0, 0, 190, 50), fill=(0, 0, 0))
    d.text((4, 2), f"q{k} boca {v('boca')} palp {v('palpebra_d')}/{v('palpebra_e')}", fill="white")
    d.text((4, 18), f"virar {v('virar')} erguer {v('erguer')} tombar {v('tombar')}", fill="white")
    d.text((4, 34), f"olhar {v('olhar_x')} {v('olhar_y')}", fill="white")
    return im


def capturar(quadros, fps, modelos, cabecas=None, neutro_s=None):
    """(leituras, medidas, curvas, relato) de um trecho. Com o modelo refinado, `curvas` traz também a expressão
    ("expr_boca.sorri"...). `neutro_s` = instante, dentro do trecho, em que o rosto está relaxado."""
    r = Rosto(modelos)
    leituras = r.seguir(quadros, cabecas)
    medidas = [medir(q, l["p"]) if l else None for q, l in zip(quadros, leituras)]
    curvas, rel = series(medidas, fps), relato(leituras, medidas)
    if r.fina and any(medidas):
        import expressao
        ex, como = expressao.extrair(leituras, medidas, fps, expressao.fazer_base(modelos, r), neutro_s, {l: curvas[f"palpebra_{l}"] for l in "de"})
        curvas.update({f"expr_{j}.{a}": v for (j, a), v in ex.items()})
        curvas.update({"expr_olhos.lado": curvas["olhar_x"], "expr_olhos.alto": curvas["olhar_y"]})
        luz = []
        for q, l in zip(quadros, leituras):
            if l:
                (x0, y0), (x1, y1) = np.clip(l["p"][:468, :2].min(0), 0, None).astype(int), l["p"][:468, :2].max(0).astype(int)
                luz.append(float(np.median(q[y0:y1, x0:x1].mean(2))) if x1 > x0 and y1 > y0 else 0.0)
        rel["expressao"] = {**como, "brilho_do_rosto": round(float(np.median(luz)))}
        if rel["expressao"]["brilho_do_rosto"] < expressao.ESCURO:
            rel["avisos"].append(f"rosto escuro (brilho {rel['expressao']['brilho_do_rosto']} de 255): a boca costuma sair errada")
        if como["neutro"] == "estimado":
            rel["avisos"].append("rosto neutro estimado: diga um instante relaxado com --neutro para a expressão sair certa")
    return leituras, medidas, curvas, rel


def main(argv=None):
    import rastreio
    import saida
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video")
    a.add_argument("--de", type=float, default=0.0)
    a.add_argument("--ate", type=float)
    a.add_argument("--saida", required=True)
    a.add_argument("--modelos", default=str(Path(__file__).parent / "modelos"))
    a = a.parse_args(argv)
    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    leituras, medidas, curvas, r = capturar(quadros, fps, a.modelos)
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    np.savez(pasta / "rosto.npz", fps=fps, **curvas)
    (pasta / "rosto.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    pintar = lambda k: desenhar(quadros[k], leituras[k], medidas[k], curvas, k)
    saida.folha(pasta / "rosto_folha.png", pintar, [int(v) for v in np.linspace(0, len(quadros) - 1, 12)])
    print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
