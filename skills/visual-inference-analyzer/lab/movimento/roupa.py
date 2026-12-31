"""Roupa e acessórios (etapa 5): perna coberta não é medida, e o tecido tem uma trilha própria.

Usa a silhueta que o modelo de pontos devolve junto com os pontos. Uma perna à mostra, de bermuda ou de
armadura justa ocupa um trecho estreito da silhueta no joelho e na canela; sob manto o trecho é largo. Aí os
pontos da perna são palpite da rede e saem como não vistos. Calça larga com as pernas coladas e outra pessoa
encostada dão o mesmo sinal, por isso a marca se chama "coberta", sem dizer pelo quê. Deitado, sentado ou
perna levantada não é julgado: as partes do corpo se sobrepõem na silhueta.

Limites medidos em quatro vídeos, com um só exemplo de manto (Dark Souls III). Não cobre braço sob tecido,
nem escudo ou arma, que ficam quase sempre fora da silhueta.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import saida

PERNAS = {"perna_esq": (23, 25, 27, 29, 31), "perna_dir": (24, 26, 28, 30, 32)}
LARGO_JOELHO = 0.62      # largura da silhueta no joelho, em "corpos" (tronco ou ombros, o que for maior)
LARGO_CANELA = 0.55
PENDENTE_GRAUS = 50      # tronco ou coxa além disto da vertical da imagem: não se julga
JANELA = 7               # quadros em que vale a maioria, para a marca não piscar
ALTURAS_DA_BARRA = (1.0, 1.7)   # 1 = linha do quadril, contado a partir dos ombros, em troncos
CORRELACAO_MINIMA = 0.5  # abaixo disto o atraso do tecido não é informado
PASSO = 1.0


def _no_recorte(r):
    """(máscara booleana 256×256, função imagem → recorte, escala px da imagem por px do recorte)."""
    bruta, m, t = r["silhueta"]
    inversa = np.linalg.inv(m)
    return bruta > 127, lambda p: (np.asarray(p, float) - t) @ inversa.T, float(np.sqrt(abs(np.linalg.det(m))))


def _corpo_px(p):
    """Tamanho de referência da pessoa na imagem: não encolhe quando o tronco se inclina para a câmera."""
    return max(float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2)),
               1.3 * float(np.linalg.norm(p[11] - p[12])), 1.0)


def _linha(mascara, ponto, direcao, alcance):
    """Posições (ao longo de `direcao`, em px do recorte) e o que é silhueta nelas."""
    s = np.arange(-alcance, alcance + PASSO, PASSO)
    xy = np.floor(ponto + s[:, None] * direcao).astype(int)
    dentro = ((xy >= 0) & (xy < mascara.shape[0])).all(1)
    valor = np.zeros(len(s), bool)
    valor[dentro] = mascara[xy[dentro, 1], xy[dentro, 0]]
    return s, valor


def _trecho(s, valor):
    """Comprimento do trecho contínuo de silhueta que passa pelo ponto (0 se o ponto está fora)."""
    meio = len(s) // 2
    if not valor[meio]:
        return 0.0
    antes, depois = valor[:meio][::-1], valor[meio + 1:]
    n = 1 + (len(antes) if antes.all() else int(np.argmin(antes))) \
        + (len(depois) if depois.all() else int(np.argmin(depois)))
    return n * PASSO


def larguras(r):
    """{perna: (largura no joelho, largura na canela)} em corpos, perpendicular ao osso."""
    mascara, levar, _ = _no_recorte(r)
    p = levar(r["pontos"][:, :2])
    corpo = _corpo_px(p)
    saida = {}
    for nome, (quadril, joelho, tornozelo, *_) in PERNAS.items():
        medidas_ = []
        for ponto, osso in ((p[joelho], p[tornozelo] - p[quadril]),
                            ((p[joelho] + p[tornozelo]) / 2, p[tornozelo] - p[joelho])):
            n = np.array((-osso[1], osso[0])) / max(float(np.linalg.norm(osso)), 1e-9)
            medidas_.append(_trecho(*_linha(mascara, ponto, n, 2.0 * corpo)) / corpo)
        saida[nome] = tuple(medidas_)
    return saida


def _em_pe(v):
    """O vetor, apontado para baixo na imagem, está perto da vertical."""
    return v[1] > np.cos(np.radians(PENDENTE_GRAUS)) * np.linalg.norm(v)


def _cobertas(r):
    """Pernas cobertas neste quadro. Perna cujo joelho caiu fora da silhueta acompanha a outra."""
    p = r["pontos"]
    if not _em_pe((p[23] + p[24]) / 2 - (p[11] + p[12]) / 2):
        return set()
    medidas_ = larguras(r)
    largas = {n for n, (j, c) in medidas_.items() if j > LARGO_JOELHO and c > LARGO_CANELA
              and _em_pe(p[PERNAS[n][1]] - p[PERNAS[n][0]])}
    if len(largas) == 1 and any(medidas_[n][0] == 0 for n in PERNAS if n not in largas):
        return set(PERNAS)
    return largas


def cobertas(trilha):
    """{quadro: {pernas cobertas}}, pela maioria dos quadros da janela."""
    cru = {k: _cobertas(r) for k, r in trilha.items() if "silhueta" in r}
    meia = JANELA // 2
    saida = {}
    for k in cru:
        perto = [cru[q] for q in range(k - meia, k + meia + 1) if q in cru]
        marcadas = {n for n in PERNAS if 2 * sum(n in x for x in perto) > len(perto)}
        if marcadas:
            saida[k] = marcadas
    return saida


def marcar(trilhas):
    """Põe `coberta` no resultado e tira a visibilidade das juntas cobertas. Devolve a contagem."""
    contagem = {"quadros_pessoa": 0, "perna_esq": 0, "perna_dir": 0, "sem_silhueta": 0}
    for trilha in trilhas:
        marcas = cobertas(trilha)
        for k, r in trilha.items():
            contagem["quadros_pessoa"] += 1
            contagem["sem_silhueta"] += "silhueta" not in r
            if k not in marcas:
                continue
            visivel = np.array(r["visivel"], float)
            for nome in marcas[k]:
                visivel[list(PERNAS[nome][1:])] = 0.0
                contagem[nome] += 1
            r["visivel"], r["coberta"] = visivel, marcas[k]
    return contagem


def barra(r):
    """Bordas da silhueta nas alturas do quadril e abaixo, relativas ao eixo do tronco, em corpos.

    {"1.0": (esquerda, direita), "1.7": ...} na tela; altura sem silhueta fica fora.
    """
    mascara, levar, _ = _no_recorte(r)
    p = levar(r["pontos"][:, :2])
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    corpo, eixo = _corpo_px(p), quadril - ombros
    n = np.array((eixo[1], -eixo[0])) / max(float(np.linalg.norm(eixo)), 1e-9)     # aponta para +x da tela
    saida = {}
    for u in ALTURAS_DA_BARRA:
        s, valor = _linha(mascara, ombros + eixo * u, n, 2.0 * corpo)
        if valor.any():
            saida[str(u)] = (float(s[valor].min() / corpo), float(s[valor].max() / corpo))
    return saida


def atraso(referencia, resposta, fps, maximo_s=0.5):
    """(segundos que a resposta vem depois da referência, correlação) ou None se não há relação clara.

    As duas séries são amostradas quadro a quadro; NaN é buraco. A tendência lenta é retirada, então só
    mede balanço que vai e volta.
    """
    def alisar(v):
        v = np.array(v, float)
        bom = np.isfinite(v)
        if bom.sum() < 3 * fps * maximo_s:
            return None
        v = np.interp(np.arange(len(v)), np.flatnonzero(bom), v[bom])
        n = int(fps) | 1
        tendencia = np.convolve(np.pad(v, n // 2, mode="edge"), np.ones(n) / n, mode="valid")
        return v - tendencia

    a, b = alisar(referencia), alisar(resposta)
    if a is None or b is None or a.std() < 1e-6 or b.std() < 1e-6:
        return None
    passos = range(0, int(maximo_s * fps) + 1)
    valores = [np.corrcoef(a[:len(a) - d], b[d:])[0, 1] for d in passos]
    d = int(np.argmax(np.abs(valores)))
    if abs(valores[d]) < CORRELACAO_MINIMA or d == passos[-1]:
        return None
    return d / fps, float(valores[d])


COR = (190, 120, 255)


def contorno(d, r, tamanho, escala):
    """Pinta de leve a silhueta, risca a borda e marca os extremos do tecido sobre o quadro (`d` do PIL)."""
    bruta, m, t = r["silhueta"]
    inversa = np.linalg.inv(np.asarray(m) * escala)
    desloca = -inversa @ (np.asarray(t) * escala)
    mascara = Image.fromarray(bruta).transform(tamanho, Image.AFFINE, (inversa[0, 0], inversa[0, 1], desloca[0],
                                                                       inversa[1, 0], inversa[1, 1], desloca[1]))
    mascara = mascara.point(lambda v: 255 if v > 127 else 0)
    borda = Image.fromarray(np.asarray(mascara) - np.asarray(mascara.filter(ImageFilter.MinFilter(5))))
    d.bitmap((0, 0), mascara.point(lambda v: 55 if v else 0), fill=COR + (255,))
    d.bitmap((0, 0), borda, fill=COR + (255,))
    p = r["pontos"][:, :2] * escala
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    corpo, eixo = _corpo_px(p), quadril - ombros
    n = np.array((eixo[1], -eixo[0])) / max(float(np.linalg.norm(eixo)), 1e-9)
    for u, (a, b) in barra(r).items():
        pontas = [ombros + eixo * float(u) + n * v * corpo for v in (a, b)]
        d.line([tuple(pontas[0]), tuple(pontas[1])], fill=(255, 255, 255, 170), width=1)
        for x, y in pontas:
            d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 255, 255, 255), outline=(60, 20, 90, 255), width=2)


def series(trilha, quadros):
    """Por quadro (0..quadros-1, NaN onde não há), em corpos: ombros e centro do tecido na tela, a largura do
    tecido e "fora", o quanto o centro dele está fora do eixo do corpo. "largura" e "fora" são a trilha do tecido,
    separada do esqueleto; não mudam quando a câmera só se desloca."""
    saida_ = {n: np.full(quadros, np.nan) for n in ("ombros", "tecido", "largura", "fora")}
    alturas = str(ALTURAS_DA_BARRA[-1])
    corpos = [_corpo_px(r["pontos"][:, :2]) for r in trilha.values()]
    escala = float(np.median(corpos)) if corpos else 1.0
    for k, r in trilha.items():
        p = r["pontos"][:, :2]
        if "silhueta" not in r or not _em_pe((p[23] + p[24]) / 2 - (p[11] + p[12]) / 2):
            continue
        bordas = barra(r).get(alturas)
        if not bordas:
            continue
        ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
        corpo = _corpo_px(p)
        eixo_x = ombros[0] + (quadril[0] - ombros[0]) * ALTURAS_DA_BARRA[-1]
        saida_["ombros"][k] = ombros[0] / escala
        saida_["tecido"][k] = (eixo_x + sum(bordas) / 2 * corpo) / escala
        saida_["largura"][k] = (bordas[1] - bordas[0]) * corpo / escala
        saida_["fora"][k] = sum(bordas) / 2 * corpo / escala
    return saida_


def frase_do_atraso(achado, fps):
    """O que o gráfico pode afirmar. Atraso zero sai de graça (o centro do tecido é contado a partir do próprio
    corpo), então só atraso de 2 quadros ou mais vira número."""
    if achado and achado[0] > 1.5 / fps:
        return f"o tecido segue os ombros com {achado[0]:.2f} s de atraso (correlação {achado[1]:+.2f})"
    if achado:
        return "atraso do tecido: não deu para medir (na tela ele anda junto com o corpo)"
    return "atraso do tecido: não deu para medir (sem relação clara entre os dois balanços)"


def grafico(dados, fps, titulo, largura=1280):
    """Figura: largura do tecido e balanço dele contra o dos ombros, ao longo do tempo."""
    paineis = (("Largura da silhueta abaixo do quadril (corpos)", (("largura", COR),)),
               ("Tecido fora do eixo do corpo (corpos; 0 = centrado)", (("fora", COR),)),
               ("Para os lados, na tela (corpos, sem a tendência lenta): ombros em branco, tecido em roxo",
                (("ombros", (230, 232, 240)), ("tecido", COR))))
    alto = 200
    im = Image.new("RGB", (largura, 90 + alto * len(paineis)), saida.FUNDO)
    d = ImageDraw.Draw(im)
    d.text((20, 14), titulo, fill=(240, 242, 248), font=saida.fonte(24, True))
    frase = frase_do_atraso(atraso(dados["ombros"], dados["tecido"], fps), fps)
    d.text((20, 50), frase, fill=(190, 195, 210), font=saida.fonte(18))
    n = len(dados["largura"])
    for i, (nome, linhas_) in enumerate(paineis):
        topo = 90 + alto * i
        d.text((20, topo), nome, fill=(190, 195, 210), font=saida.fonte(17))
        valores = []
        for chave, cor_ in linhas_:
            v = dados[chave].copy()
            if i == 2 and np.isfinite(v).sum() > 2:
                bom = np.isfinite(v)
                cheio = np.interp(np.arange(n), np.flatnonzero(bom), v[bom])
                janela = int(fps) | 1
                v = v - np.convolve(np.pad(cheio, janela // 2, mode="edge"), np.ones(janela) / janela, mode="valid")
            valores.append((v, cor_))
        tudo = np.concatenate([v[np.isfinite(v)] for v, _ in valores])
        if not tudo.size:
            continue
        lo, hi = float(tudo.min()), float(tudo.max())
        hi = max(hi, lo + 0.1)
        x0, x1, y0, y1 = 70, largura - 20, topo + 30, topo + alto - 20
        for v_ in (lo, (lo + hi) / 2, hi):
            y = y1 - (v_ - lo) / (hi - lo) * (y1 - y0)
            d.line([(x0, y), (x1, y)], fill=(60, 64, 80))
            d.text((x0 - 8, y), f"{v_:.2f}".replace(".", ","), fill=(150, 155, 170), font=saida.fonte(14), anchor="rm")
        for v, cor_ in valores:
            anterior = None
            for k in range(n):
                if not np.isfinite(v[k]):
                    anterior = None
                    continue
                ponto = (x0 + k / max(n - 1, 1) * (x1 - x0), y1 - (v[k] - lo) / (hi - lo) * (y1 - y0))
                if anterior:
                    d.line([anterior, ponto], fill=cor_, width=2)
                anterior = ponto
    d.text((70, im.height - 18), "0 s", fill=(150, 155, 170), font=saida.fonte(14))
    d.text((largura - 20, im.height - 18), f"{n / fps:.1f} s".replace(".", ","), fill=(150, 155, 170),
           font=saida.fonte(14), anchor="ra")
    return im
