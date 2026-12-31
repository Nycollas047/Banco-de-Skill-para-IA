"""A VIA como segunda testemunha do rastreio: os pixels andaram como os pontos do modelo? EXPERIMENTAL.

Como as partes se encaixam:
    modelo de pontos (onde acha que cada junta está) ─┐
                                                      ├─ comparar() → sobra por ponto e quadro → resumir()
    via.analyzers.optical_flow (para onde foi o pixel) ┘

Só mede; não corrige nada. O fluxo óptico também erra (pele lisa, borrão, movimento grande), por isso só entra o
ponto que volta ao lugar quando seguido ao contrário, o quadro precisa ter um quarto dos pontos conferidos, e toda
conta diz quanto do total ele conseguiu olhar.

Na pele lisa o limiar de textura da VIA recusava quase tudo, então o recorte passa por realce de contraste local e
um palpite em imagem reduzida (também por pixels, sem usar o modelo). Conferido com deslocamentos conhecidos num
quadro real: erro de ~0,1 px até ~17 px por quadro, nenhum aceito com erro acima de 1 px; a partir de ~25 px o
quadro fica sem julgar. Isso é um quadro de uma mão só: em textura sintética fina alguns pontos errados passaram
já com ~11 px, então uma sobra grande pede conferir o quadro a olho.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from via.analyzers import optical_flow  # noqa: E402
from via.core import to_luma  # noqa: E402

PARADO_PX = 0.5       # o pixel andou menos que isto: o ponto está em cima de algo parado
MINIMO_NO_QUADRO = 0.25   # abaixo disto o quadro não é julgado (movimento grande demais, borrão ou coberto)
REDUCOES = (6, 3)     # palpites em imagem reduzida, do mais grosso ao mais fino


def _media(a, r):
    s = np.pad(a, ((r + 1, r), (r + 1, r)), mode="edge").astype(np.float64).cumsum(0).cumsum(1)
    n = 2 * r + 1
    return ((s[n:, n:] - s[:-n, n:] - s[n:, :-n] + s[:-n, :-n]) / n ** 2).astype(np.float32)


def realcar(luma, r=7):
    """Contraste local: poros e dobras da pele passam a ter textura que dá para seguir."""
    d = luma - _media(luma, r)
    return 0.15 * d / np.sqrt(_media(d * d, r) + (2 / 255) ** 2)


def _reduzir(a, n):
    menor = Image.fromarray(a, mode="F").resize((max(1, a.shape[1] // n), max(1, a.shape[0] // n)), Image.Resampling.BOX)
    return np.asarray(menor, np.float32)


def seguir(luma_a, luma_b, pontos):
    """Para onde foi cada ponto de A em B, e se dá para confiar (ida e volta)."""
    a, b = realcar(luma_a), realcar(luma_b)
    palpite = np.zeros_like(pontos, np.float32)
    for n in REDUCOES:
        if min(a.shape) // n >= 32:
            menores = [optical_flow.pyramid(_reduzir(x, n)) for x in (a, b)]
            fluxo, ok = optical_flow.track(*menores, (pontos + 0.5) / n - 0.5, palpite / n)
            palpite = np.where(ok[:, None], fluxo * n, palpite)     # palpite que não voltou ao lugar não vale
    return optical_flow.track(optical_flow.pyramid(a), optical_flow.pyramid(b), pontos, palpite)


def comparar(quadros, pontos, ordem=None, visiveis=None, margem=48):
    """`pontos` = {quadro: (N, 2)} em pixels, só de quadros sem repetição e com detecção.

    `ordem` = os quadros sem repetição do trecho: só entram pares vizinhos nela (um buraco não vira um salto).
    `visiveis` = {quadro: (N,) bool}: ponto que o modelo não vê não é conferido.
    Devolve {k: {"pixel": (N, 2) deslocamento dos pixels, "modelo": (N, 2) deslocamento dos pontos,
    "olhar": (N,) pontos que cabia conferir, "ok": (N,) pontos conferidos}}.
    """
    h, w = quadros[0].shape[:2]
    ks = sorted(pontos) if ordem is None else list(ordem)
    saida = {}
    for a, b in zip(ks, ks[1:]):
        if a not in pontos or b not in pontos:
            continue
        pa, pb = np.asarray(pontos[a], np.float32)[:, :2], np.asarray(pontos[b], np.float32)[:, :2]
        junto = np.concatenate([pa, pb])
        x0, y0 = np.clip(junto.min(0) - margem, 0, [w - 1, h - 1]).astype(int)
        x1, y1 = np.clip(junto.max(0) + margem, 1, [w, h]).astype(int)
        origem = np.array([x0, y0], np.float32)
        luma_a, luma_b = (to_luma(quadros[k][y0:y1, x0:x1]) for k in (a, b))
        fluxo, ok = seguir(luma_a, luma_b, pa - origem)             # só pixels: não copia o modelo
        olhar = np.ones(len(pa), bool) if visiveis is None else visiveis[a] & visiveis[b]
        saida[b] = {"pixel": fluxo, "modelo": pb - pa, "olhar": olhar, "ok": ok & olhar}
    return saida


def resumir(pares, escala):
    """Números de calibragem. `escala` = tamanho do objeto em pixels (na mão, punho até a base do dedo médio).

    "ruido_parado" é o quanto o ponto treme quando o pixel embaixo dele não andou: abaixo disso, movimento do
    modelo não quer dizer nada.
    """
    sobra, parado, total, por_quadro, sem_julgar = [], [], 0, {}, []
    for k, par in pares.items():
        ok = par["ok"]
        pedidos = int(par["olhar"].sum())
        total += pedidos
        if not ok.any() or ok.sum() < MINIMO_NO_QUADRO * pedidos:
            sem_julgar.append(int(k))
            continue
        erro = np.linalg.norm(par["modelo"] - par["pixel"], axis=1)[ok]
        sobra.extend(erro)
        quieto = np.linalg.norm(par["pixel"], axis=1)[ok] < PARADO_PX
        parado.extend(np.linalg.norm(par["modelo"], axis=1)[ok][quieto])
        por_quadro[k] = float(np.median(erro))
    if not sobra:
        return None
    r = lambda v: round(float(v), 2)
    return {"pares_de_quadros": len(pares), "quadros_sem_julgar": sem_julgar, "pontos_conferidos": f"{len(sobra)} de {total}",
            "cobertura": r(len(sobra) / total), "escala_px": r(escala),
            "sobra_mediana_px": r(np.median(sobra)), "sobra_p95_px": r(np.percentile(sobra, 95)),
            "ruido_parado_mediana_px": r(np.median(parado)) if parado else None,
            "ruido_parado_p95_px": r(np.percentile(parado, 95)) if parado else None,
            "pontos_parados": len(parado),
            "quadros_para_olhar": [int(k) for k, v in por_quadro.items() if v > 0.05 * escala],
            "sobra_por_quadro_px": {int(k): r(v) for k, v in por_quadro.items()}}


def quietos(pares):
    """Quadros em que os pixels sob os pontos quase não andaram: o que o programa medir ali é ruído."""
    fora = []
    for k, par in pares.items():
        ok = par["ok"]
        if ok.sum() >= max(8, MINIMO_NO_QUADRO * par["olhar"].sum()):
            if np.median(np.linalg.norm(par["pixel"][ok], axis=1)) < PARADO_PX:
                fora.append(k)
    return fora


def piso(pares, valores):
    """Mediana e p95 de uma medida (`valores` = {quadro: número}) nos quadros parados, ou None com menos de 10."""
    v = [valores[k] for k in quietos(pares) if k in valores]
    if len(v) < 10:
        return None
    return {"quadros": len(v), "mediana": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)}


def linha(nome, r):
    if not r:
        return f"  VIA {nome}: nenhum ponto pôde ser conferido pelos pixels"
    ruido = r["ruido_parado_p95_px"]
    return (f"  VIA {nome}: {r['cobertura']:.0%} dos pontos conferidos; sobra mediana {r['sobra_mediana_px']} px"
            + (f"; parado, o ponto treme até {ruido} px (p95)" if ruido is not None else "; sem trecho parado")
            + f"; {len(r['quadros_para_olhar'])} quadros para olhar, {len(r['quadros_sem_julgar'])} sem julgar")
