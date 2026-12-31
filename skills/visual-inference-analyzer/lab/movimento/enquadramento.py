"""Enquadramento: o que fazer quando o corpo não cabe no quadro (close e meio corpo).

O erro que isto corrige: a caixa de um close só tem cabeça e ombros, e o modelo de pontos, recebendo essa caixa,
encaixava um corpo inteiro pequeno em cima do rosto.
"""
import numpy as np

ALTOS = (0, 7, 8, 11, 12)          # nariz, orelhas e ombros
PLANOS = ("close", "meio corpo", "corpo inteiro", "longe")


def cortada_embaixo(caixa, altura_quadro):
    """A caixa encosta na borda de baixo: o corpo continua fora do quadro."""
    return bool(caixa[3] >= 0.985 * altura_quadro)


def aceita_cortada(r, caixa, largura, altura_quadro):
    """O esqueleto serve para uma caixa cortada embaixo?

    Exige cabeça e ombros vistos dentro da caixa e que o corpo estimado chegue até perto do fim dela. Um
    esqueleto que termina no meio da caixa não explica o que está abaixo: é o boneco pequeno sobre o rosto.
    """
    if r["presenca"] < 0.5:
        return False
    x0, y0, x1, y1 = caixa
    fx, fy = 0.15 * (x1 - x0), 0.15 * (y1 - y0)
    p = r["pontos"]
    bons = sum(1 for i in ALTOS
               if r["visivel"][i] >= 0.5 and 0 <= p[i, 0] < largura and 0 <= p[i, 1] < altura_quadro
               and x0 - fx <= p[i, 0] <= x1 + fx and y0 - fy <= p[i, 1] <= y1 + fy)
    return bool(bons >= 3 and p[:33, 1].max() >= y1 - 0.2 * (y1 - y0))


def pelo_rosto(modelo, imagem, caixa, candidatos):
    """Entre os candidatos do detector de rosto e tronco, o primeiro cujo esqueleto serve para a caixa.

    O detector calcula o recorte do corpo inteiro mesmo que ele passe da borda do quadro. Devolve None se nenhum
    servir (de costas, rosto escondido).
    """
    for c in sorted(candidatos, key=lambda c: -c["nota"]):
        r = modelo.rodar(imagem, c["centro"], c["lado"], c["angulo"])
        if r["presenca"] >= 0.5:
            r = modelo.rodar(imagem, *modelo.proxima_regiao(r))
        if aceita_cortada(r, caixa, imagem.width, imagem.height):
            return r
    return None


def altura_vista(visto, pontos):
    """Altura, em pixels, só dos pontos que aparecem."""
    y = np.asarray(pontos)[:33, 1][visto[:33]]
    return float(np.ptp(y)) if len(y) else 0.0


def plano(visto, altura, altura_estimado):
    """Que parte do corpo aparece: joelhos, só até o quadril, ou só até o peito."""
    if visto[[25, 26]].any():
        return "longe" if altura < altura_estimado else "corpo inteiro"
    return "meio corpo" if visto[[23, 24]].any() else "close"
