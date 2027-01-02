"""Estabilidade temporal do rastreio antes de resolver: pesos que não piscam e raios sem picos. EXPERIMENTAL.

O modelo de pontos oscila: a confiança de um punho fica 0,48 / 0,52 / 0,47 de um quadro para o outro e a
posição de um pé pula 20 px para voltar no quadro seguinte. Com o corte duro em 0,5 o punho entra e sai da
conta a cada quadro: o resolvedor o prende à imagem, solta e prende de novo, e a mão pula. Era uma das causas
dos saltos de rotação de 100° em um quadro nos braços, nas mãos e na cabeça do BVH.

Como as partes se encaixam:
    varios_pontos.npz ─► pesos_estaveis  (confiança vira peso 0–1 contínuo, sem entrar e sair)
                      ─► suavizar_serie  (Savitzky–Golay tira o tremor sem atrasar movimento de velocidade
                                           constante; buraco é preenchido em linha reta entre as vizinhas vistas)
                      ─► pos_processo.resolver (sem mudança nas regras)

As regras do resolvedor continuam as mesmas: isto só entrega a ele um sinal que não pisca. Nada aqui inventa
movimento: onde o modelo não vê, o peso é 0 e o resolvedor decide pelas regras dele.
"""
import numpy as np

LIMIAR_ZERO, LIMIAR_CHEIO = 0.25, 0.60    # confiança do modelo: abaixo da primeira peso 0, acima da segunda 1


# ---------------------------------------------------------------- séries de 1 dimensão

def _borda_repetida(x, meia):
    return np.concatenate([np.repeat(x[:1], meia, 0), x, np.repeat(x[-1:], meia, 0)], 0)


def _borda_linear(x, meia):
    """Extrapolada na direção dos dois primeiros (e dois últimos) valores: uma reta não entorta na borda."""
    saida = np.empty(len(x) + 2 * meia, float)
    saida[meia:meia + len(x)] = x
    saida[:meia] = x[0] + (x[1] - x[0]) * np.arange(-meia, 0)
    saida[meia + len(x):] = x[-1] + (x[-1] - x[-2]) * np.arange(1, meia + 1)
    return saida


def _janelas(x, janela, borda):
    """(F, janela): a janela de cada quadro, com as bordas do clipe completadas por `borda`."""
    pad = borda(x, janela // 2)
    return np.stack([pad[i:i + len(x)] for i in range(janela)], -1)


def _mediana(x, janela):
    """Mediana no tempo (eixo 0), bordas repetidas. `janela` ímpar; 1 ou menos não muda nada."""
    if janela <= 1 or len(x) < 3:
        return np.array(x, float, copy=True)
    return np.median(_janelas(np.asarray(x, float), janela, _borda_repetida), -1)


def _coeficientes(janela, ordem):
    """A primeira linha da pseudoinversa de Vandermonde: os pesos que dão o valor ajustado no centro da janela."""
    t = np.arange(janela, dtype=float) - (janela - 1) / 2
    return np.linalg.pinv(np.vander(t, ordem + 1, increasing=True))[0]


def _savitzky(x, janela, ordem):
    """Savitzky–Golay: polinômio de grau `ordem` ajustado na janela, valor no centro. Reta e parábola passam inteiras."""
    if janela <= 1 or len(x) < janela:
        return np.array(x, float, copy=True)
    return np.convolve(_borda_linear(x, janela // 2), _coeficientes(janela, ordem)[::-1], mode="valid")


# ---------------------------------------------------------------- clipe inteiro

def pesos_estaveis(visivel, dentro, janela=5):
    """(F, J) em 0–1. A confiança vira peso aos poucos (sem corte em 0,5) e uma mediana no tempo tira o piscar de
    um ou dois quadros. Junta fora do quadro continua fora: isso é geometria, não confiança do modelo."""
    visivel, dentro = np.asarray(visivel, float), np.asarray(dentro, bool)
    soft = np.clip((visivel - LIMIAR_ZERO) / (LIMIAR_CHEIO - LIMIAR_ZERO), 0.0, 1.0)
    soft = soft * (_mediana(dentro.astype(float), janela) >= 0.5)
    return _mediana(soft, janela) if soft.ndim == 1 else np.stack([_mediana(soft[:, j], janela) for j in range(soft.shape[1])], 1)


def suavizar_serie(serie, pesos, suavize=5, ordem=2):
    """(F, J, n) suavizada no tempo por junta com Savitzky–Golay (janela 5, grau 2): tira o tremor sem atrasar
    movimento de velocidade constante. Medido em senos a 30 quadros/s: ganho de 0,99 a 3 Hz e 0,91 a 5 Hz; tira 30 %
    do ruído branco; um salto isolado de um quadro fica pela metade (o resto é com a perda de Huber do resolvedor).
    Não há detector de picos: testado e rejeitado, porque confundia o pico de um movimento rápido de verdade com
    um salto do modelo. Onde a junta não é vista (peso 0) o valor é preenchido em linha reta entre as vizinhas
    vistas, para o filtro ter um sinal contínuo; o peso devolvido pelo chamador continua 0 ali, então o resolvedor
    não conta aquilo como imagem."""
    serie, pesos = np.asarray(serie, float), np.asarray(pesos, float)
    saida = np.empty_like(serie)
    F, J = serie.shape[:2]
    idx = np.arange(F)
    for j in range(J):
        visto = pesos[:, j] > 0
        for c in np.ndindex(serie.shape[2:]):
            x = serie[(slice(None), j, *c)].copy()
            if 2 <= visto.sum() < F:
                x[~visto] = np.interp(idx[~visto], idx[visto], x[visto])
            elif visto.sum() == 1:
                x[:] = x[visto][0]
            saida[(slice(None), j, *c)] = _savitzky(x, suavize, ordem)
    return saida


def inventado(pesos, minimo=3):
    """(F, J) True onde a junta ficou sem peso por `minimo` quadros seguidos ou mais: o que ali sair não é medido."""
    sem = np.asarray(pesos) <= 0
    saida = np.zeros_like(sem)
    for j in range(sem.shape[1]):
        ks = np.nonzero(sem[:, j])[0]
        if not len(ks):
            continue
        for trecho in np.split(ks, np.nonzero(np.diff(ks) > 1)[0] + 1):
            if len(trecho) >= minimo:
                saida[trecho, j] = True
    return saida
