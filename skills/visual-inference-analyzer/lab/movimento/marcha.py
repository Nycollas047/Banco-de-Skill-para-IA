"""Pernas de quem ANDA, quando o vídeo mostra o ritmo mas não a profundidade. EXPERIMENTAL.

    pontos na imagem ─► que pé está na frente, quadro a quadro ─► período e fase do passo        (medido)
    período + avanço na imagem ─► tamanho do passo ─► curvas de quadril e joelho de um adulto andando               (completado)
    curvas ─► pé apoiado preso ao chão (solido.prender_pes) ─► velocidade do ciclo                (calculado)

De frente ou de costas, a perna que avança quase não muda na imagem, e o modelo de pontos chuta a profundidade: a coxa fica presa de um
lado e o joelho não dobra. O que a imagem mostra bem é o pé da frente aparecer mais baixo que o de trás, e isso dá o ritmo.

Serve para andar comum. Não serve para mancar, arrastar, correr ou subir escada: as curvas são de andar normal e apagariam o que é próprio
desse jeito de andar. Curvas: valores médios de tabelas de análise de marcha (ver LICENCAS.md), não de uma pessoa.
"""
import numpy as np

import clipe as cl

# % do ciclo (0 = calcanhar toca o chão): graus. Quadril > 0 = coxa à frente
QUADRIL = ((0, 30), (10, 25), (30, 3), (50, -10), (60, 0), (70, 17), (85, 32))
JOELHO = ((0, 5), (15, 18), (40, 5), (50, 13), (60, 36), (72, 60), (87, 24), (96, 4))
PASSOS_MIN, PASSO_M = 113.0, 0.73         # cadência e passo que as curvas acima representam
RAZAO = PASSO_M / PASSOS_MIN              # metros por (passo/min): quase constante na mesma pessoa andando à vontade
TRONCO_M, LENTE = 0.49, 0.72              # ombro ao quadril em quem tem 1,70 m; distância focal ÷ lado maior do vídeo (26 mm equivalentes)
PERIODO = (0.8, 2.2)                      # s de uma passada (dois passos)
VOLTAS, EXPLICA = 1.15, 0.7               # o trecho precisa de pouco mais de uma passada, e o ritmo explicar 70% do sinal


def curva(tabela, fase):
    """Graus na `fase` (em voltas; qualquer número)."""
    t, y = np.array(tabela, float).T
    return cl._hermite(t / 100, y[:, None], np.atleast_1d(fase) % 1.0, 1.0)[:, 0]


def na_frente(px):
    """(F,): quanto o pé direito está à frente do esquerdo na imagem, em troncos; e de que lado a câmera vê."""
    tronco = np.linalg.norm(px[:, [11, 12]].mean(1) - px[:, [23, 24]].mean(1), axis=1).clip(1)
    virado = float(np.median((px[:, 11, 0] - px[:, 12, 0]) / tronco))         # > 0: de frente para a câmera
    if abs(virado) > 0.35:
        # quem chega perto tem a diferença crescendo duas vezes: pelo tamanho e por ver o chão mais de cima
        pe = px[:, 28, 1] - px[:, 27, 1]                                   # só o tornozelo: a ponta do pé sobe e desce por conta própria
        return np.sign(virado) * pe / tronco * (np.median(tronco) / tronco), "de frente" if virado > 0 else "de costas"
    rumo = np.sign(np.median(px[:, 0, 0] - px[:, [7, 8], 0].mean(1)))
    return rumo * (px[:, 28, 0] - px[:, 27, 0]) / tronco, "de lado"


CAMERA_M = 1.3                             # altura da câmera suposta, quando a vista é de frente ou de costas


def _modelo(fase, vista="de lado", camera=0.35):
    """O mesmo sinal, calculado nas curvas: para saber em que ponto do ciclo ele tem o pico.

    De frente e de costas o pé que se levanta também sobe na imagem; sem contar isso, a perna sai adiantada ou atrasada. `camera` = altura ÷ distância dela: quanto "um palmo à frente" desce na imagem."""
    def pe(f):
        h, j = np.radians(curva(QUADRIL, f)), np.radians(curva(JOELHO, f))
        frente, alto = np.sin(h) + np.sin(h - j), -np.cos(h) - np.cos(h - j)
        return frente if vista == "de lado" else camera * frente + (-alto if vista == "de frente" else alto)
    return pe(fase) - pe(fase + 0.5)


def achar(px, fps, tamanho=None):
    """{"periodo_s", "fase0", "explica", "vista"} do andar, ou SystemExit dizendo por que não dá."""
    px = np.asarray(px, float)
    s, vista = na_frente(px)
    t, melhor = np.arange(len(s)) / fps, None
    bom = np.isfinite(s)
    # os dois pés trocam de papel a cada meia volta, então só cabem a 1ª e a 3ª onda
    for T in np.arange(PERIODO[0], PERIODO[1], 0.01):
        if t[-1] < VOLTAS * T:
            break
        w = 2 * np.pi * t / T
        A = np.column_stack((np.ones_like(t), np.cos(w), np.sin(w), np.cos(3 * w), np.sin(3 * w)))[bom]
        x, *_ = np.linalg.lstsq(A, s[bom], rcond=None)
        sobra = float(((A @ x - s[bom]) ** 2).sum())
        if melhor is None or sobra < melhor[0]:
            melhor = (sobra, T, x)
    if melhor is None:
        raise SystemExit(f"marcha: o trecho tem {t[-1]:.1f} s; preciso de pelo menos uma passada inteira (1,5 a 2,5 s).")
    sobra, T, x = melhor
    explica = 1 - sobra / max(float(((s[bom] - s[bom].mean()) ** 2).sum()), 1e-9)
    onda = float(np.hypot(x[1], x[2]))
    if explica < EXPLICA or onda < 0.05:
        raise SystemExit(f"marcha: não achei ritmo de andar (explica {explica:.0%} do movimento dos pés). Ela só serve para alguém andando.")
    if T > PERIODO[1] - 0.03 or T < PERIODO[0] + 0.005:
        raise SystemExit("marcha: o ritmo achado está na beira do que é andar; escolha outro trecho.")
    f = np.arange(200) / 200
    tronco = np.median(np.linalg.norm(px[:, [11, 12]].mean(1) - px[:, [23, 24]].mean(1), axis=1))
    camera = float(np.clip(CAMERA_M * tronco / (LENTE * max(tamanho) * TRONCO_M), 0.2, 0.7)) if tamanho is not None else 0.35
    pico_modelo = np.angle((_modelo(f, vista, camera) * np.exp(-2j * np.pi * f)).sum())        # fase da primeira onda
    meio = x[1] - 1j * x[2]
    return {"periodo_s": round(float(T), 3), "fase0": round(float((np.angle(meio) - pico_modelo) / (2 * np.pi) % 1), 3), "explica": round(explica, 2), "vista": vista,
            "avanco_m_s": avanco(px, fps, tamanho, vista) if tamanho is not None else None}


def avanco(px, fps, tamanho, vista):
    """m/s de quem anda, com a CÂMERA PARADA, ou None: de lado, pelo caminho na imagem; de frente, pelo corpo que cresce ou encolhe.

    Régua: o tronco (TRONCO_M, pessoa de 1,70 m). De frente a conta depende da lente, suposta em LENTE (câmera principal de celular)."""
    px, t = np.asarray(px, float), np.arange(len(px)) / fps
    quadril, ombro = px[:, [23, 24]].mean(1), px[:, [11, 12]].mean(1)
    tronco = np.linalg.norm(ombro - quadril, axis=1).clip(1)
    onde = quadril[:, 0] / np.median(tronco) * TRONCO_M if vista == "de lado" else LENTE * max(tamanho) * TRONCO_M / tronco
    r = np.corrcoef(t, onde)[0, 1]
    v = abs(float(np.polyfit(t, onde, 1)[0]))
    return round(v, 2) if r * r > 0.95 and 0.25 < v < 2.5 else None


def passo(m):
    """(metros por passo, de onde veio). Sem avanço medido, vale a razão comum entre passo e cadência."""
    if m.get("avanco_m_s"):
        return m["avanco_m_s"] * m["periodo_s"] / 2, "avanço visto na imagem"
    return RAZAO * 120 / m["periodo_s"], "suposto pela cadência"


def aplicar(v, m, fps):
    """Troca coxa e joelho pelas curvas de andar, no ritmo medido. Tudo o mais continua sendo o do vídeo. Devolve (curvas, avisos)."""
    v, fase = np.array(v, float), m["fase0"] + np.arange(len(v)) / fps / m["periodo_s"]
    metros, origem = passo(m)
    k = float(np.clip(metros / PASSO_M, 0.45, 1.3))
    meio = float(np.mean(curva(QUADRIL, np.arange(100) / 100)))
    for l, f in (("d", fase), ("e", fase + 0.5)):
        v[:, cl.COLUNA[f"perna_{l}", "frente"]] = meio * k + k * (curva(QUADRIL, f) - meio)
        v[:, cl.COLUNA[f"joelho_{l}", "dobra"]] = curva(JOELHO, f) * (0.5 + 0.5 * k)
        for a in ("abre", "gira"):                                            # de frente isto se vê; fica o do vídeo, sem os extremos
            i = cl.COLUNA[f"perna_{l}", a]
            v[:, i] = np.clip(0.5 * (v[:, i] - np.median(v[:, i])), -4, 4) + np.clip(np.median(v[:, i]), -4, 8 if a == "abre" else 4)
    avisos = [f"pernas completadas por curvas de andar comum, no ritmo do vídeo ({m['periodo_s']:.2f} s por passada, {m['vista']}), "
              f"passo de {metros:.2f} m ({origem}); "
              "quadril e joelho NÃO são medida"]
    i = cl.COLUNA["coluna", "inclina"]
    if abs(np.median(v[:, i])) > 10:
        avisos.append(f"tronco estava {np.median(v[:, i]):.0f}° inclinado (erro comum de câmera alta); trazido para 4°. Meça a câmera e use --inclinacao")
        v[:, i] += 4 - np.median(v[:, i])
    return v, avisos
