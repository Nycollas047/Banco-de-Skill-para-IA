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
PE = ((0, 20), (8, 0), (35, 0), (50, -25), (61, -62), (73, -40), (86, 0), (96, 20))     # sola contra o chão: > 0 ponta para cima
PASSOS_MIN, PASSO_M = 113.0, 0.73         # cadência e passo que as curvas acima representam
RAZAO = PASSO_M / PASSOS_MIN              # metros por (passo/min): quase constante na mesma pessoa andando à vontade
PERNA_M = 0.84                             # quadril ao tornozelo em quem tem 1,70 m
TRONCO_M, LENTE = 0.49, 0.72              # ombro ao quadril em quem tem 1,70 m; distância focal ÷ lado maior do vídeo (26 mm equivalentes)
PERIODO = (0.8, 2.2)                      # s de uma passada (dois passos)
DIREITA, ESQUERDA = [26, 28, 30, 32], [25, 27, 29, 31]        # do joelho para baixo
VOLTAS, EXPLICA = 1.15, 0.7               # o trecho precisa de pouco mais de uma passada, e o ritmo explicar 70% do sinal


def curva(tabela, fase):
    """Graus na `fase` (em voltas; qualquer número)."""
    t, y = np.array(tabela, float).T
    return cl._hermite(t / 100, y[:, None], np.atleast_1d(fase) % 1.0, 1.0)[:, 0]


def na_frente(px):
    """(F,): quanto o pé direito está à frente do esquerdo na imagem, em troncos; e de que lado a câmera vê."""
    tronco = np.linalg.norm(px[:, [11, 12]].mean(1) - px[:, [23, 24]].mean(1), axis=1).clip(1)
    virado = float(np.median((px[:, 11, 0] - px[:, 12, 0]) / tronco))         # > 0: de frente para a câmera
    lado = (px[:, 28, 0] - px[:, 27, 0]) / tronco
    abre = float(np.subtract(*np.percentile(lado, (95, 5))))                   # quanto os pés se afastam para os lados da tela
    if abs(virado) > 0.35 and abre < 0.8:
        # quem chega perto tem a diferença crescendo duas vezes: pelo tamanho e por ver o chão mais de cima
        pe = px[:, 28, 1] - px[:, 27, 1]                                   # só o tornozelo: a ponta do pé sobe e desce por conta própria
        return np.sign(virado) * pe / tronco * (np.median(tronco) / tronco), "de frente" if virado > 0 else "de costas"
    rumo = np.sign(np.median(px[:, 0, 0] - px[:, [7, 8], 0].mean(1)))
    return rumo * lado, "de lado" if abs(virado) <= 0.35 else "na diagonal"


CAMERA_M = 1.3                             # altura da câmera suposta, quando a vista é de frente ou de costas


def pe_sozinho(quadril, joelho):
    """Inclinação da sola quando ninguém mexe no tornozelo: a mesma regra de corpo3d.tornozelo."""
    canela = np.asarray(quadril) - joelho
    return canela - np.clip(canela, -20.0, 45.0)


def _modelo(fase, vista="de lado", camera=0.35):
    """O mesmo sinal, calculado nas curvas: para saber em que ponto do ciclo ele tem o pico.

    De frente e de costas o pé que se levanta também sobe na imagem; sem contar isso, a perna sai adiantada ou atrasada. `camera` = altura ÷ distância dela: quanto "um palmo à frente" desce na imagem."""
    def pe(f):
        h, j = np.radians(curva(QUADRIL, f)), np.radians(curva(JOELHO, f))
        frente, alto = np.sin(h) + np.sin(h - j), -np.cos(h) - np.cos(h - j)
        return frente if vista in ("de lado", "na diagonal") else camera * frente + (-alto if vista == "de frente" else alto)
    return pe(fase) - pe(fase + 0.5)


def destrocar(px, fps):
    """(px com as pernas no lugar, quadros trocados (F,) bool) de quem anda: no escuro ou com roupa larga o modelo troca a esquerda pela direita.

    Primeiro o ritmo que melhor explica a MAIORIA dos quadros (os trocados pesam pouco); depois cada quadro que só cabe nele com as pernas
    trocadas é destrocado. Sem ritmo claro, ou se mais de 35% precisariam de troca, devolve tudo como veio."""
    px = np.asarray(px, float)
    s, _ = na_frente(px)
    t, melhor, nada = np.arange(len(s)) / fps, None, (px, np.zeros(len(s), bool))
    ondas = lambda T: np.column_stack([np.ones_like(t)] + [g(2 * np.pi * n * t / T) for n in (1, 3) for g in (np.cos, np.sin)])
    periodos = [T for T in np.arange(PERIODO[0], PERIODO[1], 0.02) if t[-1] >= VOLTAS * T]
    if not periodos:
        return nada
    simples = [float(((A @ np.linalg.lstsq(A, s, rcond=None)[0] - s) ** 2).sum()) for A in map(ondas, periodos)]
    if min(simples) < (1 - EXPLICA) * ((s - s.mean()) ** 2).sum():           # o ritmo já aparece sem mexer em nada: trocar pernas não pode achar outro
        certo = periodos[int(np.argmin(simples))]
        periodos = [T for T in periodos if abs(T / certo - 1) < 0.1]
    for T in periodos:
        A, peso = ondas(T), np.ones(len(s))
        for _ in range(15):                                                  # soma das distâncias, não dos quadrados: a minoria não arrasta
            x = np.linalg.lstsq(A * peso[:, None], s * peso, rcond=None)[0]
            r = np.abs(A @ x - s)
            peso = 1 / np.sqrt(np.maximum(r, 0.03))
        if melhor is None or r.sum() < melhor[0]:
            melhor = (r.sum(), A @ x)
    onda = melhor[1]
    troca = (np.abs(s + onda) < 0.5 * np.abs(s - onda)) & (np.abs(onda) > 0.25 * np.abs(onda).max())      # trocar as pernas inverte o sinal
    novo = np.where(troca, -s, s)
    explica = 1 - ((novo - onda) ** 2).sum() / max(float(((novo - novo.mean()) ** 2).sum()), 1e-9)
    if not troca.any() or troca.mean() > 0.35 or explica < 0.8 or np.ptp(onda) < 0.3:
        return nada
    certo = px.copy()
    certo[np.ix_(troca, DIREITA + ESQUERDA)] = px[np.ix_(troca, ESQUERDA + DIREITA)]
    return certo, troca


def achar(px, fps, tamanho=None):
    """{"periodo_s", "fase0", "explica", "vista"} do andar, ou SystemExit dizendo por que não dá."""
    px, trocado = destrocar(px, fps)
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
    return {"periodo_s": round(float(T), 3), "fase0": round(float((np.angle(meio) - pico_modelo) / (2 * np.pi) % 1), 3), "explica": round(explica, 2), "vista": vista, "trocadas": round(float(trocado.mean()), 2),
            "avanco_m_s": avanco(px, fps, tamanho, vista) if tamanho is not None else None}


def avanco(px, fps, tamanho, vista):
    """m/s de quem anda, com a CÂMERA PARADA, ou None: de lado, pelo caminho na imagem; de frente, pelo corpo que cresce ou encolhe.

    Régua: o tronco (TRONCO_M, pessoa de 1,70 m). De frente a conta depende da lente, suposta em LENTE (câmera principal de celular)."""
    if vista == "na diagonal":                                                # o caminho é metade para o lado, metade para o fundo: não dá régua
        return None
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


def medir_andar(px, fps, tamanho, longe=False):
    """Quadril e joelho de UMA pessoa, lidos de um vídeo de lado: {"quadril": [(%, graus)], "joelho": ..., "passo_m", ...}.

    Lê a perna do lado da câmera; `longe` lê a outra, que some quando as duas se cruzam e serve de conferência. Substitui as curvas
    médias em `aplicar`."""
    px, _ = destrocar(px, fps)
    m = achar(px, fps, tamanho)
    if m["vista"] != "de lado":
        raise SystemExit(f"andar: a pessoa está {m['vista']}. Para medir as pernas ela tem de cruzar a tela de lado.")
    rumo = np.sign(np.median(px[:, 0, 0] - px[:, [7, 8], 0].mean(1)))
    perto, i = ("d", 1) if rumo > 0 else ("e", 0)                            # quem vai para a direita da tela mostra o lado direito
    if longe:
        perto, i = {"d": "e", "e": "d"}[perto], 1 - i
    graus = lambda a, b: np.degrees(np.arctan2(rumo * (px[:, b + i, 0] - px[:, a + i, 0]), px[:, b + i, 1] - px[:, a + i, 1]))
    coxa, canela = graus(23, 25), graus(25, 27)
    fase = (m["fase0"] + np.arange(len(px)) / fps / m["periodo_s"] + (0 if perto == "d" else 0.5)) % 1
    f, sai, ruido = np.arange(0, 1, 0.05), {}, {}
    ondas = lambda x, n: np.column_stack([np.ones_like(x)] + [g(2 * np.pi * k * x) for k in range(1, n + 1) for g in (np.cos, np.sin)])
    # a sola vai do calcanhar à ponta; o zero é ela mesma no meio do apoio, quando está toda no chão
    sola = np.degrees(np.arctan2(px[:, 29 + i, 1] - px[:, 31 + i, 1], rumo * (px[:, 31 + i, 0] - px[:, 29 + i, 0])))
    plano = (fase > 0.12) & (fase < 0.35)
    sola = sola - np.median(sola[plano]) if plano.sum() >= 3 else None
    for nome, y in (("quadril", coxa), ("joelho", coxa - canela), *((("pe", sola),) if sola is not None else ())):
        A, peso = ondas(fase, 5), np.ones(len(y))
        for _ in range(6):                                                   # quadro em que o ponto pulou perde peso
            x = np.linalg.solve(A.T @ (peso[:, None] * A) + 1e-3 * len(y) * np.diag([0] + [k ** 2 / 100 for k in range(1, 6) for _ in "cs"]), A.T @ (peso * y))
            s = np.abs(A @ x - y)
            peso = np.minimum(1, 2 * max(np.median(s), 0.5) / np.maximum(s, 1e-6))
        sai[nome] = [[int(round(100 * a)), round(float(b), 1)] for a, b in zip(f, ondas(f, 5) @ x)]
        ruido[nome] = round(float(np.median(s)), 1)
    return {"formato": "via-andar/1", **sai, "passo_m": round(passo(m)[0], 2), "origem_do_passo": passo(m)[1], "perna_vista": {"d": "direita", "e": "esquerda"}[perto],
            "voltas": round(len(px) / fps / m["periodo_s"], 1), "periodo_s": m["periodo_s"], "espalhamento_graus": ruido}


def de_lado(px, fps):
    """Pernas de quem foi filmado de lado fazendo QUALQUER coisa (pular, agachar, dar um passo e parar), quadro a quadro.

    {(junta, ângulo): (F,)} e avisos. O que se vê de lado é medido; abrir e girar a coxa, não. `quadril.sobe` é a altura do pé mais baixo
    sobre o chão, com a câmera parada e o chão plano."""
    px = np.asarray(px, float)
    _, vista = na_frente(px)
    if vista != "de lado":
        raise SystemExit(f"de lado: a pessoa está {vista}; este modo só mede quem foi filmado de perfil.")
    rumo = np.sign(np.median(px[:, 0, 0] - px[:, [7, 8], 0].mean(1)))
    liso = lambda y, hz: cl.alisar(y, np.ones(len(y)), hz, fps)
    sai, baixo = {}, []
    coxa_px = np.median([np.linalg.norm(px[:, 23 + i] - px[:, 25 + i], axis=1) + np.linalg.norm(px[:, 25 + i] - px[:, 27 + i], axis=1) for i in (0, 1)])
    for l, i in (("e", 0), ("d", 1)):
        g = lambda a, b: np.degrees(np.unwrap(np.arctan2(rumo * (px[:, b + i, 0] - px[:, a + i, 0]), px[:, b + i, 1] - px[:, a + i, 1])))
        coxa, canela = liso(g(23, 25), 5.0), liso(g(25, 27), 5.0)
        sola = np.degrees(np.arctan2(px[:, 29 + i, 1] - px[:, 31 + i, 1], rumo * (px[:, 31 + i, 0] - px[:, 29 + i, 0])))
        baixo.append(px[:, [29 + i, 31 + i], 1].max(1))
        joelho = np.clip(coxa - canela, 0, 145)
        sai[f"perna_{l}", "frente"], sai[f"joelho_{l}", "dobra"] = coxa, joelho
        sai[f"pe_{l}", "ponta"] = (sola, coxa, joelho)
    baixo = np.max(baixo, 0)
    chao = float(np.percentile(baixo, 75))                                     # quase sempre há um pé no chão
    alto_bruto = (chao - liso(baixo, 8.0)) / coxa_px
    alto = np.clip(alto_bruto, 0, None)
    alto = np.where(alto > 0.05, alto, 0.0)                                      # abaixo disto é o tremor do ponto
    massa, px_m = centro_de_massa(px)[:, 1], coxa_px / PERNA_M
    voos = []
    for k in _trechos(alto > 0):
        cai = 2 * np.sqrt(2 * alto[k].max() * PERNA_M / 9.81)
        w = no_ar(massa, k, fps, px_m)
        if w is not None:                                                     # a gravidade diz onde o voo começa e acaba; o ponto do pé, não
            novo = np.zeros(len(alto))
            novo[w] = np.clip(alto_bruto[w] - np.interp(w, (w[0], w[-1]), alto_bruto[w[[0, -1]]]), 0, None)
            alto[k[0]:k[-1] + 1] = 0.0
            alto[w] = novo[w]
            voos.append((w, True))
        elif len(k) / fps < 0.1 or len(k) / fps > 1.8 * cai:                   # curto demais, ou pé baixo por tempo demais: não é voo
            alto[k] = 0.0
        else:
            voos.append((k, False))
    for l in "de":
        sola, coxa, joelho = sai[f"pe_{l}", "ponta"]
        apoiado = baixo > chao - 0.03 * coxa_px
        sai[f"pe_{l}", "ponta"] = np.clip(liso(sola - np.median(sola[apoiado] if apoiado.sum() > 5 else sola), 6.0) - pe_sozinho(coxa, joelho), -80, 45)
    sai["quadril", "sobe"] = np.clip(alto, 0, 2)
    x = liso(rumo * px[:, [23, 24], 0].mean(1), 5.0) / coxa_px                  # câmera parada: o quadril anda de verdade na imagem
    x = x - np.median(x)
    anda = np.abs(x).max() > 1.4
    sai["quadril", "frente"] = np.zeros(len(x)) if anda else x
    return sai, ["pernas medidas de lado, quadro a quadro; abrir e girar a coxa não aparecem de lado",
                 *(["a pessoa atravessa a tela: o boneco fica no lugar"] if anda else []),
                 *(f"no ar por {len(k) / fps:.2f} s, pé a {alto[k].max() * PERNA_M:.2f} m: " + ("a queda do corpo é a da gravidade" if certo else
                   "a queda do corpo NÃO é a da gravidade (câmera lenta, vídeo gerado por IA, ou o corpo mal visto)") for k, certo in voos)]


def centro_de_massa(px):
    """(F, 2) na imagem, pelas frações de massa de tabela (Winter) entre as juntas."""
    m = lambda a, b, u: px[:, a] * (1 - u) + px[:, b] * u
    ombros, quadris = m(11, 12, 0.5), m(23, 24, 0.5)
    return 0.081 * m(7, 8, 0.5) + 0.497 * (ombros + quadris) / 2 + sum(
        0.028 * m(11 + i, 13 + i, 0.44) + 0.022 * m(13 + i, 15 + i, 0.6) + 0.1 * m(23 + i, 25 + i, 0.43) + 0.0465 * m(25 + i, 27 + i, 0.43)
        + 0.0145 * m(29 + i, 31 + i, 0.5) for i in (0, 1))


def no_ar(y, k, fps, px_m, folga=0.25):
    """Quadros, dentro (e perto) de `k`, em que o centro de massa cai como cai tudo: parábola de 9,81 m/s². None = em nenhum pedaço.

    `y` cresce para baixo, em pixels. Fica o maior pedaço que passa; pelo menos 0,15 s."""
    borda = int(0.06 * fps)
    a0, b0, n = max(0, k[0] - borda), min(len(y) - 1, k[-1] + borda), max(5, int(0.15 * fps))
    for tamanho in range(b0 - a0 + 1, n - 1, -1):
        melhor = None
        for a in range(a0, b0 - tamanho + 2):
            t = np.arange(tamanho) / fps
            c = np.polyfit(t - t.mean(), y[a:a + tamanho], 2)
            sobra = float(np.std(y[a:a + tamanho] - np.polyval(c, t - t.mean())))
            if abs(2 * c[0] / (9.81 * px_m) - 1) < folga and sobra < 0.006 * px_m and (melhor is None or sobra < melhor[0]):
                melhor = (sobra, a)
        if melhor:
            return np.arange(melhor[1], melhor[1] + tamanho)
    return None


def _trechos(c):
    p = np.flatnonzero(np.diff(np.concatenate(([0], np.asarray(c, int), [0]))))
    return [np.arange(a, b) for a, b in zip(p[::2], p[1::2])]


def juntar_andar(medidas):
    """Várias medidas da mesma pessoa (outro lado, outra ida) → uma só, com quanto elas discordam.

    A fase de cada uma foi achada pelo pé da frente, então já estão alinhadas."""
    if len({m["formato"] for m in medidas}) != 1:
        raise SystemExit("andar: arquivos de formatos diferentes")
    sai = dict(medidas[0])
    for nome in ("quadril", "joelho", *(("pe",) if all("pe" in m for m in medidas) else ())):
        y = np.array([[v for _, v in m[nome]] for m in medidas])
        sai[nome] = [[p, round(float(v), 1)] for (p, _), v in zip(medidas[0][nome], y.mean(0))]
    sai["passo_m"] = round(float(np.mean([m["passo_m"] for m in medidas])), 2)
    sai["periodo_s"] = round(float(np.mean([m["periodo_s"] for m in medidas])), 3)
    sai["voltas"] = round(sum(m["voltas"] for m in medidas), 1)
    sai["perna_vista"] = " e ".join(dict.fromkeys(m["perna_vista"] for m in medidas))
    sai["discordam_graus"] = {n: round(float(np.mean([np.std([v for v in c]) for c in zip(*[[v for _, v in m[n]] for m in medidas])])), 1) for n in ("quadril", "joelho")}
    return sai


def aplicar(v, m, fps, andar=None):
    """Troca coxa e joelho pelas curvas de andar, no ritmo medido. Tudo o mais continua sendo o do vídeo. Devolve (curvas, avisos).

    `andar` = o que `medir_andar` leu da própria pessoa, no lugar das curvas médias; {"d": ..., "e": ...} = cada perna com a sua."""
    dela = {l: andar.get(l, andar) for l in "de"} if andar else None
    base = float(np.mean([a["passo_m"] for a in dela.values()])) if andar else PASSO_M
    v, fase = np.array(v, float), m["fase0"] + np.arange(len(v)) / fps / m["periodo_s"]
    metros, origem = passo(m)
    if andar and not m.get("avanco_m_s"):                                     # sem avanço medido, a própria pessoa diz o tamanho do passo nesse ritmo
        metros, origem = base * float(np.mean([a["periodo_s"] for a in dela.values()])) / m["periodo_s"], "o do vídeo de lado, neste ritmo"
    k = float(np.clip(metros / base, 0.45, 1.3))
    for l, f in (("d", fase), ("e", fase + 0.5)):
        quadril, joelho = (dela[l]["quadril"], dela[l]["joelho"]) if andar else (QUADRIL, JOELHO)
        meio = float(np.mean(curva(quadril, np.arange(100) / 100)))
        v[:, cl.COLUNA[f"perna_{l}", "frente"]] = meio * k + k * (curva(quadril, f) - meio)
        v[:, cl.COLUNA[f"joelho_{l}", "dobra"]] = np.maximum(curva(joelho, f), 0) * (0.5 + 0.5 * k)
        sola = dela[l].get("pe", PE) if andar else PE
        h, j = (v[:, cl.COLUNA[c]] for c in ((f"perna_{l}", "frente"), (f"joelho_{l}", "dobra")))
        v[:, cl.COLUNA[f"pe_{l}", "ponta"]] = np.clip((0.4 + 0.6 * k) * curva(sola, f) - pe_sozinho(h, j), *cl.LIMITES["pe"]["ponta"])
        for a in ("abre", "gira"):                                            # de frente isto se vê; fica o do vídeo, sem os extremos
            i = cl.COLUNA[f"perna_{l}", a]
            v[:, i] = np.clip(0.5 * (v[:, i] - np.median(v[:, i])), -4, 4) + np.clip(np.median(v[:, i]), -4, 8 if a == "abre" else 4)
    deste = bool(andar) and "d" in andar
    avisos = [f"pernas medidas neste vídeo, de lado ({m['periodo_s']:.2f} s por passada, passo de {metros:.2f} m): média das passadas; abrir e girar a "
              "coxa não aparecem de lado"] if deste else [f"pernas completadas por curvas de {'andar da própria pessoa, medidas de lado' if andar else 'andar comum'}, no ritmo do vídeo ({m['periodo_s']:.2f} s por passada, {m['vista']}), "
              f"passo de {metros:.2f} m ({origem}); "
              "quadril e joelho NÃO são medida deste vídeo"]
    i = cl.COLUNA["coluna", "inclina"]
    if abs(np.median(v[:, i])) > 10:
        avisos.append(f"tronco estava {np.median(v[:, i]):.0f}° inclinado (erro comum de câmera alta); trazido para 4°. Meça a câmera e use --inclinacao")
        v[:, i] += 4 - np.median(v[:, i])
    if m["vista"] == "de lado":                                                # de lado, girar o peito é profundidade: mais que isto é erro do 3D
        for j, teto in (("coluna", 8.0), ("cabeca", 15.0)):
            i = cl.COLUNA[j, "gira"]
            x = v[:, i] - np.median(v[:, i])
            if np.abs(x).max() > teto:
                v[:, i] = np.median(v[:, i]) * (j == "cabeca") + x * teto / np.abs(x).max()
                avisos.append(f"{j}: girava {np.abs(x).max():.0f}° para os lados, o que de lado não dá para ver; reduzido a {teto:.0f}°")
    return v, avisos


BALANCO, DOBRA_BRACO = (-3.0, 16.0), (18.0, 7.0)          # graus, meio e meia volta: ombro e cotovelo de quem anda à vontade (valores comuns)


def balancar(v, conf, m, fps):
    """Completa, no lugar, o braço de quem ANDA onde a imagem não o mostra. Devolve os avisos.

    Tapado pelo corpo (de lado): faz o do outro braço, meia passada depois. De frente ou de costas: o vaivém é profundidade, e a imagem não
    o mostra; entra o balanço comum, ao contrário da perna do mesmo lado. Braço erguido, dobrado ou parado junto ao corpo por outro motivo
    fica como o vídeo mostrou."""
    t, avisos = np.arange(len(v)) / fps, []
    col = lambda l: [cl.COLUNA[f"braco_{l}", a] for a in ("frente", "abre", "gira")] + [cl.COLUNA[f"cotovelo_{l}", "dobra"]]
    for l, o in ("de", "ed"):
        if conf.get(f"braco_{l}", 0) < 0.3 and conf.get(f"braco_{o}", 0) > 0.5:
            T = m["periodo_s"]
            onde = t + T / 2
            onde = np.where(onde > t[-1], onde - T * np.ceil((onde - t[-1]) / T), onde)
            for a, b in zip(col(l), col(o)):
                v[:, a] = np.interp(onde, t, v[:, b])
            avisos.append(f"braço {'direito' if l == 'd' else 'esquerdo'}: tapado pelo corpo; completado com o outro braço, meia passada depois")
    if m["vista"] in ("de frente", "de costas"):
        for l, meia in (("d", 0.0), ("e", 0.5)):
            c = col(l)
            if np.median(np.abs(v[:, c[1]])) > 30 or np.median(v[:, c[3]]) > 55 or np.percentile(np.abs(v[:, c[0]]), 90) > 50:
                continue
            onda = -np.cos(2 * np.pi * (m["fase0"] + t / m["periodo_s"] + meia))                 # perna à frente, braço atrás
            v[:, c[0]] = BALANCO[0] + BALANCO[1] * onda
            v[:, c[3]] = DOBRA_BRACO[0] + DOBRA_BRACO[1] * onda
            v[:, c[2]] = np.median(v[:, c[2]])
            avisos.append(f"braço {'direito' if l == 'd' else 'esquerdo'}: o vaivém não aparece {m['vista']}; completado com o balanço comum de quem anda")
    return avisos


def deste_video(px, fps, tamanho):
    """De lado não precisa completar nada: cada perna é lida do próprio vídeo."""
    perto, longe = (medir_andar(px, fps, tamanho, longe=x) for x in (False, True))
    return {("d" if a["perna_vista"] == "direita" else "e"): a for a in (perto, longe)}
