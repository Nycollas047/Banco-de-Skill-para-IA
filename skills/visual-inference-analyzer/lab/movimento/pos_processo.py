"""Limpeza do movimento depois do rastreio: resolve o clipe inteiro de uma vez. EXPERIMENTAL.

Como as partes se encaixam:
    varios.py (rastreio, grade, contatos) ─► varios_pontos.npz + varios_dados.json   (dado bruto, não muda)
        └─► pos_processo.resolver: um corpo por quadro, em metros no piso, que ao mesmo tempo
              · cai no mesmo lugar da imagem (o raio de cada ponto visto)
              · tem ossos do mesmo tamanho em todos os quadros, iguais dos dois lados
              · mantém no piso, sem escorregar, o pé marcado como apoiado
              · só dobra o joelho para a frente
              · não dá saltos de um quadro para o outro
        └─► vídeo antes × depois, números e BVH para o jogo

O resultado é ESTIMATIVA, não medida: onde a câmera não enxerga (profundidade), quem decide são as regras acima.
Movimento que as contrarie (escorregar de propósito, cair, sentar de costas para a câmera) sai errado.
Só vale para câmera parada (ou com leve tremor de mão), com grade de piso.
"""
import numpy as np

# os 33 pontos do BlazePose usados; o último é a cabeça (meio das orelhas)
PONTOS = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
J = len(PONTOS) + 1
CABECA = J - 1
I = {p: i for i, p in enumerate(PONTOS)}
OMBRO_E, OMBRO_D, QUADRIL_E, QUADRIL_D = I[11], I[12], I[23], I[24]
LADOS = {"E": dict(quadril=I[23], joelho=I[25], tornozelo=I[27], calcanhar=I[29], ponta=I[31]),
         "D": dict(quadril=I[24], joelho=I[26], tornozelo=I[28], calcanhar=I[30], ponta=I[32])}
# ossos em pares esquerda/direita (um comprimento só para os dois)
PARES = {"coxa": ((I[23], I[25]), (I[24], I[26])), "canela": ((I[25], I[27]), (I[26], I[28])),
         "braco": ((I[11], I[13]), (I[12], I[14])), "antebraco": ((I[13], I[15]), (I[14], I[16])),
         "tornozelo_calcanhar": ((I[27], I[29]), (I[28], I[30])), "tornozelo_ponta": ((I[27], I[31]), (I[28], I[32])),
         "pe": ((I[29], I[31]), (I[30], I[32])), "flanco": ((I[11], I[23]), (I[12], I[24]))}
SOLTOS = {"ombros": (I[11], I[12]), "quadris": (I[23], I[24]), "pescoco_e": (I[11], CABECA),
          "pescoco_d": (I[12], CABECA)}

# desvios aceitos, em metros (menor = regra mais forte)
S_IMAGEM, S_OSSO, S_PISO, S_ESCORREGA, S_JOELHO, S_PESCOCO = 0.015, 0.008, 0.01, 0.008, 0.015, 0.04
S_FUNDO, S_FUNDO_JOELHO, S_TRONCO_Z, S_SUAVE = 0.12, 0.25, 0.15, 0.015
SOLA = 0.02          # altura do ponto do pé apoiado (calcanhar ou ponta) acima do piso
# pé baixo não fica longe do quadril: na marcha o tornozelo fica a até ~0,35 m do quadril no plano do piso. De
# frente, a câmera não vê essa distância e o resolvedor esticava a perna empurrando o tornozelo para trás. Pé alto
# (chute, degrau alto) pode: o limite cresce 2 m por metro de altura acima de 0,25 m.
PE_BAIXO, PE_BAIXO_ALTO, PE_BAIXO_S = 0.40, 0.25, 0.05
S_CEGA = 0.02          # perna não vista: quanto pode passar do que a perna vista fez (joelho, altura do pé)


def dos_33(v):
    """(F, 33, n) → (F, J, n): os pontos usados e a cabeça."""
    v = np.asarray(v, float)
    return np.concatenate((v[:, PONTOS], v[:, [7, 8]].mean(1, keepdims=True)), axis=1)


def inicial(raios, fundo_rel, z, h):
    """O corpo como o laboratório o monta sem limpeza: cada ponto no seu raio, à distância do tronco mais a
    profundidade estimada pelo modelo."""
    longe = np.maximum(z[:, None] + fundo_rel, 0.3)
    return np.stack((raios[..., 0] * longe, h + (raios[..., 1] - h) * longe, longe), -1)


MINIMO_PARADO = 15       # quadros em pé e parado para os ossos saírem deles


def parados(raios, z, apoio, janela=5):
    """Quadros em que a pessoa está parada com os dois pés apoiados: a pose de calibração."""
    meio = raios[:, [QUADRIL_E, QUADRIL_D]].mean(1)
    saida = np.zeros(len(z), bool)
    for k in range(janela, len(z) - janela):
        w = slice(k - janela, k + janela + 1)
        longe = np.median(z[w])
        saida[k] = apoio[w].all() and np.ptp(meio[w], axis=0).max() * longe < 0.04 and np.ptp(z[w]) < 0.15
    return saida


def comprimentos(raios, vistos, z, apoio):
    """({osso: metros}, quadros de calibração usados). Sai só da imagem: cada ponta do osso no seu raio, as duas à
    distância do tronco, sem a profundidade do modelo. Com a pessoa parada em pé, os ossos estão de frente para a
    câmera e vale a mediana; sem isso, o percentil 75 do clipe todo (erra mais, e o relatório avisa)."""
    calibra = parados(raios, z, apoio)
    if calibra.sum() < MINIMO_PARADO:
        calibra = np.zeros(len(z), bool)
    quadros, q = (calibra, 50) if calibra.any() else (np.ones(len(z), bool), 75)
    saida = {}
    todos = {**PARES, **{n: (par,) for n, par in SOLTOS.items()}}
    for nome, par in todos.items():
        medidas = []
        for a, b in par:
            ok = quadros & (vistos[:, a] > 0) & (vistos[:, b] > 0)
            if ok.sum() < 10:
                ok = (vistos[:, a] > 0) & (vistos[:, b] > 0)
            if ok.sum() < 10:
                ok = np.ones(len(z), bool)
            medidas.append(np.percentile(np.linalg.norm(raios[ok, a] - raios[ok, b], axis=1) * z[ok], q))
        saida[nome] = float(np.mean(medidas))
    # coxa e canela têm quase o mesmo tamanho numa pessoa (0,245 e 0,246 da altura, Drillis e Contini): a imagem
    # dá a perna inteira melhor do que a divisão, que a posição do joelho em profundidade distorce
    saida["coxa"] = saida["canela"] = (saida["coxa"] + saida["canela"]) / 2
    return saida, int(calibra.sum())


PERNAS_IGUAIS = 0.03     # metros: diferença entre as pernas plantadas que pode ser só erro do ponto do quadril


def pernas_plantadas(raios, vistos, h, z, apoio):
    """(F, 2) metros do quadril ao tornozelo de cada lado, só com o pé plantado e visto; NaN no resto.

    O pé plantado está no piso, então o raio dele dá a distância sem usar a profundidade do modelo."""
    saida = np.full((len(z), 2), np.nan)
    for coluna, l in enumerate(LADOS.values()):
        sola = raios[:, [l["calcanhar"], l["ponta"]], 1].mean(1)
        ok = apoio[:, coluna] & (vistos[:, [l["quadril"], l["tornozelo"], l["calcanhar"], l["ponta"]]] > 0).all(1) \
            & (sola < h - 0.05)
        pe_z = np.where(ok, (SOLA - h) / np.where(ok, sola - h, -1.0), np.nan)
        q, t = raios[:, l["quadril"]], raios[:, l["tornozelo"]]
        d = np.stack((q[:, 0] * z - t[:, 0] * pe_z, (q[:, 1] - h) * z - (t[:, 1] - h) * pe_z, z - pe_z), 1)
        saida[:, coluna] = np.linalg.norm(d, axis=1)
    return saida


def igualar_quadris(raios, vistos, h, z, apoio):
    """(raios, metros corrigidos ou None). Tira do ponto do quadril a diferença constante entre as pernas plantadas.

    Com a perna quase reta, 1,5 cm a menos vira 25° de joelho: um pixel de erro num dos quadris entortava um joelho
    o clipe inteiro. Até PERNAS_IGUAIS a imagem não separa isso de um mancar de verdade, e a escolha é pelas pernas
    iguais; acima disso nada muda."""
    d = pernas_plantadas(raios, vistos, h, z, apoio)
    if (np.isfinite(d).sum(0) < 20).any():
        return raios, None
    dif = float(np.nanmedian(d[:, 0]) - np.nanmedian(d[:, 1]))
    if abs(dif) > PERNAS_IGUAIS:
        return raios, None
    raios = np.array(raios, float)
    raios[:, QUADRIL_E, 1] -= dif / 2 / z
    raios[:, QUADRIL_D, 1] += dif / 2 / z
    return raios, dif


JOELHOS_IGUAIS = 0.05    # metros: diferença de altura entre os pontos dos dois joelhos que se trata como erro


def igualar_joelhos(raios, vistos, h, z, apoio):
    """(raios, metros corrigidos ou None). Tira a diferença CONSTANTE de posição dos dois joelhos ao longo da perna.

    Um joelho marcado 3 cm mais baixo do que o outro (calça larga) encurta a canela daquele lado na imagem, e o
    resolvedor a deitava em profundidade para compensar. Só a diferença entre os lados sai, na mediana dos quadros
    com o pé plantado. Pôr cada joelho no meio da perna foi testado e rejeitado: piorava o andar sintético, porque
    a perspectiva e a passada já o tiram do meio. Quem manca com um joelho sempre dobrado sai igualado por engano."""
    d = pernas_plantadas(raios, vistos, h, z, apoio)
    raios, onde, perna = np.array(raios, float), [], []
    for coluna, l in enumerate(LADOS.values()):
        ok = np.isfinite(d[:, coluna]) & (vistos[:, l["joelho"]] > 0)
        if ok.sum() < 20:
            return raios, None
        q, j, t = (raios[:, l[p]] for p in ("quadril", "joelho", "tornozelo"))
        perna.append(t - q)
        onde.append(float(np.median((((j - q) * (t - q)).sum(1) / np.maximum(((t - q) ** 2).sum(1), 1e-9))[ok])))
    dif = onde[0] - onde[1]
    metros = dif * float(np.nanmedian(d))
    if abs(metros) > JOELHOS_IGUAIS:
        return raios, None
    for l, v, sinal in zip(LADOS.values(), perna, (-0.5, 0.5)):
        raios[:, l["joelho"]] += sinal * dif * v
    return raios, metros


def trechos_apoiados(apoio, P):
    """[(quadros, índice do ponto que fica preso no piso)] para cada trecho seguido de um pé apoiado."""
    saida = []
    for coluna, lado in enumerate("ED"):
        ks = np.nonzero(apoio[:, coluna])[0]
        if not len(ks):
            continue
        for trecho in np.split(ks, np.nonzero(np.diff(ks) > 1)[0] + 1):
            ponta, calcanhar = LADOS[lado]["ponta"], LADOS[lado]["calcanhar"]
            mais_baixo = P[trecho, ponta, 1] < P[trecho, calcanhar, 1]
            saida.append((trecho, ponta if mais_baixo.mean() >= 0.5 else calcanhar))
    return saida


def frente_do_corpo(P):
    """(F, 3) unitário: para onde o corpo está virado, no plano do piso, a partir dos quadris."""
    lado = P[:, QUADRIL_E] - P[:, QUADRIL_D]
    f = np.cross([0.0, 1.0, 0.0], lado)
    f[:, 1] = 0
    return f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)


def _termos(raios, vistos, h, fundo_rel, z, apoio, L, P0, pe_baixo=True):
    """[(índices (N, K), função x (N, K) → resíduo (N,), limite de Huber ou None)]."""
    F = len(raios)
    idx = lambda k, j, c: np.asarray(k) * J * 3 + np.asarray(j) * 3 + c
    termos = []

    def junta(indices, funcao, huber=None):
        if len(indices):
            termos.append((np.asarray(indices), funcao, huber))

    # imagem: distância do ponto ao raio que o viu, na profundidade em que ele está
    k, j = np.nonzero(vistos > 0)
    peso = vistos[k, j]
    junta(np.stack((idx(k, j, 0), idx(k, j, 2)), 1),
          lambda x, r=raios[k, j, 0], w=peso: w * (x[:, 0] - r * x[:, 1]) / S_IMAGEM, 2.0)
    junta(np.stack((idx(k, j, 1), idx(k, j, 2)), 1),
          lambda x, r=raios[k, j, 1], w=peso: w * (x[:, 0] - h - (r - h) * x[:, 1]) / S_IMAGEM, 2.0)

    # profundidade do modelo, em relação ao meio dos quadris (pesa pouco, e menos ainda no joelho)
    k, j = np.nonzero(np.ones((F, J), bool))
    sigma = np.where(np.isin(j, (LADOS["E"]["joelho"], LADOS["D"]["joelho"])), S_FUNDO_JOELHO, S_FUNDO)
    junta(np.stack((idx(k, j, 2), idx(k, QUADRIL_E, 2), idx(k, QUADRIL_D, 2)), 1),
          lambda x, alvo=fundo_rel[k, j], s=sigma: (x[:, 0] - (x[:, 1] + x[:, 2]) / 2 - alvo) / s)
    k = np.arange(F)
    junta(np.stack((idx(k, QUADRIL_E, 2), idx(k, QUADRIL_D, 2)), 1),
          lambda x, alvo=z: ((x[:, 0] + x[:, 1]) / 2 - alvo) / S_TRONCO_Z)

    # ossos
    ossos = [(a, b, L[n], S_OSSO) for n, par in PARES.items() for a, b in par]
    ossos += [(a, b, L[n], S_PESCOCO) for n, (a, b) in SOLTOS.items()]
    for a, b, comprimento, s in ossos:
        k = np.arange(F)
        junta(np.stack([idx(k, q, c) for q in (a, b) for c in range(3)], 1),
              lambda x, m=comprimento, s=s: (np.linalg.norm(x[:, :3] - x[:, 3:], axis=1) - m) / s)

    # piso: nenhum ponto de pé abaixo dele; o preso fica na altura da sola e não escorrega
    for lado in LADOS.values():
        for parte in ("calcanhar", "ponta", "tornozelo"):
            k = np.arange(F)
            junta(idx(k, lado[parte], 1)[:, None], lambda x: np.minimum(x[:, 0], 0.0) / S_PISO)
    for trecho, ponto in trechos_apoiados(apoio, P0):
        junta(idx(trecho, ponto, 1)[:, None], lambda x: (x[:, 0] - SOLA) / S_PISO)
        for c in (0, 2):
            if len(trecho) > 1:
                junta(np.stack((idx(trecho[1:], ponto, c), idx(trecho[:-1], ponto, c)), 1),
                      lambda x: (x[:, 0] - x[:, 1]) / S_ESCORREGA)

    # joelho: nunca atrás da linha quadril–tornozelo nem muito para o lado; ponta do pé à frente do calcanhar
    frente = frente_do_corpo(P0)
    fx, fz = frente[:, 0], frente[:, 2]
    t = L["coxa"] / (L["coxa"] + L["canela"])
    for lado in LADOS.values():
        k = np.arange(F)
        ind = np.stack([idx(k, lado[q], c) for q in ("quadril", "joelho", "tornozelo") for c in (0, 2)], 1)

        def fora(x, u, w, t=t):
            mx = x[:, 2] - ((1 - t) * x[:, 0] + t * x[:, 4])
            mz = x[:, 3] - ((1 - t) * x[:, 1] + t * x[:, 5])
            return mx * u + mz * w
        junta(ind, lambda x, f=fora, u=fx, w=fz: np.minimum(f(x, u, w), 0.0) / S_JOELHO)
        junta(ind, lambda x, f=fora, u=fz, w=-fx: f(x, u, w) / (3 * S_JOELHO))
        junta(np.stack([idx(k, lado[q], c) for q in ("ponta", "calcanhar") for c in (0, 2)], 1),
              lambda x, u=fx, w=fz: np.minimum((x[:, 0] - x[:, 2]) * u + (x[:, 1] - x[:, 3]) * w - 0.05, 0.0)
              / S_PISO)

    # perna não vista não faz mais do que a vista fez: joelho não dobra mais nem pé sobe mais do que nos
    # quadros em que a perna é vista. Sem isto, com as pernas fora do quadro (um terço do vídeo da garagem) o
    # resolvedor inventava joelho a 98° e tornozelo a 50 cm do chão numa caminhada.
    for lado in LADOS.values():
        q, t = lado["quadril"], lado["tornozelo"]
        vista = (vistos[:, t] > 0) & (vistos[:, q] > 0)
        cega = ~vista
        if vista.sum() >= 15 and cega.any():
            k = np.nonzero(cega)[0]
            ind = np.stack([idx(k, q, c) for c in range(3)] + [idx(k, t, c) for c in range(3)], 1)
            P_v = P0[vista]
            d_min = float(np.percentile(np.linalg.norm(P_v[:, q] - P_v[:, t], axis=1), 5)) - 0.02
            y_max = float(np.percentile(P_v[:, t, 1], 95)) + 0.03

            def dentro_do_visto(x, d=d_min, y=y_max):
                perna = np.linalg.norm(x[:, :3] - x[:, 3:], axis=1)
                return np.maximum(d - perna, 0.0) / S_CEGA + np.maximum(x[:, 4] - y, 0.0) / S_CEGA
            junta(ind, dentro_do_visto)

    # pé no balanço (sem apoio) fica perto do quadril no plano do piso; ver PE_BAIXO
    if pe_baixo:
        for lado, coluna in zip(LADOS.values(), (0, 1)):
            k = np.nonzero(~apoio[:, coluna])[0]
            if not len(k):
                continue
            q, t = lado["quadril"], lado["tornozelo"]
            ind = np.stack([idx(k, q, c) for c in (0, 2)] + [idx(k, t, 0), idx(k, t, 1), idx(k, t, 2)], 1)

            def longe(x):
                d = np.hypot(x[:, 2] - x[:, 0], x[:, 4] - x[:, 1])
                return np.maximum(d - (PE_BAIXO + 2.0 * np.maximum(x[:, 3] - PE_BAIXO_ALTO, 0.0)), 0.0) / PE_BAIXO_S
            junta(ind, longe)

    # suavidade: a velocidade muda pouco de um quadro para o outro
    if F > 2:
        k, j = np.nonzero(np.ones((F - 2, J), bool))
        for c in range(3):
            junta(np.stack((idx(k, j, c), idx(k + 1, j, c), idx(k + 2, j, c)), 1),
                  lambda x: (x[:, 0] - 2 * x[:, 1] + x[:, 2]) / S_SUAVE)
    return termos


def _custo(x, termos):
    total = 0.0
    for indices, funcao, huber in termos:
        r = np.abs(funcao(x[indices]))
        total += float(np.sum(r * r if huber is None else np.where(r < huber, r * r, 2 * huber * r - huber * huber)))
    return total


def _equacoes(x, termos, F):
    """Gauss-Newton em blocos por quadro: H[k, o] é o bloco (quadro k + o, quadro k), o de 0 a 2."""
    n = J * 3
    H, g = np.zeros((F, 3, n, n)), np.zeros(F * n)
    for indices, funcao, huber in termos:
        v = x[indices]
        r = funcao(v)
        jac = np.empty_like(v)
        for c in range(v.shape[1]):
            v2 = v.copy()
            v2[:, c] += 1e-6
            jac[:, c] = (funcao(v2) - r) / 1e-6
        if huber is not None:
            w = np.sqrt(np.minimum(1.0, huber / np.maximum(np.abs(r), 1e-9)))
            r, jac = r * w, jac * w[:, None]
        np.add.at(g, indices, jac * r[:, None])
        quadro, local = indices // n, indices % n
        for a in range(v.shape[1]):
            for b in range(v.shape[1]):
                o = quadro[:, a] - quadro[:, b]
                m = o >= 0
                np.add.at(H, (quadro[m, b], o[m], local[m, a], local[m, b]), jac[m, a] * jac[m, b])
    return H, g.reshape(F, n)


def _resolver_banda(H, g, amortece):
    """Cholesky por blocos do sistema (H + amortece·I) x = g, com banda de dois quadros."""
    F, _, n, _ = H.shape
    L = np.zeros_like(H)
    y, x = np.zeros((F, n)), np.zeros((F, n))
    for k in range(F):
        A = H[k, 0] + amortece * np.eye(n)
        b = g[k].copy()
        for o in (1, 2):
            if k - o >= 0:
                A = A - L[k - o, o] @ L[k - o, o].T
                b = b - L[k - o, o] @ y[k - o]
        L[k, 0] = np.linalg.cholesky(A)
        y[k] = np.linalg.solve(L[k, 0], b)
        for o in (1, 2):
            if k + o < F:
                B = H[k, o].copy()
                if o == 1 and k >= 1:
                    B -= L[k - 1, 2] @ L[k - 1, 1].T
                L[k, o] = np.linalg.solve(L[k, 0], B.T).T
    for k in range(F - 1, -1, -1):
        b = y[k].copy()
        for o in (1, 2):
            if k + o < F:
                b = b - L[k, o].T @ x[k + o]
        x[k] = np.linalg.solve(L[k, 0].T, b)
    return x


def resolver(raios, vistos, h, fundo_rel, z, apoio, iteracoes=40, ossos=None, pe_baixo=True):
    """(F, J, 3) em metros (direita, acima do piso, para longe), os comprimentos de osso usados e em quantos
    quadros de pessoa parada eles foram medidos (0 = não houve; ver `comprimentos`).

    raios: (F, J, 2) onde cada raio da câmera cruza a distância de 1 m (direita, altura); vistos: (F, J) peso
    0–1; h: altura da câmera; fundo_rel: (F, J) profundidade do modelo menos a do meio dos quadris, em metros;
    z: (F,) distância do tronco; apoio: (F, 2) pé esquerdo e direito apoiados.
    """
    F = len(raios)
    P0 = inicial(raios, fundo_rel, z, h)
    raios, _ = igualar_quadris(raios, vistos, h, z, apoio)
    raios, _ = igualar_joelhos(raios, vistos, h, z, apoio)
    L, calibrados = (ossos, 0) if ossos else comprimentos(raios, vistos, z, apoio)
    plantadas = pernas_plantadas(raios, vistos, h, z, apoio)
    if not ossos and not calibrados and np.isfinite(plantadas).sum() >= 40:
        # somar coxa e canela medidas uma a uma estica a perna (o ruído do joelho só soma); a distância
        # quadril–tornozelo com o pé plantado não passa pelo joelho. Percentil escolhido no andar sintético.
        L["coxa"] = L["canela"] = float(np.nanpercentile(plantadas, 75)) / 2
    termos = _termos(raios, vistos, h, fundo_rel, z, apoio, L, P0, pe_baixo)
    x, amortece = P0.reshape(-1).copy(), 1.0
    custo = _custo(x, termos)
    for _ in range(iteracoes):
        H, g = _equacoes(x, termos, F)
        while True:
            novo = x - _resolver_banda(H, g, amortece).reshape(-1)
            valor = _custo(novo, termos)
            if valor < custo or amortece > 1e7:
                break
            amortece *= 8
        if valor >= custo:
            break
        parou = custo - valor < 1e-4 * custo
        x, custo, amortece = novo, valor, max(amortece / 4, 1e-2)
        if parou:
            break
    return x.reshape(F, J, 3), L, calibrados


def _angulo(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / np.maximum(np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1), 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def medir(P, raios, vistos, h, apoio, f_px):
    """Números para comparar antes e depois. Ossos, escorregão e altura do pé apoiado são as próprias regras: a
    melhora neles vem por construção e não prova que a pose está certa."""
    saida = {}
    longe = P[..., 2]
    erro = np.hypot(P[..., 0] / longe - raios[..., 0], (P[..., 1] - h) / longe - (raios[..., 1] - h))
    saida["imagem_px_mediana"] = float(np.median(erro[vistos > 0]) * f_px)
    for nome, lado in LADOS.items():
        ok = (vistos[:, lado["joelho"]] > 0) & (vistos[:, lado["tornozelo"]] > 0)
        dobra = 180 - _angulo(P[:, lado["quadril"]], P[:, lado["joelho"]], P[:, lado["tornozelo"]])
        saida[f"joelho_{nome}_mediana"] = float(np.median(dobra[ok])) if ok.any() else None
        saida[f"joelho_{nome}_p95"] = float(np.percentile(dobra[ok], 95)) if ok.any() else None
    for osso in ("coxa", "canela"):
        d = np.concatenate([np.linalg.norm(P[:, a] - P[:, b], axis=1) for a, b in PARES[osso]])
        saida[f"{osso}_variacao_cm"] = float(d.std() * 100)
    passos, alturas = [], []
    for trecho, ponto in trechos_apoiados(apoio, P):
        alturas.extend(P[trecho, ponto, 1])
        passos.extend(np.linalg.norm(np.diff(P[trecho, ponto][:, [0, 2]], axis=0), axis=1))
    saida["pe_apoiado_altura_p95_cm"] = float(np.percentile(np.abs(alturas), 95) * 100) if alturas else None
    saida["pe_apoiado_escorrega_cm_por_quadro"] = float(np.median(passos) * 100) if passos else None
    saida["tremor_cm"] = float(np.median(np.linalg.norm(np.diff(P, 2, axis=0), axis=2)) * 100) if len(P) > 2 else None
    return saida


def para_33(P, mundo):
    """(F, 33, 3) na convenção do laboratório (x direita, y para baixo, z longe, centrado no quadril), em metros.
    Nariz, orelhas e dedos vêm do modelo, presos à cabeça e ao punho já corrigidos."""
    centro = (P[:, QUADRIL_E] + P[:, QUADRIL_D]) / 2
    local = (P - centro[:, None]) * (1, -1, 1)
    mundo = np.asarray(mundo, float)
    saida = mundo - ((mundo[:, [23]] + mundo[:, [24]]) / 2)
    for ponto, i in I.items():
        saida[:, ponto] = local[:, i]
    orelhas = mundo[:, [7, 8]].mean(1, keepdims=True)
    for i in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
        saida[:, i] = mundo[:, i] - orelhas[:, 0] + local[:, CABECA]
    for punho, dedos in ((15, (17, 19, 21)), (16, (18, 20, 22))):
        for i in dedos:
            saida[:, i] = mundo[:, i] - mundo[:, punho] + local[:, I[punho]]
    return saida


def nivelar_modelo(mundo, base):
    """O 3D do modelo vem nos eixos da câmera; devolve nos eixos do piso (x direita, y para baixo, z longe).

    Sem isto, sob uma câmera que olha para baixo, quem encara a câmera fica de queixo para cima.
    """
    return np.asarray(mundo, float) @ np.asarray(base, float).T * (1, -1, 1)


def fundo_no_piso(fundo_px, fator, z, f_px):
    """Quanto cada ponto está além (+) ou aquém (−) do quadril, em metros sobre o piso.

    A profundidade do modelo é medida ao longo do eixo da câmera. Sob uma câmera que olha para baixo a cabeça de
    quem está em pé fica mais perto nesse eixo; sem converter, o corpo sai inclinado para a frente.
    """
    quadris = [QUADRIL_E, QUADRIL_D]
    eixo = (z / fator[:, quadris].mean(1))[:, None]                       # profundidade do quadril no eixo
    rel = fundo_px - fundo_px[:, quadris].mean(1, keepdims=True)
    longe = eixo * (1 + rel / f_px) * fator
    return longe - longe[:, quadris].mean(1, keepdims=True)


def entrada(pasta, pessoa=1, estavel=True):
    """Junta o que o varios.py gravou: raios, pesos, câmera, profundidade, distância e contatos de uma pessoa.

    Com `estavel` (padrão), o rastreio passa antes por `estabilidade`: a confiança vira peso contínuo sem piscar e
    os raios, a profundidade do modelo e o 3D dele são alisados no tempo. Sem isso, o corte em 0,5 fazia o punho
    entrar e sair da conta a cada quadro e a orientação do osso pulava junto (ver `estabilidade.py`)."""
    import json
    from pathlib import Path
    pasta = Path(pasta)
    dados = json.loads((pasta / "varios_dados.json").read_text(encoding="utf-8"))
    npz = np.load(pasta / "varios_pontos.npz")
    chave = f"p{pessoa}_"
    if chave + "q" not in npz:
        raise SystemExit(f"a pessoa {pessoa} não tem pontos com grade de piso nesta pasta")
    q = npz[chave + "q"]
    linhas = {r["q"]: r for r in dados["pessoas"][pessoa - 1]["quadros"]}
    if np.any(np.diff(q) != 1):
        raise SystemExit("a trilha tem buracos: rode num trecho contínuo")
    if float(npz[chave + "camera_mexeu_px"]) > 80.0:              # tremor de mão passa: a grade o desfaz
        raise SystemExit("a câmera se mexe neste trecho; o pós-processamento só vale para câmera parada")
    vis, dentro = npz[chave + "visivel"], npz[chave + "dentro"]
    if estavel:
        import estabilidade
        peso = estabilidade.pesos_estaveis(vis, dentro)
        raios = estabilidade.suavizar_serie(npz[chave + "raios"], peso)
        fundo_px = estabilidade.suavizar_serie(npz[chave + "fundo_px"][..., None], peso)[..., 0]
        mundo = estabilidade.suavizar_serie(npz[chave + "mundo"], peso)
    else:
        peso = np.where((vis >= 0.5) & dentro, vis, 0.0)
        raios, fundo_px, mundo = npz[chave + "raios"], npz[chave + "fundo_px"], npz[chave + "mundo"]
    if estavel:                                                # cabeça e dedos vêm daqui: no plano vale a imagem
        import capturar
        mundo = capturar.pela_imagem(mundo, estabilidade.suavizar_serie(npz[chave + "pontos"], peso), peso)
    mundo = nivelar_modelo(mundo, npz[chave + "base"])
    z = np.array([linhas[int(k)].get("chao", {}).get("distancia_m", np.nan) for k in q], float)
    if not np.isfinite(z).any():
        raise SystemExit("nenhum quadro tem distância pelo piso")
    z = np.interp(np.arange(len(z)), np.nonzero(np.isfinite(z))[0], z[np.isfinite(z)])
    if estavel:
        import estabilidade
        z = estabilidade._savitzky(z, 5, 2)
    f_px = float(npz[chave + "focal_px"])
    fundo = fundo_no_piso(dos_33(fundo_px[..., None])[..., 0], dos_33(npz[chave + "fator"][..., None])[..., 0], z, f_px)
    apoio = np.array([[linhas[int(k)].get("contatos", {}).get(f"pé {s}", {}).get("estado") == "apoiado"
                       for s in "ED"] for k in q])
    pesos = dos_33(peso[..., None])[..., 0]
    return dict(q=q, fps=float(dados["fps"]), raios=dos_33(raios), vistos=pesos, h=float(npz[chave + "altura_camera"]),
                f_px=f_px, fundo_rel=fundo, z=z, apoio=apoio, mundo=mundo,
                nao_medido=dados["pessoas"][pessoa - 1].get("nao_medido", ["rodada antiga: não diz o que foi conferido"]),
                visivel=vis, dentro=dentro, pesos33=peso, pontos_px=npz[chave + "pontos"])


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    from PIL import Image, ImageDraw

    import dedos
    import esqueleto
    import malha
    import rastreio
    import saida
    import volumes
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("rodada", help="pasta com varios_dados.json e varios_pontos.npz")
    a.add_argument("video")
    a.add_argument("--saida", required=True)
    a.add_argument("--pessoa", type=int, default=1)
    a.add_argument("--modelos", default=str(Path(__file__).parent / "modelos"))
    a.add_argument("--sem-maos", action="store_true", help="não rastrear os dedos (o BVH sai sem os ossos deles)")
    a.add_argument("--sem-estabilidade", action="store_true",
                   help="o rastreio cru como antes (corte de confiança em 0,5, sem alisar): só para comparar")
    a = a.parse_args(argv)
    e = entrada(a.rodada, a.pessoa, estavel=not a.sem_estabilidade)
    for falta in e["nao_medido"]:
        print(f"ATENÇÃO, sem prova: {falta}")
    quadros, fps, _ = rastreio.ler_video(a.video)
    antes = inicial(e["raios"], e["fundo_rel"], e["z"], e["h"])
    iguais, desvio = igualar_quadris(e["raios"], e["vistos"], e["h"], e["z"], e["apoio"])
    _, joelhos = igualar_joelhos(iguais, e["vistos"], e["h"], e["z"], e["apoio"])
    if joelhos is not None:
        print(f"pontos dos joelhos diferem {abs(joelhos) * 100:.1f} cm ao longo da perna: tratado como erro do ponto")
    if desvio is not None:
        print(f"pernas plantadas diferem {abs(desvio) * 100:.1f} cm: tratado como erro do ponto do quadril")
    depois, ossos, calibrados = resolver(e["raios"], e["vistos"], e["h"], e["fundo_rel"], e["z"], e["apoio"])
    numeros = {n: medir(P, e["raios"], e["vistos"], e["h"], e["apoio"], e["f_px"])
               for n, P in (("antes", antes), ("depois", depois))}
    if calibrados:
        print(f"ossos medidos em {calibrados} quadros com a pessoa parada")
    else:
        print("sem trecho parado em pé: ossos estimados do clipe todo, com mais erro")
    print(f"{'':36s}{'antes':>8s}{'depois':>8s}")
    for nome in numeros["antes"]:
        print(f"{nome:36s}" + "".join(f"{numeros[n][nome]:8.1f}" if numeros[n][nome] is not None else "       -"
                                      for n in ("antes", "depois")))
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    corpos = {"antes": para_33(antes, e["mundo"]), "depois": para_33(depois, e["mundo"])}
    inventado = np.zeros_like(e["vistos"], bool)
    if not a.sem_estabilidade:
        import estabilidade
        inventado = estabilidade.inventado(e["pesos33"])
        print(f"juntas inventadas (sem ver por 3 quadros ou mais): {int(inventado.sum())} junta-quadros; "
              f"pernas: {int(inventado[:, [25, 26, 27, 28, 29, 30, 31, 32]].sum())}")
    np.savez(pasta / "movimento_limpo.npz", q=e["q"], antes=antes, depois=depois, pontos33=corpos["depois"],
             pesos=e["vistos"], inventado=inventado)
    # dedos: 21 pontos por mão no recorte do punho, alisados no tempo, em dobras por dedo
    maos, rel, dobras = None, None, None
    if not a.sem_maos:
        maos = dedos.ler_ou_rastrear(Path(a.rodada) / "varios_pontos.npz", quadros, e["pontos_px"], e["pesos33"],
                                     a.modelos)
        rel = dedos.relativos(maos)
        dobras = dedos.angulos(rel)
        np.savez(pasta / "maos.npz", px=maos["px"], presenca=maos["presenca"], lateral=maos["lateral"], relativos=rel,
                 dobras=dobras)

    visto = (e["visivel"] >= 0.5) & e["dentro"]
    # BVH: rotações do corpo limpo no manequim padrão, com o deslocamento no piso na escala da perna dele
    molde = malha.Molde(a.modelos)
    boneco = esqueleto.Boneco(molde, "realista")
    perna_boneco = sum(np.linalg.norm(boneco.junta[b] - boneco.junta[c]) for b, c in
                       (("thigh_l", "calf_l"), ("calf_l", "foot_l"))) * esqueleto.METROS_POR_UNIDADE
    escala_perna = perna_boneco / (ossos["coxa"] + ossos["canela"])
    centro = (depois[:, QUADRIL_E] + depois[:, QUADRIL_D]) / 2
    deslocamento = (centro[:, [0, 2]] - centro[0, [0, 2]]) * escala_perna
    rot, conferencias = {}, {}
    for nome in ("antes", "depois"):
        anterior, rot[nome] = None, []
        for k in range(len(e["q"])):
            # os pesos contínuos (0–1) decidem quanto cada osso segue os pontos: sem corte que pisque
            anterior = boneco.rotacoes(corpos[nome][k], e["pesos33"][k], anterior, 0.0, resolvido=True)
            rot[nome].append(anterior)
        if nome == "depois":
            rot[nome] = esqueleto.suavizar_rotacoes(rot[nome])
        # mão sem presença no quadro (ou sem rastreio) fica em repouso: None
        dedos_q = None
        if dobras is not None and nome == "depois":
            dedos_q = [dobras[k] if (maos["presenca"][k] >= 0.5).any() else None for k in range(len(e["q"]))]
        esqueleto.gravar_bvh(pasta / f"andar_{nome}.bvh", boneco, rot[nome], e["fps"],
                             deslocamento if nome == "depois" else None, dedos=dedos_q)
        conferencias[nome] = esqueleto.conferir_bvh(pasta / f"andar_{nome}.bvh")
        (pasta / f"conferencia_{nome}.json").write_text(json.dumps(conferencias[nome], ensure_ascii=False, indent=1),
                                                        encoding="utf-8")
        saltos, giros, maior = esqueleto.resumo_bvh(conferencias[nome])
        print(f"BVH {nome}: {saltos} saltos de Euler acima de 90° (o motor interpola por eles), "
              f"{giros} ossos girando mais de 60° em um quadro (maior {maior:.0f}°)"
              + ("; com os 30 ossos dos dedos" if dedos_q is not None else ""))
    relatorio = {"ossos_m": ossos, "quadros_de_calibracao": calibrados, "numeros": numeros, "estimativa": True,
                 "nao_medido": e["nao_medido"], "pernas_igualadas_m": desvio, "joelhos_igualados_m": joelhos,
                 "estabilidade": not a.sem_estabilidade, "junta_quadros_inventados": int(inventado.sum()),
                 "dedos_no_bvh": dobras is not None}
    if dobras is not None:
        relatorio["maos_presenca"] = float((maos["presenca"] >= 0.5).mean())
        relatorio["dobra_mediana_graus"] = {d: [float(v) for v in np.median(np.concatenate(
            [dobras[maos["presenca"][:, l] >= 0.5, l, i, :] for l in (0, 1)]), 0)] for i, d in enumerate(dedos.DEDOS)}

    relatorio["conferencia_bvh"] = {n: esqueleto.resumo_bvh(c) for n, c in conferencias.items()}
    (pasta / "pos_processo.json").write_text(json.dumps(relatorio, ensure_ascii=False, indent=1), encoding="utf-8")
    if dobras is not None:
        vistos = maos["presenca"] >= 0.5
        por_dedo = {d: np.concatenate([dobras[vistos[:, l], l, i, :] for l in (0, 1)]) for i, d in enumerate(dedos.DEDOS)}
        print("dedos: dobra mediana (base / 1ª / 2ª junta, graus) nas mãos lidas: "
              + ", ".join(f"{d} {' / '.join(f'{v:.0f}' for v in np.median(a, 0))}" for d, a in por_dedo.items()))
        print(f"dedos: tremor da dobra (2ª diferença) mediana {np.median(np.abs(np.diff(dobras, 2, axis=0))):.1f}°")

    largura_p, altura_p = esqueleto.PAINEL[0], 620
    k_m = (altura_p - 70) / 2.0

    def lado(P33, altura_quadril, k, titulo):
        partes, _ = volumes.palito(P33 * k_m, visto[k])
        subir = np.array([0.0, altura_quadril * k_m, 0.0])
        partes = [(n, v, np.asarray(q) - subir, m) for n, v, q, m in partes]
        return esqueleto.painel(partes, titulo, "lado", 1.0, altura_p)

    def manequim(k, vista):
        v, _ = boneco.posar(rot["depois"][k])
        partes = boneco.partes(v, visto[k])
        return esqueleto.painel(partes, f"depois · manequim, {vista}", "lado" if vista == "lado" else "frente",
                                (altura_p - 70) / 22.0, altura_p)

    def maos_painel(k):
        """As duas mãos no recorte em que o modelo de mão as leu, com os 21 pontos; as dobras por dedo embaixo."""
        img = Image.new("RGB", (largura_p, altura_p), saida.FUNDO)
        d = ImageDraw.Draw(img, "RGBA")
        d.text((8, 6), "dedos · modelo de mão (21 pontos)", fill=(235, 235, 240), font=saida.fonte(15, True))
        if maos is None:
            return img
        quadro = Image.fromarray(quadros[int(e["q"][k])])
        for lado_i, nome in ((0, "esquerda"), (1, "direita")):
            x0 = 6 + lado_i * (largura_p // 2)
            y0 = 40
            tam = largura_p // 2 - 12
            pres = maos["presenca"][k, lado_i]
            if e["pesos33"][k, 15 + lado_i] <= 0:
                d.text((x0, y0 + tam // 2), f"mão {nome}: punho sem confiança", fill=(160, 160, 170), font=saida.fonte(12))
                continue
            if pres >= 0.5:                                   # o recorte em que o modelo leu (segunda passada)
                centro, lado_px, _ = dedos.regiao_da_leitura(maos["px"][k, lado_i])
            else:
                centro, lado_px, _ = dedos.regiao(e["pontos_px"][k], lado_i)
            cx, cy = int(round(centro[0] - lado_px / 2)), int(round(centro[1] - lado_px / 2))
            recorte = quadro.crop((cx, cy, cx + int(lado_px), cy + int(lado_px))).resize((tam, tam), Image.BILINEAR)
            img.paste(recorte, (x0, y0))
            if pres >= 0.5:
                dd = ImageDraw.Draw(img, "RGBA")
                dedos.desenhar_mao(dd, maos["px"][k, lado_i], (cx, cy), escala=tam / lado_px, deslocamento=(x0, y0))
            cor = (120, 220, 140) if pres >= 0.5 else (255, 180, 60)
            d.text((x0, y0 + tam + 4), f"{nome} · presença {pres:.2f}" + ("" if pres >= 0.5 else " · sem leitura"),
                   fill=cor, font=saida.fonte(12))
            if pres >= 0.5 and dobras is not None:
                d.text((x0, y0 + tam + 22), "dobra base/1ª/2ª (°):", fill=(190, 195, 210), font=saida.fonte(11))
                for i, nome_d in enumerate(dedos.DEDOS):
                    a = dobras[k, lado_i, i]
                    d.text((x0, y0 + tam + 38 + 16 * i), f"  {nome_d:9s} {a[0]:3.0f} {a[1]:3.0f} {a[2]:3.0f}",
                           fill=(235, 235, 240), font=saida.fonte(11))
        return img

    alt, larg = quadros[0].shape[:2]
    f = altura_p / alt
    largura_v = int(round(larg * f / 2) * 2)
    quadril_y = {n: (P[:, QUADRIL_E, 1] + P[:, QUADRIL_D, 1]) / 2 for n, P in (("antes", antes), ("depois", depois))}
    n_paineis = 5 if maos is not None else 4

    def desenhar(k):
        tela = Image.new("RGB", (largura_v + largura_p * n_paineis, altura_p), saida.FUNDO)
        tela.paste(Image.fromarray(quadros[int(e["q"][k])]).resize((largura_v, altura_p)), (0, 0))
        paineis = [lado(corpos["antes"][k], quadril_y["antes"][k], k, "antes · de lado"),
                   lado(corpos["depois"][k], quadril_y["depois"][k], k, "depois · de lado"),
                   manequim(k, "lado"), manequim(k, "frente")]
        if maos is not None:
            paineis.append(maos_painel(k))
        for i, painel in enumerate(paineis):
            tela.paste(painel, (largura_v + i * largura_p, 0))
        ImageDraw.Draw(tela).text((10, altura_p - 24), f"quadro {int(e['q'][k])} · estimativa"
                                  + (" · cinza: não visto (inventado)" if inventado[k].any() else ""),
                                  fill=(255, 255, 255), font=saida.fonte(15, True), stroke_width=3,
                                  stroke_fill=(0, 0, 0))
        return tela

    saida.gravar_video(pasta / "antes_depois.mp4", desenhar, len(e["q"]), fps)
    saida.folha(pasta / "folha.png", desenhar, list(np.linspace(0, len(e["q"]) - 1, 6).astype(int)))
    return numeros


if __name__ == "__main__":
    main()
