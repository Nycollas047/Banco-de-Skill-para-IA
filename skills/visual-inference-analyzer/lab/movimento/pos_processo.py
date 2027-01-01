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


def _termos(raios, vistos, h, fundo_rel, z, apoio, L, P0):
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


def resolver(raios, vistos, h, fundo_rel, z, apoio, iteracoes=40, ossos=None):
    """(F, J, 3) em metros (direita, acima do piso, para longe), os comprimentos de osso usados e em quantos
    quadros de pessoa parada eles foram medidos (0 = não houve; ver `comprimentos`).

    raios: (F, J, 2) onde cada raio da câmera cruza a distância de 1 m (direita, altura); vistos: (F, J) peso
    0–1; h: altura da câmera; fundo_rel: (F, J) profundidade do modelo menos a do meio dos quadris, em metros;
    z: (F,) distância do tronco; apoio: (F, 2) pé esquerdo e direito apoiados.
    """
    F = len(raios)
    P0 = inicial(raios, fundo_rel, z, h)
    L, calibrados = (ossos, 0) if ossos else comprimentos(raios, vistos, z, apoio)
    termos = _termos(raios, vistos, h, fundo_rel, z, apoio, L, P0)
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


def entrada(pasta, pessoa=1):
    """Junta o que o varios.py gravou: raios, pesos, câmera, profundidade, distância e contatos de uma pessoa."""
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
    raios, mundo = npz[chave + "raios"], nivelar_modelo(npz[chave + "mundo"], npz[chave + "base"])
    vis, dentro = npz[chave + "visivel"], npz[chave + "dentro"]
    peso = np.where((vis >= 0.5) & dentro, vis, 0.0)
    z = np.array([linhas[int(k)].get("chao", {}).get("distancia_m", np.nan) for k in q], float)
    if not np.isfinite(z).any():
        raise SystemExit("nenhum quadro tem distância pelo piso")
    z = np.interp(np.arange(len(z)), np.nonzero(np.isfinite(z))[0], z[np.isfinite(z)])
    f_px = float(npz[chave + "focal_px"])
    fundo = fundo_no_piso(dos_33(npz[chave + "fundo_px"][..., None])[..., 0],
                          dos_33(npz[chave + "fator"][..., None])[..., 0], z, f_px)
    apoio = np.array([[linhas[int(k)].get("contatos", {}).get(f"pé {s}", {}).get("estado") == "apoiado"
                       for s in "ED"] for k in q])
    pesos = dos_33(peso[..., None])[..., 0]
    return dict(q=q, fps=float(dados["fps"]), raios=dos_33(raios), vistos=pesos, h=float(npz[chave + "altura_camera"]),
                f_px=f_px, fundo_rel=fundo, z=z, apoio=apoio, mundo=mundo,
                visivel=vis, dentro=dentro)


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    from PIL import Image, ImageDraw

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
    a = a.parse_args(argv)
    e = entrada(a.rodada, a.pessoa)
    antes = inicial(e["raios"], e["fundo_rel"], e["z"], e["h"])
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
    np.savez(pasta / "movimento_limpo.npz", q=e["q"], antes=antes, depois=depois, pontos33=corpos["depois"])
    (pasta / "pos_processo.json").write_text(json.dumps(
        {"ossos_m": ossos, "quadros_de_calibracao": calibrados, "numeros": numeros, "estimativa": True}, ensure_ascii=False, indent=1), encoding="utf-8")

    visto = (e["visivel"] >= 0.5) & e["dentro"]
    # BVH: rotações do corpo limpo no manequim padrão, com o deslocamento no piso na escala da perna dele
    molde = malha.Molde(a.modelos)
    boneco = esqueleto.Boneco(molde, "realista")
    perna_boneco = sum(np.linalg.norm(boneco.junta[b] - boneco.junta[c]) for b, c in
                       (("thigh_l", "calf_l"), ("calf_l", "foot_l"))) * esqueleto.METROS_POR_UNIDADE
    escala_perna = perna_boneco / (ossos["coxa"] + ossos["canela"])
    centro = (depois[:, QUADRIL_E] + depois[:, QUADRIL_D]) / 2
    deslocamento = (centro[:, [0, 2]] - centro[0, [0, 2]]) * escala_perna
    rot = {}
    for nome in ("antes", "depois"):
        anterior, rot[nome] = None, []
        for k in range(len(e["q"])):
            anterior = boneco.rotacoes(corpos[nome][k], None, anterior, 0.0)
            rot[nome].append(anterior)
        esqueleto.gravar_bvh(pasta / f"andar_{nome}.bvh", boneco, rot[nome], e["fps"],
                             deslocamento if nome == "depois" else None)

    quadros, fps, _ = rastreio.ler_video(a.video)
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

    alt, larg = quadros[0].shape[:2]
    f = altura_p / alt
    largura_v = int(round(larg * f / 2) * 2)
    quadril_y = {n: (P[:, QUADRIL_E, 1] + P[:, QUADRIL_D, 1]) / 2 for n, P in (("antes", antes), ("depois", depois))}

    def desenhar(k):
        tela = Image.new("RGB", (largura_v + largura_p * 4, altura_p), saida.FUNDO)
        tela.paste(Image.fromarray(quadros[int(e["q"][k])]).resize((largura_v, altura_p)), (0, 0))
        paineis = [lado(corpos["antes"][k], quadril_y["antes"][k], k, "antes · de lado"),
                   lado(corpos["depois"][k], quadril_y["depois"][k], k, "depois · de lado"),
                   manequim(k, "lado"), manequim(k, "frente")]
        for i, painel in enumerate(paineis):
            tela.paste(painel, (largura_v + i * largura_p, 0))
        ImageDraw.Draw(tela).text((10, altura_p - 24), f"quadro {int(e['q'][k])} · estimativa",
                                  fill=(255, 255, 255), font=saida.fonte(15, True), stroke_width=3,
                                  stroke_fill=(0, 0, 0))
        return tela

    saida.gravar_video(pasta / "antes_depois.mp4", desenhar, len(e["q"]), fps)
    saida.folha(pasta / "folha.png", desenhar, list(np.linspace(0, len(e["q"]) - 1, 6).astype(int)))
    return numeros


if __name__ == "__main__":
    main()
