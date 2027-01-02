"""O clipe: o formato único de animação da VIA Movimento. Feito para uma pessoa ou um modelo ler e editar.

Um clipe é um .json com poucas poses-chave em ângulos com nome:

    {"nome", "descricao", "serve_para": [...], "ciclo": true, "duracao_s": 1.0, "velocidade_m_s": 0.9,
     "poses": [{"t": 0.0, "coluna": {"inclina": 8}, "braco_d": {"frente": 30, "abre": 5}, "joelho_e": {"dobra": 40}}, ...]}

O que não aparece numa pose vale 0 (em pé, braços soltos). Ângulos em graus. O mesmo número nos dois lados é a mesma
pose espelhada:
    coluna, cabeca      inclina + para a frente · tomba + para a esquerda dele · gira + para a esquerda dele
    braco_*, perna_*    frente + para a frente · abre + para longe do corpo · gira + para fora
    cotovelo_*, joelho_* dobra (só dobra, nunca para trás)
    boca {abre, sorri (- = canto para baixo), bico, estica, dentes} · nariz {franze} · sobrancelha_* {sobe (- = desce), dentro}
    olhos {fecha, arregala, lado (+ = esquerda dele), alto} · olho_* {fecha} (um só)          tudo de 0 a 1, ou -1 a 1
    mao_* {polegar, indicador, medio, anelar, mindinho (0 esticado, 1 fechado), garra (fecha só a ponta), abre (dedos afastados)}
    punho_* dobra + para a palma · desvia + para o lado do polegar · gira + palma para fora (graus)
    quadril {sobe, lado, frente} em pernas (1 = comprimento da perna)
A altura do corpo é automática: o pé mais baixo fica no chão. `quadril.sobe` só serve para pulo.

Entre poses a curva é suave (Hermite sem ultrapassar a pose). Quem lê: `avaliar(clipe, t)`. Quem gera: `de_captura`.
"""
import json
from pathlib import Path

import numpy as np

FORMATO = "via-clipe/1"
# junta: {ângulo: (mínimo, máximo)} — limites de gente, folgados
LIMITES = {
    "coluna": {"inclina": (-35, 80), "tomba": (-40, 40), "gira": (-180, 180)},
    "cabeca": {"inclina": (-50, 50), "tomba": (-45, 45), "gira": (-75, 75)},
    "braco": {"frente": (-65, 185), "abre": (-45, 175), "gira": (-100, 100)},
    "perna": {"frente": (-45, 120), "abre": (-25, 60), "gira": (-45, 50)},
    "cotovelo": {"dobra": (0, 150)}, "joelho": {"dobra": (0, 145)},
    "pe": {"ponta": (-80, 45)},                # graus somados à sola nivelada: > 0 ponta para cima, < 0 calcanhar para cima. Só no manequim humano
    "boca": {"abre": (0, 1), "sorri": (-1, 1), "bico": (0, 1), "estica": (0, 1), "dentes": (0, 1)},
    "olhos": {"fecha": (0, 1), "arregala": (0, 1), "lado": (-1, 1), "alto": (-1, 1)}, "olho": {"fecha": (0, 1)},
    "sobrancelha": {"sobe": (-1, 1), "dentro": (0, 1)}, "nariz": {"franze": (0, 1)},
    "mao": {"polegar": (0, 1), "indicador": (0, 1), "medio": (0, 1), "anelar": (0, 1), "mindinho": (0, 1), "garra": (0, 1), "abre": (0, 1)},
    "punho": {"dobra": (-75, 85), "desvia": (-35, 30), "gira": (-170, 170)},
    "quadril": {"sobe": (-0.1, 2.0), "lado": (-1.5, 1.5), "frente": (-1.5, 1.5)}}
JUNTAS = ("quadril", "coluna", "cabeca", "braco_d", "cotovelo_d", "braco_e", "cotovelo_e", "perna_d", "joelho_d",
          "perna_e", "joelho_e", "boca", "olhos", "olho_d", "olho_e", "sobrancelha_d", "sobrancelha_e", "nariz",
          "punho_d", "mao_d", "punho_e", "mao_e", "pe_d", "pe_e")
ROSTO = {"boca", "olhos", "olho", "sobrancelha", "nariz"}
MAOS = {"mao", "punho"}
SEM_GRAUS = ROSTO | {"quadril", "mao"}                                  # de 0 a 1 (ou -1 a 1), não em graus
CURVAS = [(j, a) for j in JUNTAS for a in LIMITES[j.split("_")[0]]]
COLUNA = {c: i for i, c in enumerate(CURVAS)}
# osso do boneco de blocos (minecraft.py) de cada junta com três ângulos, e o sinal de (x, y, z) em cada ângulo
OSSO = {"coluna": "corpo", "cabeca": "cabeca", "braco_d": "braco_d", "braco_e": "braco_e", "perna_d": "coxa_d",
        "perna_e": "coxa_e"}


def _sinais(junta):
    """{ângulo: (eixo, sinal)} da junta nos ângulos de Euler (x, y, z) do minecraft.py."""
    if junta in ("coluna", "cabeca"):
        return {"inclina": (0, -1), "gira": (1, 1), "tomba": (2, 1)}
    s = 1 if junta.endswith("_d") else -1
    return {"frente": (0, 1), "gira": (1, -s), "abre": (2, s)}


# ---------------------------------------------------------------- pose ↔ rotações

def para_rotacoes(v):
    """Vetor de curvas (na ordem de CURVAS) → ({osso: rotação global}, deslocamento em pixels de bloco)."""
    import minecraft as mc
    g = lambda j, a: float(v[COLUNA[j, a]])
    r = {"raiz": np.eye(3)}

    def local(j):
        e = np.zeros(3)
        for a, (eixo, s) in _sinais(j).items():
            e[eixo] = s * g(j, a)
        return mc.de_euler(e)
    r["corpo"] = local("coluna")
    for l in "de":
        r[f"braco_{l}"] = r["corpo"] @ local(f"braco_{l}")
        r[f"antebraco_{l}"] = r[f"braco_{l}"] @ mc.de_euler((g(f"cotovelo_{l}", "dobra"), 0, 0))
        r[f"coxa_{l}"] = local(f"perna_{l}")
        r[f"canela_{l}"] = r[f"coxa_{l}"] @ mc.de_euler((-g(f"joelho_{l}", "dobra"), 0, 0))
    r["cabeca"] = r["corpo"] @ local("cabeca")
    r = mc.por_rosto([{**r, "mandibula": r["cabeca"], "olho_d": r["cabeca"], "olho_e": r["cabeca"]}], [g("boca", "abre")])[0]
    d = np.array([-g("quadril", "lado"), 0.0, -g("quadril", "frente")]) * mc.PERNA
    d[1] = g("quadril", "sobe") * mc.PERNA - min(mc.cantos(mc.montar(r), n)[:, 1].min() for n in ("canela_d", "canela_e"))
    return r, d


def de_rotacoes(rot):
    """[{osso: rotação global}] → (F, curvas) com os ângulos contínuos (sem pular 360°) e as dobras de um eixo só."""
    import minecraft as mc
    F = len(rot)
    v = np.zeros((F, len(CURVAS)))
    for j, osso in OSSO.items():
        pai = mc.OSSOS[osso][0]
        ant = np.zeros(3)
        for k, r in enumerate(rot):
            x, y, z = mc.euler(r[pai].T @ r[osso])
            opcoes = [np.array([x, y, z]), np.array([x + 180, 180 - y, z + 180])]
            opcoes = [o + 360 * np.round((ant - o) / 360) for o in opcoes]
            # a escrita mais perto do quadro anterior; no primeiro, a de ângulos menores
            ant = min(opcoes, key=lambda o: np.abs(o - ant).sum())
            for a, (eixo, s) in _sinais(j).items():
                v[k, COLUNA[j, a]] = s * ant[eixo]
    baixo = np.array([0, -1.0, 0])
    for l in "de":
        for j, a, b in ((f"cotovelo_{l}", f"braco_{l}", f"antebraco_{l}"), (f"joelho_{l}", f"coxa_{l}", f"canela_{l}")):
            v[:, COLUNA[j, "dobra"]] = [np.degrees(np.arccos(np.clip((r[a] @ baixo) @ (r[b] @ baixo), -1, 1))) for r in rot]
    return v


# ---------------------------------------------------------------- limpeza

CORTE_HZ = {"coluna": 3.0, "cabeca": 3.0, "braco": 5.0, "cotovelo": 5.0, "perna": 4.0, "joelho": 4.5, "boca": 8.0,
            "olhos": 10.0, "olho": 10.0, "sobrancelha": 6.0, "nariz": 6.0, "quadril": 3.0, "mao": 6.0, "punho": 5.0, "pe": 6.0}


def alisar_rotacoes(R, peso, corte_hz, fps):
    """(F, 3, 3) alisadas como rotação inteira. Ângulo por ângulo não serve: em pose extrema (deitado, braço para
    cima) os três ângulos pulam juntos sem o osso se mexer, e a média deles é uma pose que não existiu."""
    M = alisar(R.reshape(len(R), 9), peso, corte_hz, fps).reshape(-1, 3, 3)
    u, _, vt = np.linalg.svd(M)
    d = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= d[:, None]
    return u @ vt


def alisar(y, peso, corte_hz, fps, passadas=4):
    """A curva suave que melhor explica `y` (Whittaker, terceira diferença), no clipe inteiro: não atrasa.

    `peso` 0–1 por quadro: onde é quase 0 a curva liga os dois lados do buraco (ou segura o último valor visto, nas
    pontas do clipe) em vez de seguir o chute ou disparar. Pontos que fogem muito
    da própria curva (pulo de um ou dois quadros) perdem peso a cada passada."""
    y, w0 = np.asarray(y, float), np.clip(np.asarray(peso, float), 0, 1)
    n, varios = len(y), y.ndim == 2
    y = y.reshape(n, -1)
    sai = lambda x: x if varios else x[:, 0]
    if n < 5 or w0.sum() < 3:
        return sai(np.repeat(np.average(y, axis=0, weights=w0)[None] if w0.sum() > 0 else 0 * y[:1], n, 0))
    visto = w0 > 0.05
    if 0 < visto.sum() < n:
        y = y.copy()
        for i in range(y.shape[1]):
            y[~visto, i] = np.interp(np.nonzero(~visto)[0], np.nonzero(visto)[0], y[visto, i])
        w0 = np.where(visto, w0, 0.05)
    D = np.diff(np.eye(n), 3, axis=0)
    lam = (2 * np.sin(np.pi * min(corte_hz / fps, 0.49))) ** -6
    w = w0.copy()
    for _ in range(passadas):
        x = np.linalg.solve(np.diag(w + 1e-6) + lam * D.T @ D, w[:, None] * y)
        fora = np.linalg.norm(y - x, axis=1)
        # curva quase sempre parada (olho que arregala uma vez): a mediana é zero, e sem este piso o gesto inteiro virava "ruído"
        escala = max(1.4826 * np.median(fora[visto]), 0.05 * np.ptp(y[visto], axis=0).max()) + 1e-6
        w = w0 * np.minimum(1.0, 3.0 * escala / np.maximum(fora, 1e-9)) ** 2
    return sai(x)


def tremor(rot, fps):
    """Graus: quanto cada osso sai do meio do caminho entre o quadro anterior e o seguinte (mediana do osso pior de
    cada quadro). Movimento liso fica perto de 0."""
    import minecraft as mc
    ossos = [n for n in mc.OSSOS if n not in ("raiz", "mandibula", *mc.OLHOS)]
    baixo = np.array([0, -1.0, 0])
    d = np.array([[r[n] @ baixo for n in ossos] for r in rot])
    return float(np.median(np.degrees(np.linalg.norm(np.diff(d, 2, axis=0), axis=2) / 2).max(1))) if len(d) > 2 else 0.0


def limpar_rotacoes(rot, pesos, fps, forca=1.0):
    """As poses alisadas osso a osso, cada um em relação ao pai (o tremor do tronco não passa para o braço)."""
    import minecraft as mc
    F, novo = len(rot), [{"raiz": np.eye(3)} for _ in rot]
    junta = {**{o: j for j, o in OSSO.items()}, **{f"antebraco_{l}": f"cotovelo_{l}" for l in "de"},
             **{f"canela_{l}": f"joelho_{l}" for l in "de"}}
    for n, (pai, *_ ) in mc.OSSOS.items():
        if n not in junta:
            continue
        j = junta[n]
        rel = np.array([r[pai].T @ r[n] for r in rot])
        p = np.asarray(pesos.get(j, np.ones(F)), float)
        rel = alisar_rotacoes(rel, p, CORTE_HZ[j.split("_")[0]] / forca, fps)
        for k in range(F):
            novo[k][n] = novo[k][pai] @ rel[k]
    for r in novo:
        r["mandibula"] = r["olho_d"] = r["olho_e"] = r["cabeca"]
    return novo


def limpar(v, pesos, fps, forca=1.0):
    """(curvas, {junta: confiança}, [avisos]): limites do corpo, rosto alisado e o que não foi visto.

    `v` já vem de poses alisadas; `pesos` = {junta: (F,)}. Junta quase nunca vista não é inventada: volta ao neutro e
    sai com confiança 0."""
    limpo, conf, avisos = np.array(v, float), {}, []
    for j in JUNTAS:
        p = np.asarray(pesos.get(j, np.ones(len(v))), float)
        conf[j] = round(float(np.mean(p)), 2)
        tipo, some = j.split("_")[0], np.mean(p > 0.3) < 0.35
        for a, (lo, hi) in LIMITES[tipo].items():
            c = COLUNA[j, a]
            x = alisar(v[:, c], p, CORTE_HZ[tipo] / forca, fps) if tipo in ROSTO | MAOS and not some else v[:, c]
            limpo[:, c] = 0.0 if some else np.clip(x, lo, hi)
        if some and tipo not in SEM_GRAUS:
            conf[j] = 0.0
            avisos.append(f"{j}: quase não aparece no vídeo; ficou neutra (complete à mão ou com outro clipe)")
    return limpo, conf, avisos


# ---------------------------------------------------------------- poses-chave e avaliação

def _hermite(tk, yk, t, periodo=None):
    """Interpolação suave que não passa do valor das poses (inclinações de Fritsch–Carlson)."""
    tk, yk = np.asarray(tk, float), np.asarray(yk, float)
    if len(tk) == 1:
        return np.repeat(yk, len(t), 0)
    if periodo:
        tk = np.concatenate((tk[-2:] - periodo, tk, tk[:2] + periodo))
        yk = np.concatenate((yk[-2:], yk, yk[:2]))
    h = np.maximum(np.diff(tk), 1e-6)[:, None]
    d = np.diff(yk, axis=0) / h
    m = np.zeros_like(yk)
    mesmo = d[:-1] * d[1:] > 0
    w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        m[1:-1] = np.where(mesmo, (w1 + w2) / (w1 / d[:-1] + w2 / d[1:]), 0.0)
    i = np.clip(np.searchsorted(tk, t, "right") - 1, 0, len(tk) - 2)
    s = np.clip((np.asarray(t) - tk[i])[:, None] / h[i], 0, 1)
    return ((2 * s ** 3 - 3 * s ** 2 + 1) * yk[i] + (s ** 3 - 2 * s ** 2 + s) * h[i] * m[i]
            + (3 * s ** 2 - 2 * s ** 3) * yk[i + 1] + (s ** 3 - s ** 2) * h[i] * m[i + 1])


def _matriz(clipe):
    t = np.array([p["t"] for p in clipe["poses"]], float)
    y = np.zeros((len(t), len(CURVAS)))
    for k, p in enumerate(clipe["poses"]):
        for j, angulos in p.items():
            if j != "t":
                for a, x in angulos.items():
                    y[k, COLUNA[j, a]] = x
    return t, y


def piscada(v):
    """De 0 a 1: quanto os dois olhos estão fechados, para bonecos que só piscam os dois juntos."""
    return float(max(v[COLUNA["olhos", "fecha"]], (v[COLUNA["olho_d", "fecha"]] + v[COLUNA["olho_e", "fecha"]]) / 2))


def rosto_de(v):
    """{(junta, ângulo): valor} só das curvas de rosto, como o face3d.py espera."""
    return {c: float(v[i]) for c, i in COLUNA.items() if c[0].split("_")[0] in ROSTO}


def tem_mao(clipe):
    """Lados ("d", "e") em que o clipe mexe nos dedos ou no punho."""
    return [l for l in "de" if any(any(abs(x) > 0.02 for x in p.get(f"{j}_{l}", {}).values()) for p in clipe["poses"] for j in MAOS)]


def tem_rosto(clipe):
    return any(j.split("_")[0] in ROSTO and any(abs(x) > 0.02 for x in a.values()) for p in clipe["poses"] for j, a in p.items() if j != "t")


def avaliar(clipe, t):
    """(len(t), curvas) nos instantes `t` (s). Fora da duração: repete se for ciclo, senão segura a ponta."""
    t = np.atleast_1d(np.asarray(t, float))
    tk, y = _matriz(clipe)
    dura = clipe["duracao_s"]
    return _hermite(tk, y, t % dura, dura) if clipe["ciclo"] else _hermite(tk, y, np.clip(t, 0, dura))


def poses_chave(v, fps, ciclo, tolerancia=5.0, por_segundo=18):
    """[pose] com os quadros que bastam para refazer `v` com erro de até `tolerancia` graus. Poucas poses = fácil de editar."""
    F = len(v)
    # altura do quadril: 5° de folga equivalem a 1,5 cm, senão o pulo sai com a gravidade errada
    peso = np.array([1.0 if j.split("_")[0] not in SEM_GRAUS else 300.0 if j == "quadril" else 40.0 for j, _ in CURVAS])
    dura = F / fps if ciclo else (F - 1) / fps
    ks = [0] if ciclo else [0, F - 1]
    t = np.arange(F) / fps
    maximo, longe = max(5, int(round(dura * por_segundo))), max(1, int(round(fps * 0.05)))
    while len(ks) < min(maximo, F):
        r = _hermite(t[ks], v[ks], t, dura if ciclo else None)
        erro = np.abs((r - v) * peso).max(1)
        for k in ks:                                                # poses coladas são ruído para quem edita
            erro[max(0, k - longe + 1):k + longe] = 0
        if erro.max() <= tolerancia:
            break
        ks = sorted([*ks, int(erro.argmax())])
    poses = []
    for k in ks:
        p = {"t": round(float(t[k]), 3)}
        for (j, a), i in COLUNA.items():
            x = round(float(v[k, i]), 3 if j == "quadril" else 2 if j.split("_")[0] in SEM_GRAUS else 0)
            if x:
                p.setdefault(j, {})[a] = x if j.split("_")[0] in SEM_GRAUS else int(x)
        poses.append(p)
    return poses, round(dura, 3)


def velocidade(clipe):
    """m/s (16 pixels de bloco = 1 m) em que o canto apoiado do pé não escorrega, ou 0 se as pernas não andam."""
    import solido
    n = max(30, int(round(clipe["duracao_s"] * 60)))
    _, v = solido.escorrega(avaliar(clipe, np.arange(n) * clipe["duracao_s"] / n), clipe["duracao_s"], 0.0)
    return round(max(0.0, v), 2)


# ---------------------------------------------------------------- arquivo

def conferir(clipe):
    """[erros] em português, com a pose e a junta. Lista vazia = clipe válido."""
    erros = [f"falta '{c}'" for c in ("nome", "descricao", "serve_para", "ciclo", "duracao_s", "poses") if c not in clipe]
    if erros:
        return erros
    if len(clipe["poses"]) < 1:
        return ["o clipe não tem poses"]
    ant = -1.0
    for n, p in enumerate(clipe["poses"]):
        t = p.get("t")
        if not isinstance(t, (int, float)) or t <= ant:
            erros.append(f"pose {n}: 't' falta ou não cresce")
            continue
        ant = t
        if t > clipe["duracao_s"] + 1e-6:
            erros.append(f"pose {n}: t={t} passa da duração {clipe['duracao_s']}")
        for j, angulos in p.items():
            if j == "t":
                continue
            if j not in JUNTAS:
                erros.append(f"pose {n}: junta '{j}' não existe; use {', '.join(JUNTAS)}")
                continue
            for a, x in angulos.items():
                lim = LIMITES[j.split("_")[0]].get(a)
                if not lim:
                    erros.append(f"pose {n}: {j} não tem '{a}'; use {', '.join(LIMITES[j.split('_')[0]])}")
                elif not lim[0] <= x <= lim[1]:
                    erros.append(f"pose {n}: {j}.{a} = {x} fora de {lim[0]} a {lim[1]}")
    return erros


def gravar(clipe, caminho):
    """Uma pose por linha: cabe na tela e dá para comparar versões."""
    cab = {k: v for k, v in clipe.items() if k != "poses"}
    texto = json.dumps({"formato": FORMATO, **{k: v for k, v in cab.items() if k != "formato"}}, ensure_ascii=False, indent=1)
    linhas = ",\n  ".join(json.dumps(p, ensure_ascii=False) for p in clipe["poses"])
    Path(caminho).write_text(texto[:-2] + ',\n "poses": [\n  ' + linhas + "\n ]\n}\n", encoding="utf-8")


def ler(caminho):
    clipe = json.loads(Path(caminho).read_text(encoding="utf-8"))
    erros = conferir(clipe)
    if erros:
        raise SystemExit(f"{caminho}:\n  " + "\n  ".join(erros))
    return clipe


def espelhar(clipe, nome=None):
    """O mesmo clipe trocando esquerda e direita."""
    novo = json.loads(json.dumps(clipe))
    novo["nome"] = nome or clipe["nome"] + "_espelhado"
    troca = lambda j: j[:-1] + {"d": "e", "e": "d"}[j[-1]] if j[-2:] in ("_d", "_e") else j
    novo["poses"] = []
    for p in clipe["poses"]:
        q = {"t": p["t"]}
        for j, a in p.items():
            if j != "t":
                q[troca(j)] = {k: -x if (j in ("coluna", "cabeca") and k != "inclina") or (j in ("quadril", "olhos") and k == "lado")
                               else x for k, x in a.items()}
        novo["poses"].append(q)
    return novo


# ---------------------------------------------------------------- da captura

PONTOS = {"coluna": (11, 12, 23, 24), "cabeca": (0, 7, 8), "braco_e": (11, 13), "braco_d": (12, 14), "cotovelo_e": (13, 15),
          "cotovelo_d": (14, 16), "perna_e": (23, 25), "perna_d": (24, 26), "joelho_e": (25, 27), "joelho_d": (26, 28)}


def nivelar(graus, tombo=0.0):
    """Rotação que leva os eixos de uma câmera apontada `graus` para baixo (x direita, y baixo, z longe) aos do piso.

    `graus` negativo = câmera olhando para cima. `tombo` = giro da câmera sobre a própria mira (ângulo holandês), com o sinal do
    `roll_deg` da VIA: positivo quando o "para baixo" do mundo aparece virado para a direita da imagem."""
    c, s = np.cos(np.radians(graus)), np.sin(np.radians(graus))
    ct, st = np.cos(np.radians(tombo)), np.sin(np.radians(tombo))
    return np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) @ np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])


def de_captura(npz, nome, descricao, serve_para, ciclo=False, forca=1.0, fonte="", virar_para_frente=True,
               inclinacao=0.0, desviar=True, maos=None, tombo=0.0, marcha=False, andar=None, perfil=False):
    """Captura do capturar.py (captura.npz) → clipe limpo.

    `inclinacao` = graus que a câmera aponta para baixo. Sem ela, quem foi filmado de cima sai deitado para trás.
    `tombo` = graus que ela está torta para o lado (ver `nivelar`).
    `perfil` = filmado de lado, qualquer movimento: pernas e pulo medidos na imagem (marcha.de_lado).
    `marcha` = quem foi filmado está andando: completa coxa e joelho no ritmo visto na imagem (marcha.py), com o `andar` medido de lado, se houver.
    `desviar` = afasta os membros que a captura pôs dentro do corpo."""
    import minecraft as mc
    fps = float(npz["fps"])
    nivel = nivelar(inclinacao, tombo)
    rot = mc.rotacoes(npz["pontos33"] @ nivel.T)
    F = len(rot)
    boca = npz["rosto_boca"] if "rosto_boca" in npz.files else np.full(F, np.nan)
    firme = None
    if "pontos_px" in npz.files and "tamanho" in npz.files:    # cabeça rígida pelas orelhas; sem isso, a malha do rosto, que só vale de frente
        import cabeca as cb
        vira = np.diag((-1.0, -1.0, 1.0))                     # eixos da câmera ↔ do boneco
        firme = cb.pelo_video(npz["pontos_px"], npz["tamanho"], np.stack([vira @ r["corpo"] @ vira for r in
                              (mc.rotacoes(npz["pontos33"]) if inclinacao or tombo else rot)]), npz["pesos"][:, 0] > 0,
                              (npz["cabeca_rede"], npz["cabeca_duvida"]) if "cabeca_rede" in npz.files else None, float(npz["fps"]))
    if firme is not None:
        giros = vira @ nivel @ firme[0] @ vira
        rot = mc.por_rosto([{**r, "cabeca": g} for r, g in zip(rot, giros)], np.zeros(F))
    elif "rosto_virar" in npz.files:
        rosto = mc.por_rosto(mc.rotacoes(npz["pontos33"]) if inclinacao or tombo else rot, np.zeros(F),
                             np.stack([npz[f"rosto_{n}"] for n in ("virar", "erguer", "tombar")], 1))
        mundo = np.diag((-1.0, -1.0, 1.0)) @ nivel @ np.diag((-1.0, -1.0, 1.0))       # a mesma conta nos eixos do boneco
        rot = [{**r, **{n: mundo @ q[n] for n in ("cabeca", "mandibula", "olho_d", "olho_e")}} for r, q in zip(rot, rosto)]
    pendulo = passadas = None
    if "pontos_px" in npz.files:                              # braços com corpo: osso que não estica, limite, peso e inércia (membros.py)
        import membros
        crus = mc.rotacoes(npz["pontos33"]) if inclinacao or tombo else rot
        antes = de_rotacoes(crus)
        do_braco = {l: [COLUNA[f"braco_{l}", a] for a in ("frente", "abre", "gira")] + [COLUNA[f"cotovelo_{l}", "dobra"]] for l in "de"}
        pendulo = membros.medir(npz["pontos_px"], npz["pesos"], np.stack([r["corpo"] for r in crus]), npz["pontos33"], fps,
                               {l: antes[:, c] for l, c in do_braco.items()})
        da_perna = {l: [COLUNA[f"perna_{l}", a] for a in ("frente", "abre", "gira")] + [COLUNA[f"joelho_{l}", "dobra"]] for l in "de"}
        bacia, olha = np.median([-r["corpo"][:, 2] for r in crus], axis=0) * (1, 0, 1), np.array([-r["corpo"][:, 2] for r in crus]) * (1, 0, 1)
        vai = np.linalg.norm(bacia) > 0.3 and np.percentile(olha @ (bacia / np.linalg.norm(bacia)) / np.maximum(np.linalg.norm(olha, axis=1), 1e-9), 10) > 0.5
        if vai and virar_para_frente and not marcha and not perfil:        # quem dá meia-volta não tem uma bacia só: fica o 3D do modelo
            import malha
            g = malha.giro_minimo(bacia, np.array([0, 0, -1.0]))
            soltas = de_rotacoes([{n: g @ q if n != "raiz" else q for n, q in r.items()} for r in crus])
            passadas = membros.medir(npz["pontos_px"], npz["pesos"], np.repeat(g.T[None], F, 0), npz["pontos33"], fps,
                                     {l: soltas[:, c] for l, c in da_perna.items()}, membros.PERNA)
    giro_camera = 0.0
    if virar_para_frente:                                     # o clipe olha para a frente do boneco, não para a câmera
        import malha
        f = np.median([-r["corpo"][:, 2] for r in rot], axis=0) * (1, 0, 1)
        if np.linalg.norm(f) > 0.3:
            giro_camera = float(np.degrees(np.arctan2(f[0], -f[2])))
            g = malha.giro_minimo(f, np.array([0, 0, -1.0]))
            rot = [{n: g @ m for n, m in r.items()} for r in rot]
            for r in rot:
                r["raiz"] = np.eye(3)
    w = npz["pesos"]
    pesos = {j: w[:, list(p)].min(1) for j, p in PONTOS.items()}
    if firme is not None:
        pesos["cabeca"] = (firme[1] > 0).astype(float)
    lisas = limpar_rotacoes(rot, pesos, fps, forca)
    v = de_rotacoes(lisas)
    if pendulo is not None:
        for l, c in do_braco.items():
            v[:, c] = pendulo[0][l]
    if passadas is not None:
        for l, c in da_perna.items():
            v[:, c] = passadas[0][l]
    v[:, COLUNA["boca", "abre"]], pesos["boca"] = np.nan_to_num(boca), np.isfinite(boca).astype(float)
    if "rosto_palpebra_e" in npz.files:
        olho = (npz["rosto_palpebra_e"] + npz["rosto_palpebra_d"]) / 2
        v[:, COLUNA["olhos", "fecha"]], pesos["olhos"] = np.nan_to_num(olho), np.isfinite(olho).astype(float)
    for (j, a), i in COLUNA.items():                            # expressão (expressao.py), quando o rosto deu para medir
        medida = f"rosto_expr_{j}.{a}"
        if medida in npz.files:
            x = npz[medida]
            v[:, i], pesos[j] = np.nan_to_num(x), np.isfinite(x).astype(float)
    if any(f"rosto_expr_olho_{l}.fecha" in npz.files for l in "de"):
        v[:, COLUNA["olhos", "fecha"]] = 0.0                    # cada pálpebra por si
    if maos:                                                    # dedos lidos à parte (maos.no_corpo)
        for i, x in maos[0].items():
            v[:, i] = x
        pesos.update(maos[1])
    limpo, conf, avisos = limpar(v, pesos, fps, forca)
    avisos += maos[2] if maos else []
    if "pernas_trocadas" in npz.files and npz["pernas_trocadas"].mean() > 0.08:
        avisos.append(f"imagem difícil (escuro, roupa larga ou borrão): em {npz['pernas_trocadas'].mean():.0%} dos quadros as pernas vieram com o lado "
                      "trocado e foram arrumadas. Nessas condições o joelho erra de 5 a 9° a mais: confira a olho")
    if firme is not None and firme[2]["medida"] < 0.95:
        avisos.append(f"cabeça fora do quadro em {1 - firme[2]['medida']:.0%} do tempo: ali o giro dela é completado, não medido")
    if firme is not None and firme[2]["escondida"] > 0.2:
        avisos.append(f"rosto virado para longe da câmera em {firme[2]['escondida']:.0%} do tempo: ali o giro da cabeça erra uns 25°")
    if firme is not None and not firme[2]["tem_reto"]:
        avisos.append("cabeça sem um instante de rosto à vista para servir de referência: subir e descer dela sai menor que o real (comece o vídeo olhando 1 s para a câmera)")
    inicio, ritmo = 0, None
    if perfil:
        import marcha as mr
        medido, novos = mr.de_lado(npz["pontos_px"], fps)
        for c, y in medido.items():
            limpo[:, COLUNA[c]] = np.clip(y, *LIMITES[c[0].split("_")[0]][c[1]])
        for l in "de":
            for a in ("abre", "gira"):
                limpo[:, COLUNA[f"perna_{l}", a]] = 0.0
        avisos = [a for a in avisos if not a.startswith(("perna_", "joelho_"))] + novos
        if medido["quadril", "sobe"].any():                       # no pulo os dois braços sobem juntos
            for l, o in ("de", "ed"):
                if conf[f"braco_{l}"] == 0 and conf[f"braco_{o}"] > 0:
                    for j in ("braco", "cotovelo"):
                        for a in LIMITES[j]:
                            limpo[:, COLUNA[f"{j}_{l}", a]] = limpo[:, COLUNA[f"{j}_{o}", a]]
                    avisos = [a for a in avisos if not a.startswith((f"braco_{l}", f"cotovelo_{l}"))]
                    avisos.append(f"braco_{l} e cotovelo_{l}: tapados pelo corpo; completados iguais ao outro braço, por ser um pulo")
        conf.update({f"{j}_{l}": max(conf[f"{j}_{l}"], 0.5) for j in ("perna", "joelho") for l in "de"})
    if marcha:
        import marcha as mr
        ritmo = mr.achar(npz["pontos_px"], fps, npz["tamanho"] if "tamanho" in npz.files else None)
        if ritmo["vista"] == "de lado" and not andar:
            andar = mr.deste_video(npz["pontos_px"], fps, npz["tamanho"])
        limpo, novos = mr.aplicar(limpo, ritmo, fps, andar)
        if not (andar and "d" in andar):
            conf.update({f"{j}_{l}": 0.0 for j in ("perna", "joelho") for l in "de"})      # foram completadas: nada aqui é medida
        avisos = [a for a in avisos if not a.startswith("braco_") and not a.startswith("cotovelo_")] if (completos := mr.balancar(limpo, conf, ritmo, fps)) else avisos
        avisos += novos + completos
    if ciclo:
        limpo, inicio = fechar_ciclo(limpo, fps, quadros=int(round(ritmo["periodo_s"] * fps)) if ritmo else None)
        for (j, a), i in COLUNA.items():
            limpo[:, i] = np.clip(limpo[:, i], *LIMITES[j.split("_")[0]][a])
    if ritmo and ciclo and not completos:                                          # de lado o corpo tapa um braço: ele faz o do outro, meia passada depois
        for l, o in ("de", "ed"):
            if conf[f"braco_{l}"] == 0 and conf[f"braco_{o}"] > 0:
                for j in ("braco", "cotovelo"):
                    for a in LIMITES[j]:
                        limpo[:, COLUNA[f"{j}_{l}", a]] = np.roll(limpo[:, COLUNA[f"{j}_{o}", a]], len(limpo) // 2)
                avisos = [a for a in avisos if not a.startswith((f"braco_{l}", f"cotovelo_{l}"))]
                avisos.append(f"braco_{l} e cotovelo_{l}: tapados pelo corpo; completados com o outro braço, meia passada depois")
    if ritmo and ciclo:                                          # pé apoiado não desliza: a velocidade sai das próprias pernas
        import solido
        vel = solido.escorrega(limpo, len(limpo) / fps, 0.0)[1]
        limpo = solido.prender_pes(limpo, len(limpo) / fps, vel)
    if desviar:
        import solido
        limpo, mexeu = solido.afastar(limpo, fps, ciclo)
        avisos += [f"{a} entrava {x * 6.25:.0f} cm em {b}; o membro foi afastado" for (a, b), (x, _) in mexeu.items() if x > 1]
    poses, dura = poses_chave(limpo, fps, ciclo)
    clipe = {"formato": FORMATO, "nome": nome, "descricao": descricao, "serve_para": list(serve_para), "ciclo": bool(ciclo),
             "duracao_s": dura, "fonte": fonte, "estimativa": True,
             "origem": {"quadro": inicio, "quadros": len(limpo) - (not ciclo), "giro_camera": round(giro_camera, 1)},
             "confianca": {j: conf[j] for j in PONTOS}, "avisos": avisos,
             "tremor_graus": {"video": round(tremor(rot, fps), 1)}, **({"marcha": ritmo} if ritmo else {}), "poses": poses}
    pronto = [para_rotacoes(x)[0] for x in avaliar(clipe, np.arange(0, dura, 1 / fps))]
    clipe["tremor_graus"]["clipe"] = round(tremor(pronto, fps), 1)
    clipe["velocidade_m_s"] = velocidade(clipe) if ciclo else 0.0
    return clipe, rot, limpo


def de_curvas(v, fps, nome, descricao, serve_para, ciclo=False, forca=1.0, fonte="", pesos=None, avisos=(), minimo_s=0.5):
    """Curvas já em ângulos com nome (blocos.py, rosto_blocos.py) → clipe limpo. `pesos` = {junta: (F,)}, 0 = não medido."""
    import solido
    pesos = {j: np.ones(len(v)) for j in JUNTAS} | (pesos or {})
    v = np.array(v, float)
    for (j, _), i in COLUNA.items():
        if j.split("_")[0] not in ROSTO | MAOS:
            v[:, i] = alisar(v[:, i], pesos[j], CORTE_HZ[j.split("_")[0]] / forca, fps)
    limpo, _, novos = limpar(v, pesos, fps, forca)
    inicio = 0
    if ciclo:
        limpo, inicio = fechar_ciclo(limpo, fps, minimo_s)
        for (j, a), i in COLUNA.items():
            limpo[:, i] = np.clip(limpo[:, i], *LIMITES[j.split("_")[0]][a])
    limpo, mexeu = solido.afastar(limpo, fps, ciclo)
    avisos = [*avisos, *novos] + [f"{a} entrava {x * 6.25:.0f} cm em {b}; o membro foi afastado" for (a, b), (x, _) in mexeu.items() if x > 1]
    poses, dura = poses_chave(limpo, fps, ciclo)
    clipe = {"formato": FORMATO, "nome": nome, "descricao": descricao, "serve_para": list(serve_para), "ciclo": bool(ciclo), "duracao_s": dura,
             "fonte": fonte, "estimativa": True, "origem": {"quadro": inicio, "quadros": len(limpo) - (not ciclo)}, "avisos": avisos, "poses": poses}
    clipe["velocidade_m_s"] = velocidade(clipe) if ciclo else 0.0
    return clipe


def fechar_ciclo(v, fps, minimo_s=0.5, quadros=None):
    """(ciclo, quadro em que ele começa): o pedaço de `v` cujas pontas mais se parecem (em pose e velocidade), com a sobra espalhada pelo ciclo todo.
    `quadros` = o tamanho do ciclo, quando já se sabe."""
    F, m = len(v), 3
    minimo = max(8, min(int(minimo_s * fps), F - m - 1))
    corpo = [i for (j, _), i in COLUNA.items() if j.split("_")[0] not in SEM_GRAUS]
    melhor = None
    for i in range(0, F - (quadros or minimo) - m):
        for k in ([i + quadros] if quadros and i + quadros < F - m else [] if quadros else range(i + minimo, F - m)):
            erro = np.sqrt(((v[i:i + m, corpo] - v[k:k + m, corpo]) ** 2).mean()) * (1 + 0.3 * (1 - (k - i) / F))
            if melhor is None or erro < melhor[0]:
                melhor = (erro, i, k)
    if melhor is None:
        return v, 0
    _, i, k = melhor
    novo = v[i:k].copy()
    return novo - np.linspace(0, 1, k - i, endpoint=False)[:, None] * (v[k] - v[i]), i
