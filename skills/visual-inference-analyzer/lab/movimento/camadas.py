"""Várias ações ao mesmo tempo: as pernas correm, o braço mostra o relógio, a cabeça olha para ele e o corpo respira.

Uma receita é um .json no banco, e vira um clipe comum na hora de usar (mesmo nome, mesma árvore):

    {"nome": "correr_olhando_relogio", "descricao": "...", "serve_para": ["correr"], "base": "correr", "voltas": 7,
     "camadas": [{"gesto": "olhar_relogio", "em_s": 1.2, "olhar_para": "mao_e"}], "respira_por_min": 40}

O que o corpo faz sozinho, e por isso a receita não precisa dizer:
    gancho      o gesto começa quando o braço já vem vindo para a frente, perto de `em_s`
    passagem    entra e sai aos poucos; a cabeça chega depois da mão e volta antes
    balanço     o braço do gesto continua sentindo a corrida (`solto`, 0.15 = 15% do balanço que ele teria)
    compensação um braço parado não cancela mais o giro das pernas: o tronco gira mais e o outro braço balança mais
    espaço      se o braço atravessar o corpo, ele desvia (solido.py)
"""
import numpy as np

import clipe as cl

FPS = 30
RITMO_DO_GESTO = 280.0    # graus/s, em média, para levar a mão até o gesto sem pressa
TRONCO_COMPENSA, BRACO_COMPENSA = 0.35, 0.15      # escolha de animação, não medida
CABECA_FAZ = 0.65         # do caminho até o alvo; os olhos fazem o resto, como em gente (fração escolhida, não medida)
MAO = {"mao_d": ("antebraco_d", (6, 12, 0)), "mao_e": ("antebraco_e", (-6, 12, 0))}


def e_receita(d):
    return "base" in d and "camadas" in d


def conferir(receita, banco):
    erros = [f"falta '{c}'" for c in ("nome", "descricao", "serve_para", "base", "camadas") if c not in receita]
    if erros:
        return erros
    if receita["base"] not in banco:
        erros.append(f"a base '{receita['base']}' não está no banco")
    for n, c in enumerate(receita["camadas"]):
        if c.get("gesto") not in banco:
            erros.append(f"camada {n}: o gesto '{c.get('gesto')}' não está no banco")
        elif banco[c["gesto"]]["ciclo"] and "dura_s" not in c:
            erros.append(f"camada {n}: '{c['gesto']}' é ciclo; diga 'dura_s'")
        o = c.get("olhar_para")
        if o is not None and not (len(o) == 3 if isinstance(o, list) else o in MAO):
            erros.append(f"camada {n}: 'olhar_para' é mao_d, mao_e ou [direita, altura, frente] em metros")
        erros += [f"camada {n}: a parte '{p}' não existe" for p in c.get("partes", ()) if p not in cl.JUNTAS]
        erros += [f"camada {n}: '{k}' não existe" for k in c if k not in
                  ("gesto", "em_s", "dura_s", "partes", "olhar_para", "lado", "entra_s", "sai_s", "solto")]
    return erros


def _rampa(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _peso(t, dura, entra, sai, chega_depois=0.0, volta_antes=0.0):
    return float(_rampa((t - chega_depois) / entra) * _rampa((dura - volta_antes - t) / sai))


def _gancho(base, junta, em, total):
    """O instante perto de `em` em que o braço da base vem para a frente mais depressa; `em` se ele não balança."""
    if not junta or not base["ciclo"]:
        return em
    d = base["duracao_s"]
    t = em + np.linspace(-d / 2, d / 2, 41)
    f = cl.avaliar(base, t)[:, cl.COLUNA[junta, "frente"]]
    if np.ptp(f) < 10:
        return em
    return float(t[np.gradient(f).argmax()] % total)


def mirar(rot, desl, alvo):
    """Rotação da cabeça em relação ao tronco para olhar `alvo` ("mao_e" ou ponto em metros), até onde o pescoço vai."""
    import minecraft as mc
    P = mc.montar(rot, desl)
    olhos = P["cabeca"][1] + P["corpo"][0] @ (0, 4.0, -3.0)
    if isinstance(alvo, str):
        osso, p = MAO[alvo]
        r, pivo = P[osso]
        ponto = pivo + r @ (np.array(p, float) - mc.OSSOS[osso][1])
    else:
        ponto = np.array([alvo[0], alvo[1], -alvo[2]]) * 16.0
    u = P["corpo"][0].T @ (ponto - olhos)
    u /= max(np.linalg.norm(u), 1e-9)
    lim = cl.LIMITES["cabeca"]
    gira = np.clip(CABECA_FAZ * np.degrees(np.arctan2(-u[0], -u[2])), *lim["gira"])
    inclina = np.clip(CABECA_FAZ * np.degrees(np.arcsin(-u[1])), -30, 32)
    return mc.de_euler((-inclina, gira, 0))


def compor(receita, banco, desviar=True):
    """Receita → clipe comum, com uma pose por quadro."""
    import esqueleto
    import minecraft as mc
    erros = conferir(receita, banco)
    if erros:
        raise SystemExit(f"{receita.get('nome', 'receita')}:\n  " + "\n  ".join(erros))
    base = banco[receita["base"]]
    total = base["duracao_s"] * receita.get("voltas", 1)
    F = int(round(total * FPS))
    tempos = np.arange(F) * total / F
    vb = cl.avaliar(base, tempos)
    if base["ciclo"] and base.get("velocidade_m_s", 0) > 0.05:      # o pé preso vem antes: o gesto não mexe nas pernas
        import solido
        n = int(round(base["duracao_s"] * 60))
        um = solido.prender_pes(cl.avaliar(base, np.arange(n) * base["duracao_s"] / n), base["duracao_s"], base["velocidade_m_s"])
        fase = (tempos / base["duracao_s"]) % 1.0 * n
        vb = np.stack([np.interp(fase, np.arange(n + 1), np.append(um[:, i], um[0, i])) for i in range(um.shape[1])], 1)
    meio = vb.mean(0)
    camadas = []
    for c in receita["camadas"]:
        g = banco[c["gesto"]]
        if c.get("lado") and not any(j.endswith(f"_{c['lado']}") for p in g["poses"] for j in p):
            g = cl.espelhar(g)
        partes = c.get("partes") or sorted({j for p in g["poses"] for j, a in p.items() if j != "t" and any(a.values())})
        bracos = [p[-1] for p in partes if p.startswith("braco")]
        dura = c.get("dura_s", g["duracao_s"])
        if dura > total:
            raise SystemExit(f"{receita['nome']}: o gesto dura {dura} s e a ação só {total:.2f} s; aumente 'voltas'")
        em = _gancho(base, f"braco_{bracos[0]}" if bracos else None, c.get("em_s", 0.0), total)
        # levantar o braço leva tempo: a entrada e a saída crescem com a distância que ele tem de percorrer
        c = dict(c)
        so_rosto = all(p.split("_")[0] in cl.ROSTO or p == "cabeca" for p in partes)       # rosto reage sem aviso: susto é brusco
        for chave, tb, tg, minimo in (("entra_s", em, 0.0, 0.06 if so_rosto else 0.25), ("sai_s", em + dura, dura, 0.3)):
            a, b = (cl.para_rotacoes(cl.avaliar(x, y)[0])[0] for x, y in ((base, tb), (g, tg)))
            longe = max([np.degrees(np.arccos(np.clip((a[f"antebraco_{l}"] @ (0, -1, 0)) @ (b[f"antebraco_{l}"] @ (0, -1, 0)), -1, 1)))
                         for l in bracos], default=0.0)
            c.setdefault(chave, max(minimo, round(longe / RITMO_DO_GESTO, 2)))
        camadas.append((c, g, partes, bracos, dura, em))

    poses, outras, mexe = [], vb.copy(), set()
    for k, t in enumerate(tempos):
        v, ativos = vb[k].copy(), []
        for c, g, partes, bracos, dura, em in camadas:
            tg = (t - em) % total if base["ciclo"] else t - em
            if 0 <= tg < dura:
                ativos.append((c, g, partes, bracos, dura, tg, _peso(tg, dura, c.get("entra_s", 0.25), c.get("sai_s", 0.3))))
        presos = {l: max([w for *_, b, _, _, w in ativos if l in b], default=0.0) for l in "de"}
        so_um = abs(presos["d"] - presos["e"])
        i = cl.COLUNA["coluna", "gira"]
        v[i] += TRONCO_COMPENSA * so_um * (v[i] - meio[i])
        for l in "de":
            i = cl.COLUNA[f"braco_{l}", "frente"]
            v[i] += BRACO_COMPENSA * max(0.0, so_um - presos[l]) * (v[i] - meio[i])
        r, d = cl.para_rotacoes(v)
        pai = {n: mc.OSSOS[n][0] for n in r}
        L = {n: r[pai[n]].T @ r[n] if pai[n] else r[n] for n in r}
        for c, g, partes, bracos, dura, tg, w in ativos:
            vg = cl.avaliar(g, tg)[0]
            rg, _ = cl.para_rotacoes(vg)
            lg = lambda n: rg[pai[n]].T @ rg[n]
            for p in partes:
                j, l = p.split("_")[0], p[-1]
                if p in ("coluna", "cabeca"):                       # soma: o corpo já estava inclinado e continua
                    n = "corpo" if p == "coluna" else p
                    L[n] = L[n] @ esqueleto._slerp(np.eye(3), lg(n), w)
                elif j in ("braco", "perna"):
                    n = f"{'braco' if j == 'braco' else 'coxa'}_{l}"
                    i = cl.COLUNA[p, "frente"]
                    balanco = mc.de_euler((c.get("solto", 0.15) * (vb[k, i] - meio[i]), 0, 0))
                    L[n] = esqueleto._slerp(L[n], balanco @ lg(n), w)
                    mexe.add((j, l))
                elif j in ("cotovelo", "joelho"):
                    n = f"{'antebraco' if j == 'cotovelo' else 'canela'}_{l}"
                    L[n] = esqueleto._slerp(L[n], lg(n), w)
                else:                                               # boca, olhos, dedos, punho
                    for a in cl.LIMITES[j]:
                        i = cl.COLUNA[p, a]
                        outras[k, i] += w * (vg[i] - outras[k, i])

        def globais():
            R = {"raiz": np.eye(3)}
            for n in mc.OSSOS:
                if pai.get(n):
                    R[n] = R[pai[n]] @ L[n]
            return R
        for c, g, partes, bracos, dura, tg, w in ativos:
            if c.get("olhar_para") is not None:
                entra, sai = c.get("entra_s", 0.25), c.get("sai_s", 0.3)
                wc = _peso(tg, dura, entra, sai, 0.5 * entra, 0.5 * sai)
                L["cabeca"] = esqueleto._slerp(L["cabeca"], mirar(globais(), d, c["olhar_para"]), wc)
        poses.append(globais())
    v = cl.de_rotacoes(poses)
    for (j, a), i in cl.COLUNA.items():
        if j.split("_")[0] in cl.SEM_GRAUS | cl.MAOS:
            v[:, i] = outras[:, i]
        v[:, i] = np.clip(v[:, i], *cl.LIMITES[j.split("_")[0]][a])
    if receita.get("respira_por_min"):                              # número inteiro de respirações: o ciclo fecha
        n = max(1, round(receita["respira_por_min"] * total / 60))
        ar = np.sin(2 * np.pi * n * tempos / total)
        v[:, cl.COLUNA["coluna", "inclina"]] -= 1.5 * ar
        for l in "de":
            v[:, cl.COLUNA[f"braco_{l}", "abre"]] += 1.2 * ar
    if desviar and mexe:
        import solido
        v, _ = solido.afastar(v, FPS, base["ciclo"], mexe)
    lista = []
    for k, t in enumerate(tempos):
        p = {"t": round(float(t), 4)}
        for (j, a), i in cl.COLUNA.items():
            x = round(float(v[k, i]), 3 if j.split("_")[0] in cl.SEM_GRAUS else 1)
            if x:
                p.setdefault(j, {})[a] = x
        lista.append(p)
    return {"formato": cl.FORMATO, "nome": receita["nome"], "descricao": receita["descricao"], "serve_para": receita["serve_para"],
            "ciclo": base["ciclo"], "duracao_s": round(total, 4), "velocidade_m_s": base.get("velocidade_m_s", 0.0),
            "fonte": f"receita: {receita['base']} + " + " + ".join(c["gesto"] for c in receita["camadas"]),
            "composto": True, "voltas": receita.get("voltas", 1), "poses": lista}
