"""Os números de um clipe: velocidade, passo, escorregão, mãos, e o que foge do que um corpo faz. Só mede; não muda nada.

Metros do jogo (16 pixels de bloco = 1 m; a perna do boneco tem 0,75 m). Não são metros da pessoa filmada.
"""
import numpy as np

import clipe as cl

G = 9.81
MAO_RAPIDA = 12.0               # m/s: um soco de boxeador fica por volta de 10; acima disto é exagero de propósito ou erro


def medir(clipe, fps=60):
    import minecraft as mc
    import solido
    dura, ciclo = clipe["duracao_s"], clipe["ciclo"]
    n = max(8, int(round(dura * fps)))
    t = np.arange(n) * dura / n
    dt = dura / n
    v = cl.avaliar(clipe, t)
    pes, maos = np.zeros((n, 2, 3)), np.zeros((n, 2, 3))
    for k, x in enumerate(v):
        P = mc.montar(*cl.para_rotacoes(x))
        for i, l in enumerate("de"):
            c = mc.cantos(P, f"canela_{l}")
            pes[k, i] = (*c.mean(0)[[0]], c[:, 1].min(), c.mean(0)[2])
            maos[k, i] = mc.cantos(P, f"antebraco_{l}")[[0, 1, 4, 5]].mean(0)
    pes, maos = pes / 16, maos / 16
    dif = (lambda a: (np.roll(a, -1, 0) - a) / dt) if ciclo else (lambda a: np.diff(a, axis=0) / dt)
    vel = float(clipe.get("velocidade_m_s") or 0.0)
    r = {"velocidade_m_s": vel, "mao_mais_rapida_m_s": round(float(np.linalg.norm(dif(maos), axis=2).max()), 1)}
    corpo = [i for (j, _), i in cl.COLUNA.items() if j.split("_")[0] in ("braco", "cotovelo", "perna", "joelho", "coluna", "cabeca")]
    giro = np.abs(dif(v[:, corpo]))
    pior = np.unravel_index(giro.argmax(), giro.shape)
    nome = list(cl.COLUNA)[corpo[pior[1]]]
    r["giro_mais_rapido"] = {"junta": ".".join(nome), "graus_s": round(float(giro.max())), "t": round(float(t[pior[0]]), 2)}
    avisos = []
    if vel > 0.05:
        voltas = clipe.get("voltas", 1)                                # passadas (dois passos) dentro do clipe
        r["passos_por_minuto"] = round(2 * voltas / dura * 60)
        r["passada_m"] = round(vel * dura / voltas, 2)               # dois passos
        apoio = pes[:, :, 1] < 0.03
        r["escorrega_cm_por_passo"], _ = solido.escorrega(v, dura, vel)
        if r["escorrega_cm_por_passo"] is not None:
            r["escorrega_cm_por_passo"] = round(r["escorrega_cm_por_passo"] / voltas, 1)
        r["no_ar"] = round(float((~apoio.any(1)).mean()), 2)
        r["froude"] = round(vel ** 2 / (G * mc.PERNA / 16), 2)        # v²/(g·perna): de andar para correr perto de 0,5
        if r["froude"] > 0.7 and r["no_ar"] < 0.02:
            avisos.append("rápido demais para andar: nessa velocidade um corpo já corre (tem instante no ar)")
        if r["froude"] < 0.3 and r["no_ar"] > 0.1:
            avisos.append("tem voo de corrida numa velocidade de passeio: vai parecer flutuar")
        if (r["escorrega_cm_por_passo"] or 0) > 6:
            avisos.append(f"o pé apoiado escorrega {r['escorrega_cm_por_passo']} cm por passo")
    if r["mao_mais_rapida_m_s"] > MAO_RAPIDA:
        avisos.append(f"mão a {r['mao_mais_rapida_m_s']} m/s, mais que um soco de boxeador (uns 10): exagero de propósito ou erro de captura?")
    r["atravessa"] = {f"{a} × {b}": {"cm": round(x * 6.25, 1), "t": q} for (a, b), (x, q) in solido.conferir(clipe).items()}
    avisos += [f"{p}: um entra {x['cm']} cm no outro em {x['t']} s" for p, x in r["atravessa"].items()]
    r["avisos"] = avisos
    return r


def em_texto(nome, r):
    l = [f"{nome}: {r['velocidade_m_s']} m/s · mão até {r['mao_mais_rapida_m_s']} m/s · giro até {r['giro_mais_rapido']['graus_s']}°/s "
         f"({r['giro_mais_rapido']['junta']})"]
    if "passada_m" in r:
        l.append(f"  {r['passos_por_minuto']} passos/min · passada {r['passada_m']} m · no ar {r['no_ar']:.0%} do tempo · "
                 f"pé escorrega {r['escorrega_cm_por_passo']} cm por passo · Froude {r['froude']}")
    return "\n".join(l + [f"  atenção: {a}" for a in r["avisos"]])
