"""Confere se o movimento que vai para o jogo tem lógica. Só mede e avisa; não muda nada. EXPERIMENTAL.

Como as partes se encaixam:
    varios.py (correções) → coerencia.medir() → "coerencia" no JSON e um aviso na tela

A imagem (pontos 2D) e o 3D são comparados entre si: num corpo visto de frente ou de costas, o pé que está mais
baixo na tela é o que está mais perto da câmera (no 3D do modelo, z menor, para qualquer lado que a pessoa olhe).
Se o 3D não acompanha, a profundidade é suspeita. Um aviso quer
dizer "olhe este trecho", nunca "está errado": um golpe, um passo cruzado ou um salto também disparam.
"""
import numpy as np

import chao

SALTO = 0.15         # metros: profundidade do pé contra a mediana dos quadros vizinhos
ACORDO_MINIMO = 0.3  # correlação de postos entre a alternância na tela e na profundidade
PES = ((29, 31), (30, 32))  # calcanhar e ponta de cada pé
PASSO = 0.10         # metros: acima disto a grade diz com folga qual pé está à frente


def _postos(a):
    return np.argsort(np.argsort(a)).astype(float)


def medir(trilha, vistas, novos=None):
    """Sinais de movimento sem lógica numa trilha. `vistas` = {quadro: "costas", "frente" ou None}.

    `novos` = quadros que não repetem o anterior (os repetidos ficam fora). Devolve None com menos de 10 quadros.
    """
    ks = [k for k in sorted(trilha) if novos is None or k in novos]
    if len(ks) < 10:
        return None
    mundo = np.array([np.asarray(trilha[k]["mundo"])[:33] for k in ks], float)
    pontos = np.array([np.asarray(trilha[k]["pontos"])[:33, :2] for k in ks], float)
    z = mundo[:, :, 2] - mundo[:, [23, 24], 2].mean(1, keepdims=True)
    cruzadas, saltos = [], []
    for i, k in enumerate(ks):
        vista = vistas.get(k)
        if vista and (1 if vista == "costas" else -1) * (pontos[i, 27, 0] - pontos[i, 28, 0]) > 0:
            cruzadas.append(k)
        viz = slice(max(0, i - 4), i + 5)
        if any(abs(z[i, j] - np.median(z[viz, j])) > SALTO for j in (27, 28)):
            saltos.append(k)
    saida = {"quadros_medidos": len(ks), "pernas_cruzadas": cruzadas, "saltos_de_profundidade": saltos,
             "acordo_tela_3d": None}
    visto = [i for i, k in enumerate(ks) if vistas.get(k)]
    if len(visto) >= 30:
        tela = pontos[visto, 27, 1] - pontos[visto, 28, 1]        # y cresce para baixo: mais baixo = mais perto
        fundo = z[visto, 28] - z[visto, 27]                      # positivo = tornozelo 27 mais perto (z menor)
        if np.ptp(tela) > 0 and np.ptp(fundo) > 0:
            saida["acordo_tela_3d"] = round(float(np.corrcoef(_postos(tela), _postos(fundo))[0, 1]), 2)
    return saida


def contra_o_chao(trilha, quadros, grades):
    """Confere a profundidade dos pés do modelo contra a grade do piso, que não depende do 3D. Só mede.

    `quadros` = os quadros com os dois pés apoiados; `grades` = {quadro: (câmera, matriz)} do chao.preparar.
    Vale o que vale a premissa: pé no piso (calcanhar erguido entorta) e escala vinda da altura declarada.
    Devolve None com menos de 10 quadros utilizáveis.
    """
    piso, modelo = [], []
    for k in quadros:
        if k not in trilha or k not in grades:
            continue
        r, (camera, matriz) = trilha[k], grades[k]
        p = np.asarray(r["pontos"], float)[:, :2]
        d = [camera.distancia(chao.transferir(np.linalg.inv(matriz), p[list(pe)].mean(0))) for pe in PES]
        if None in d or min(np.asarray(r["visivel"])[list(PES[0] + PES[1])]) < 0.5:
            continue
        z = np.asarray(r["mundo"], float)[:, 2]
        piso.append(d[0] - d[1])
        modelo.append(z[list(PES[0])].mean() - z[list(PES[1])].mean())
    if len(piso) < 10:
        return None
    piso, modelo = np.array(piso), np.array(modelo)
    separados = np.abs(piso) > PASSO
    return {"quadros": len(piso), "erro_mediano_m": round(float(np.median(np.abs(modelo - piso))), 3),
            "um_pe_a_frente": int(separados.sum()),
            "lado_certo": int((np.sign(modelo) == np.sign(piso))[separados].sum())}


def resumo_chao(nome, m):
    """A linha da conferência contra o piso, ou None."""
    if not m:
        return None
    linha = f"  pés contra a grade {nome}: erro mediano {m['erro_mediano_m'] * 100:.0f} cm em {m['quadros']} quadros"
    if m["um_pe_a_frente"]:
        linha += f"; pé da frente certo em {m['lado_certo']} de {m['um_pe_a_frente']}"
    return linha


def resumo(nome, m):
    """Uma linha para a tela, ou None quando nada chama atenção."""
    if not m:
        return None
    avisos = []
    if m["pernas_cruzadas"]:
        avisos.append(f"pernas cruzadas em {len(m['pernas_cruzadas'])} quadros")
    if m["saltos_de_profundidade"]:
        avisos.append(f"pé pulando na profundidade em {len(m['saltos_de_profundidade'])}")
    if m["acordo_tela_3d"] is not None and m["acordo_tela_3d"] < ACORDO_MINIMO:
        avisos.append(f"3D não acompanha a alternância da tela ({m['acordo_tela_3d']:+.2f})")
    return f"  coerência {nome}: " + "; ".join(avisos) if avisos else None
