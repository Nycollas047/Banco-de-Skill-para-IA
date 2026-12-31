"""Confere se o movimento que vai para o jogo tem lógica. Só mede e avisa; não muda nada. EXPERIMENTAL.

Como as partes se encaixam:
    varios.py (correções) → coerencia.medir() → "coerencia" no JSON e um aviso na tela

A imagem (pontos 2D) e o 3D são comparados entre si: num corpo visto de frente ou de costas, o pé que está mais
baixo na tela é o que está mais perto da câmera. Se o 3D não acompanha, a profundidade é suspeita. Um aviso quer
dizer "olhe este trecho", nunca "está errado": um golpe, um passo cruzado ou um salto também disparam.
"""
import numpy as np

SALTO = 0.15         # metros: profundidade do pé contra a mediana dos quadros vizinhos
ACORDO_MINIMO = 0.3  # correlação de postos entre a alternância na tela e na profundidade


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
        sinal = np.array([1.0 if vistas[ks[i]] == "costas" else -1.0 for i in visto])
        fundo = -sinal * (z[visto, 27] - z[visto, 28])            # de costas, mais perto = mais atrás = z menor
        if np.ptp(tela) > 0 and np.ptp(fundo) > 0:
            saida["acordo_tela_3d"] = round(float(np.corrcoef(_postos(tela), _postos(fundo))[0, 1]), 2)
    return saida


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
