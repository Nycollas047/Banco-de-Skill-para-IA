"""O corpo provável a partir de cabeça, mãos e pés. EXPERIMENTAL e sempre INFERIDO.

Como as partes se encaixam:
    olho (câmera) + direção do olhar ─► pescoço e ombros
    punhos ────────► se o braço não alcança, o tronco vai junto ─► cotovelos (dois ossos)
    tornozelos ────► inclinação do tronco que deixa as pernas alcançarem ─► quadril e joelhos

Várias posturas levam mãos e pés ao mesmo lugar, então isto é uma escolha plausível, não uma medida. Quanto ela
erra é conferido escondendo o corpo de um vídeo em terceira pessoa (`comparar_com_referencia`); a referência lá é a
estimativa do modelo de pose, não a verdade.

Coordenadas em metros, alinhadas com a gravidade: x para a direita da imagem, y para baixo, z para a frente.
Sem a mão não há braço; sem o pé não há perna: nada é desenhado a partir do nada.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # os módulos atuais ficam na pasta de cima
import numpy as np

# proporções de um adulto de ~1,75 m (suposição declarada, não medida no vídeo)
OLHO_PESCOCO_BAIXO, OLHO_PESCOCO_ATRAS = 0.22, 0.07
MEIO_OMBRO, BRACO, ANTEBRACO = 0.18, 0.29, 0.26
TRONCO, MEIO_QUADRIL, COXA, CANELA = 0.50, 0.10, 0.42, 0.42
INCLINACAO_NORMAL = np.radians(10)
INCLINACOES = np.radians(np.arange(-50, 91, 2))
BAIXO = np.array([0.0, 1.0, 0.0])
LADOS = (("esq", -1.0), ("dir", 1.0))
JUNTAS = ("pescoco", "ombro", "cotovelo", "quadril", "joelho")


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def dois_ossos(raiz, alvo, a, b, polo):
    """Junta do meio (cotovelo, joelho) entre `raiz` e `alvo`, dobrada para o lado de `polo`."""
    v = alvo - raiz
    d = float(np.clip(np.linalg.norm(v), abs(a - b) + 1e-4, a + b - 1e-4))
    u = _unit(v)
    ao_longo = (a * a - b * b + d * d) / (2 * d)
    lado = _unit(polo - u * np.dot(polo, u))
    return raiz + u * ao_longo + lado * np.sqrt(max(a * a - ao_longo * ao_longo, 0.0))


def inferir(olho, frente, maos, pes):
    """`olho` (3,), `frente` = direção do olhar, `maos`/`pes` = {"esq"/"dir": (3,)} só com o que se vê.

    Devolve {junta: (3,)}. Nomes como "cotovelo_esq"; o que não dá para inferir fica fora.
    """
    olho = np.asarray(olho, float)
    frente = _unit(np.asarray(frente, float) * [1, 0, 1])
    direita = np.cross(BAIXO, frente)
    pescoco = olho + BAIXO * OLHO_PESCOCO_BAIXO - frente * OLHO_PESCOCO_ATRAS
    sobra = []
    for lado, s in LADOS:
        if lado in maos:
            v = np.asarray(maos[lado], float) - (pescoco + direita * s * MEIO_OMBRO)
            falta = np.linalg.norm(v) - 0.98 * (BRACO + ANTEBRACO)
            if falta > 0:
                sobra.append(_unit(v) * falta)
    if sobra:
        puxao = np.mean(sobra, axis=0)
        pescoco = pescoco + puxao * min(1.0, 0.30 / max(np.linalg.norm(puxao), 1e-9))

    def custo(t):
        quadril = pescoco + TRONCO * (np.cos(t) * BAIXO - np.sin(t) * frente)
        c = (t - INCLINACAO_NORMAL) ** 2
        for lado, s in LADOS:
            if lado in pes:
                longe = np.linalg.norm(np.asarray(pes[lado], float) - (quadril + direita * s * MEIO_QUADRIL))
                c += 200 * max(0.0, longe - 0.99 * (COXA + CANELA)) ** 2
        return c

    t = min(INCLINACOES, key=custo)
    quadril = pescoco + TRONCO * (np.cos(t) * BAIXO - np.sin(t) * frente)
    saida = {"pescoco": pescoco}
    for lado, s in LADOS:
        ombro = pescoco + direita * s * MEIO_OMBRO
        saida[f"ombro_{lado}"] = ombro
        saida[f"quadril_{lado}"] = quadril + direita * s * MEIO_QUADRIL
        if lado in maos:
            polo = BAIXO + direita * s * 0.6 - frente * 0.5
            saida[f"cotovelo_{lado}"] = dois_ossos(ombro, np.asarray(maos[lado], float), BRACO, ANTEBRACO, polo)
        if lado in pes:
            saida[f"joelho_{lado}"] = dois_ossos(saida[f"quadril_{lado}"], np.asarray(pes[lado], float),
                                                 COXA, CANELA, frente)
    return saida


def em_pe(olho, frente):
    """O palpite sem informação nenhuma: em pé, braços e pernas soltos. Serve de linha de base no teste."""
    olho = np.asarray(olho, float)
    frente = _unit(np.asarray(frente, float) * [1, 0, 1])
    direita = np.cross(BAIXO, frente)
    pescoco = olho + BAIXO * OLHO_PESCOCO_BAIXO - frente * OLHO_PESCOCO_ATRAS
    saida = {"pescoco": pescoco}
    for lado, s in LADOS:
        saida[f"ombro_{lado}"] = pescoco + direita * s * MEIO_OMBRO
        saida[f"cotovelo_{lado}"] = saida[f"ombro_{lado}"] + BAIXO * BRACO
        saida[f"quadril_{lado}"] = pescoco + BAIXO * TRONCO + direita * s * MEIO_QUADRIL
        saida[f"joelho_{lado}"] = saida[f"quadril_{lado}"] + BAIXO * COXA
    return saida


# índices do BlazePose (33 pontos): a esquerda é a da pessoa
_REF = {"ombro_esq": 11, "ombro_dir": 12, "cotovelo_esq": 13, "cotovelo_dir": 14,
        "quadril_esq": 23, "quadril_dir": 24, "joelho_esq": 25, "joelho_dir": 26}


def comparar_com_referencia(poses):
    """`poses` = lista de mundo (33, 3) do BlazePose, já girado para a posição da imagem
    (`medidas.alinhar_no_plano`; cru, um corpo deitado chega "em pé" e o teste sai errado).
    Esconde o corpo, infere e mede a distância (cm) por junta.

    Entram só olhos, nariz e orelhas (direção da cabeça), punhos e tornozelos. Devolve, por junta, o erro mediano
    da inferência e o do palpite "em pé" (se a inferência não ganhar dele, ela não está ajudando).
    """
    erros = {n: ([], []) for n in _REF}
    for m in poses:
        m = np.asarray(m, float)
        olho = (m[2] + m[5]) / 2
        frente = m[0] - (m[7] + m[8]) / 2
        a = inferir(olho, frente, {"esq": m[15], "dir": m[16]}, {"esq": m[27], "dir": m[28]})
        b = em_pe(olho, frente)
        for nome, i in _REF.items():
            erros[nome][0].append(100 * np.linalg.norm(a[nome] - m[i]))
            erros[nome][1].append(100 * np.linalg.norm(b[nome] - m[i]))
    junta = {}
    for tipo in ("ombro", "cotovelo", "quadril", "joelho"):
        v = [np.concatenate([erros[f"{tipo}_esq"][k], erros[f"{tipo}_dir"][k]]) for k in (0, 1)]
        junta[tipo] = {"inferido_cm": round(float(np.median(v[0])), 1), "em_pe_cm": round(float(np.median(v[1])), 1),
                       "inferido_p90_cm": round(float(np.percentile(v[0], 90)), 1)}
    return junta
