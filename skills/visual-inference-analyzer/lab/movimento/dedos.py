"""Dedos: 21 pontos por mão com o modelo de mão do MediaPipe, no recorte em volta do punho que o corpo já achou.

O modelo de corpo (BlazePose) só dá três pontos por mão (ponta do polegar, do indicador e do mindinho) e a
profundidade deles é inventada. Para animação de jogo falta a dobra de cada dedo. O projeto já baixava o modelo
de mão (`hand_landmark_full.tflite`) para o modo `mao`; aqui ele roda em cada quadro, no recorte que o punho
rastreado indica.

Como as partes se encaixam:
    varios_pontos.npz (punho 15/16, indicador 19/20, mindinho 21/22 em px) ─► regiao: onde está cada mão
      ─► rastreio.Modelo("mao") ─► 21 pontos em px, presença e lado
      ─► relativos: cada ponto menos o punho (ponto 0), dividido pelo comprimento da palma (ponto 9 − 0)
      ─► estabilidade.suavizar_serie no tempo (peso = presença)
      ─► angulos: três dobras por dedo, em graus (0 = esticado), a partir das direções entre os pontos
      ─► esqueleto.gravar_bvh com os ossos dos dedos (index_01_l … pinky_03_r do rig do manequim)

Medido no vídeo da garagem (303 quadros): presença ≥ 0,5 em 86 % dos recortes de cada mão, 9 ms por recorte, e
o lado informado bate com o do modelo de corpo. Os ângulos são ESTIMATIVA: a profundidade dos pontos vem do
modelo de mão (boa para a dobra, que acontece no plano da palma), e mão fechada vista de ponta dobra menos do que
devia. Nada aqui foi conferido contra captura de movimento.
"""
import numpy as np

# landmark do MediaPipe Hands por dedo: (base, 1ª dobra, 2ª dobra, ponta)
DEDOS = {"polegar": (1, 2, 3, 4), "indicador": (5, 6, 7, 8), "medio": (9, 10, 11, 12),
         "anelar": (13, 14, 15, 16), "mindinho": (17, 18, 19, 20)}
NOMES_RIG = {"polegar": "thumb", "indicador": "index", "medio": "middle", "anelar": "ring", "mindinho": "pinky"}
PUNHO, MEIO = 0, 9          # landmark 0 = punho, 9 = base do dedo médio: o comprimento da palma


def regiao(pontos33, lado):
    """(centro, lado, ângulo) do recorte da mão `lado` (0 = esquerda da pessoa, 1 = direita) no quadro, em pixels:
    o punho que o corpo achou mais a direção da palma (indicador e mindinho), com o lado de 3,2 palmadas."""
    p = np.asarray(pontos33, float)
    punho, indicador, mindinho = p[15 + lado], p[19 + lado], p[17 + lado]
    palma = (indicador + mindinho) / 2 - punho
    tamanho = float(np.linalg.norm(palma))
    if tamanho < 4.0:                                       # dedos grudados no punho no quadro: usa o antebraço
        palma = punho - p[13 + lado]
        tamanho = 0.6 * float(np.linalg.norm(palma))
    centro = punho + 1.15 * palma
    angulo = float(np.degrees(np.arctan2(palma[0], -palma[1])))
    return centro, max(tamanho * 3.2, 40.0), angulo


def regiao_da_leitura(pontos21):
    """(centro, lado, ângulo) do recorte que a própria leitura indica: o mesmo cálculo que `rastreio.Modelo` usa
    para a mão no quadro seguinte, aqui para refazer o recorte de um quadro já lido."""
    p = np.asarray(pontos21, float)
    v = p[MEIO] - p[PUNHO]
    angulo = float(np.degrees(np.arctan2(v[0], -v[1])))
    base = p[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]]
    lo, hi = base.min(0), base.max(0)
    u = v / max(np.linalg.norm(v), 1e-6)
    return (lo + hi) / 2 + u * 0.1 * max(hi - lo), float(max(hi - lo) * 2.0), angulo


def rastrear(quadros, pontos33, pesos, modelos, log=None):
    """(F, 2, 21, 2) em pixels, (F, 2) presença, (F, 2) lado (0 esquerda, 1 direita) e (F, 2, 21, 3) o 3D do
    modelo de mão. `pesos` (F, 33) é a confiança do corpo: mão com punho sem confiança nem é procurada."""
    from PIL import Image
    import rastreio
    modelo = rastreio.Modelo("mao", modelos)
    F = len(quadros)
    px = np.zeros((F, 2, 21, 2))
    presenca, lateral, mundo = np.zeros((F, 2)), np.zeros((F, 2)), np.zeros((F, 2, 21, 3))
    for k, q in enumerate(quadros):
        imagem = None
        for lado in (0, 1):
            if pesos[k, 15 + lado] <= 0:
                continue
            if imagem is None:
                imagem = Image.fromarray(q)
            r = modelo.rodar(imagem, *regiao(pontos33[k], lado))
            if r["presenca"] >= 0.5:                           # segunda passada no recorte que a própria mão indica
                r = modelo.rodar(imagem, *modelo.proxima_regiao(r))
            presenca[k, lado], lateral[k, lado] = r["presenca"], r["lateral"]
            if r["presenca"] >= 0.5:
                px[k, lado], mundo[k, lado] = r["pontos"], r["mundo"]
    if log:
        vistos = presenca >= 0.5
        certo = np.mean([(lateral[k, l] >= 0.5) == bool(l) for k in range(F) for l in (0, 1) if vistos[k, l]]) \
            if vistos.any() else 0.0
        log(f"mãos: presença ≥ 0,5 em {vistos.mean():.0%} dos recortes; lado informado igual ao do corpo em {certo:.0%}")
    return dict(px=px, presenca=presenca, lateral=lateral, mundo=mundo)


def relativos(maos):
    """(F, 2, 21, 3): cada ponto menos o punho (ponto 0), dividido pelo comprimento da palma (ponto 9). x e y vêm
    dos pixels (seguros); z é a profundidade do modelo de mão, postas na mesma escala pelos x e y dele. Mão sem
    presença fica zero e o filtro preenche em linha reta entre as vistas."""
    import estabilidade as st
    px, mundo, presenca = np.asarray(maos["px"]), np.asarray(maos["mundo"]), np.asarray(maos["presenca"])
    F = len(px)
    saida = np.zeros((F, 2, 21, 3))
    for k in range(F):
        for lado in (0, 1):
            if presenca[k, lado] < 0.5:
                continue
            p = px[k, lado] - px[k, lado, PUNHO]
            palma_px = max(float(np.linalg.norm(p[MEIO])), 1e-6)
            m = mundo[k, lado]
            palma_m = max(float(np.linalg.norm(m[MEIO, :2] - m[PUNHO, :2])), 1e-9)
            saida[k, lado, :, :2] = p / palma_px
            saida[k, lado, :, 2] = (m[:, 2] - m[PUNHO, 2]) * palma_px / palma_m / palma_px
    peso = np.repeat((presenca >= 0.5).astype(float)[:, :, None], 21, -1)
    liso = st.suavizar_serie(saida, peso)
    liso[:, :, PUNHO] = 0.0                                        # o punho é a origem
    return liso


def angulos(rel, suavize=7):
    """(F, 2, 5, 3) em graus: a dobra de cada uma das três juntas de cada dedo, na ordem de DEDOS. 0 = esticado.
    A primeira é a dobra da base (entre a direção punho → base e a da 1ª falange); as outras duas, entre
    falanges vizinhas. Medida pelas direções: não depende de onde a mão está nem do tamanho dela. A profundidade
    do modelo de mão treme de um quadro para o outro, então as dobras são alisadas no tempo (Savitzky–Golay) e
    nunca ficam negativas (dedo não dobra para trás)."""
    import estabilidade as st
    rel = np.asarray(rel, float)
    F = rel.shape[0]
    saida = np.zeros((F, 2, 5, 3))
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    for d, (base, a, b, ponta) in enumerate(DEDOS.values()):
        mcp, pip, dip, tip = rel[..., base, :], rel[..., a, :], rel[..., b, :], rel[..., ponta, :]
        punho = rel[..., PUNHO, :]
        cos = lambda u, v: np.clip((unit(u) * unit(v)).sum(-1), -1, 1)
        saida[..., d, 0] = np.degrees(np.arccos(cos(mcp - punho, pip - mcp)))
        saida[..., d, 1] = np.degrees(np.arccos(cos(pip - mcp, dip - pip)))
        saida[..., d, 2] = np.degrees(np.arccos(cos(dip - pip, tip - dip)))
    if F >= suavize:
        saida = st.suavizar_serie(saida.reshape(F, 2, 5, 3), np.ones((F, 2)), suavize=suavize).reshape(F, 2, 5, 3)
    return np.clip(saida, 0.0, None)


def ler_ou_rastrear(pasta_npz, quadros, pontos33, pesos, modelos, log=print):
    """As mãos do `varios_pontos.npz` se lá estiverem; senão rastreia agora nos quadros do vídeo."""
    from pathlib import Path
    caminho = Path(pasta_npz)
    if caminho.is_file():
        z = np.load(caminho)
        if "p1_maos_px" in z.files:
            return dict(px=z["p1_maos_px"], presenca=z["p1_maos_presenca"], lateral=z["p1_maos_lateral"],
                        mundo=z["p1_maos_mundo"])
    return rastrear(quadros, pontos33, pesos, modelos, log)


# ---------------------------------------------------------------- desenho

LIGACOES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def desenhar_mao(d, pontos21, origem, cor=(120, 255, 120), escala=1.0, deslocamento=(0, 0)):
    """Os 21 pontos e as ligações sobre um PIL Draw. `origem` é o canto do recorte em pixels do vídeo, `escala`
    o fator do recorte para o desenho e `deslocamento` onde o recorte foi colado no desenho."""
    p = (np.asarray(pontos21) - np.asarray(origem)) * escala + np.asarray(deslocamento)
    for a, b in LIGACOES:
        d.line([tuple(p[a]), tuple(p[b])], fill=cor, width=max(1, int(2 * escala)))
    for q in p:
        d.ellipse([q[0] - 2 * escala, q[1] - 2 * escala, q[0] + 2 * escala, q[1] + 2 * escala], fill=(255, 80, 80))
