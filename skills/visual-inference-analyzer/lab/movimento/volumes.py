"""Corpo em blocos e cilindros com grade, no lugar dos palitos, para ler volume e direção.

É um DESENHO a partir dos mesmos 33 pontos, não uma medida do corpo:
- as espessuras são proporções fixas do comprimento do tronco;
- a profundidade vem de uma câmera só e é estimativa;
- o giro de braço e perna sobre o próprio eixo não é representado (o cilindro é igual de todo lado).
Só as faces viradas para a câmera são desenhadas, com sombra. A cruz no rosto e a linha no peito mostram a
frente. O que o modelo de pontos não vê fica em arame cinza.
"""
import numpy as np
from PIL import Image, ImageDraw

import medidas as md
import saida

AMARELO, AZUL, ROSA, CINZA = (255, 196, 30), (50, 150, 255), (255, 70, 190), (150, 155, 165)
EIXOS = (((255, 60, 60), "X"), ((60, 230, 80), "Y"), ((60, 130, 255), "Z"))
# nome: (início, fim, raio no início, raio no fim) em frações do tronco
CILINDROS = {
    "braco_e": (11, 13, .13, .095), "antebraco_e": (13, 15, .095, .06),
    "braco_d": (12, 14, .13, .095), "antebraco_d": (14, 16, .095, .06),
    "coxa_e": (23, 25, .18, .12), "canela_e": (25, 27, .12, .075),
    "coxa_d": (24, 26, .18, .12), "canela_d": (26, 28, .12, .075),
}
MAOS = {"mao_e": (15, 19, 17), "mao_d": (16, 20, 18)}            # punho, indicador, mindinho
PES = {"pe_e": (27, 29, 31), "pe_d": (28, 30, 32)}               # tornozelo, calcanhar, ponta


JUNTAS = {"ombro_e": (11, .15), "cotovelo_e": (13, .095), "punho_e": (15, .065),
          "ombro_d": (12, .15), "cotovelo_d": (14, .095), "punho_d": (16, .065),
          "quadril_e": (23, .15), "joelho_e": (25, .12), "tornozelo_e": (27, .08),
          "quadril_d": (24, .15), "joelho_d": (26, .12), "tornozelo_d": (28, .08)}


PONTOS_DA_PARTE = {"peito": (11, 12), "cintura": (23, 24), "bacia": (23, 24), "cabeca": (0, 7, 8), "nariz": (0,),
                   "pescoco": (0, 11, 12)}
PONTOS_DA_PARTE.update({n: (c[0], c[1]) for n, c in CILINDROS.items()})
PONTOS_DA_PARTE.update({n: (i,) for n, (i, _) in JUNTAS.items()})
PONTOS_DA_PARTE.update({**MAOS, **PES})


def cor_de(nome):
    if nome == "olho":
        return (70, 60, 40)
    return AZUL if nome.endswith("_e") else ROSA if nome.endswith("_d") else AMARELO


def pontos_3d(r):
    """Os 33 pontos em pixels do vídeo: x e y como vistos, z (para longe) tirado do 3D estimado."""
    xy = r["pontos"][:33, :2].astype(float)
    mundo = md.alinhar_no_plano(r["mundo"], xy)
    usar = [11, 12, 13, 14, 23, 24, 25, 26]
    a, b = xy[usar] - xy[usar].mean(0), mundo[usar, :2] - mundo[usar, :2].mean(0)
    escala = float(np.linalg.norm(a) / max(np.linalg.norm(b), 1e-6))
    return np.column_stack((xy, mundo[:, 2] * escala))


def no_quadro(r, largura, altura):
    p = r["pontos"]
    return np.array([0 <= p[i, 0] < largura and 0 <= p[i, 1] < altura for i in range(33)])


def vistos(r, largura, altura):
    p = r["pontos"]
    return np.array([r["visivel"][i] >= 0.5 and 0 <= p[i, 0] < largura and 0 <= p[i, 1] < altura
                     for i in range(33)])


def malha(cantos, nu=4, nv=5):
    """Divide um quadrilátero (4 cantos em volta) em nu×nv quadradinhos."""
    a, b, c, d = cantos
    u, v = np.linspace(0, 1, nu + 1)[:, None, None], np.linspace(0, 1, nv + 1)[None, :, None]
    g = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
    return [(g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]) for i in range(nu) for j in range(nv)]


def bloco(cima, baixo, nu=4, nv=4):
    """Bloco de 6 faces a partir de duas tampas de 4 cantos, na mesma ordem."""
    faces = [(cima[0], cima[1], cima[2], cima[3]), (baixo[3], baixo[2], baixo[1], baixo[0])]
    faces += [(cima[i], baixo[i], baixo[(i + 1) % 4], cima[(i + 1) % 4]) for i in range(4)]
    return [q for f in faces for q in malha(f, nu, nv)]


def cilindro(a, b, ra, rb, lados=12, aneis=5):
    eixo = md.unit(b - a)
    u = md.unit(np.cross(eixo, [0.0, 0.0, 1.0] if abs(eixo[2]) < 0.9 else [1.0, 0.0, 0.0]))
    v = np.cross(u, eixo)
    ang = np.linspace(0, 2 * np.pi, lados + 1)
    aro = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    anel = [a + (b - a) * t + aro * (ra + (rb - ra) * t) for t in np.linspace(0.06, 0.94, aneis + 1)]
    return [(anel[j][i], anel[j][i + 1], anel[j + 1][i + 1], anel[j + 1][i])
            for j in range(aneis) for i in range(lados)]


def tampa(centro, x, z, meia_largura, meia_fundura):
    return [centro + x * sx * meia_largura + z * sz * meia_fundura
            for sx, sz in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def esfera(c, raio, gomos=10, faixas=6):
    th, ph = np.linspace(0, 2 * np.pi, gomos + 1), np.linspace(0, np.pi, faixas + 1)
    g = c + raio * np.stack((np.outer(np.cos(th), np.sin(ph)), np.outer(np.ones_like(th), np.cos(ph)),
                             np.outer(np.sin(th), np.sin(ph))), axis=-1)
    return [(g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]) for i in range(gomos) for j in range(faixas)]


def linha(a, b, n=6):
    t = np.linspace(0, 1, n + 1)[:, None]
    q = a + (b - a) * t
    return [(q[i], q[i + 1]) for i in range(n)]


# A cabeça vem da rede com a profundidade errada com frequência (jogada para a frente): o desenho não
# pode esticar nem dobrar o pescoço além do que um pescoço faz. A posição na imagem é confiável, então só
# a profundidade é corrigida. Valores em "troncos" (quadril → ombros).
PESCOCO_BASE = 0.14                      # base do pescoço acima da linha dos ombros
PESCOCO_ATE_ORELHAS = (0.24, 0.38)       # comprimento aceito
PESCOCO_FRENTE = (-10.0, 22.0)           # inclinação para trás / para a frente, graus
PESCOCO_LADO = 18.0
PESCOCO_PASSOS = np.linspace(-0.6, 0.6, 241)   # deslocamentos em profundidade testados, em troncos


def cabeca_no_limite(p):
    """(pontos, desvio): aproxima ou afasta a cabeça (pontos 0–10) até o pescoço ficar possível.

    Só a profundidade (terceira coluna) muda: onde a cabeça aparece na imagem é mantido, então de perfil,
    onde "para a frente" se vê na imagem, nada é corrigido. `desvio` é o quanto ela andou, em troncos.
    Só o desenho usa isto; medidas e curvas continuam com os pontos da rede.
    """
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    tronco = float(np.linalg.norm(ombros - quadril))
    if tronco < 1e-6:
        return p, 0.0
    eixos = md.triedro(ombros - quadril, p[11] - p[12], 1.0)         # [lado, cima, peito]
    base = ombros + eixos[:, 1] * PESCOCO_BASE * tronco
    d = ((p[7] + p[8]) / 2 - base) @ eixos / tronco
    d = d + PESCOCO_PASSOS[:, None] * eixos[2]                        # uma opção por profundidade
    comprimento = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
    lado = np.degrees(np.arcsin(np.clip(d[:, 0] / comprimento, -1, 1)))
    frente = np.degrees(np.arctan2(d[:, 2], d[:, 1]))
    fora = (np.maximum(frente - PESCOCO_FRENTE[1], 0) + np.maximum(PESCOCO_FRENTE[0] - frente, 0)
            + np.maximum(np.abs(lado) - PESCOCO_LADO, 0)
            + 100 * (np.maximum(comprimento - PESCOCO_ATE_ORELHAS[1], 0)
                     + np.maximum(PESCOCO_ATE_ORELHAS[0] - comprimento, 0)))
    melhor = np.lexsort((np.abs(PESCOCO_PASSOS), np.round(fora, 1)))[0]   # menos fora; empate, anda menos
    quanto = float(PESCOCO_PASSOS[melhor])
    if abs(quanto) < 0.01:
        return p, 0.0
    saida = np.array(p, float)
    saida[:11, 2] += quanto * tronco
    return saida, abs(quanto)


def corpo(p, visto, dentro=None):
    """Partes do manequim e o referencial do peito (centro, eixos, tamanho).

    Cada parte é (nome, visto, quadradinhos, marcas). As marcas são linhas presas a uma face da frente:
    (segmentos, direção para fora). O peito segue a linha dos ombros e a bacia a dos quadris, para a
    torção do tronco aparecer.

    Com `dentro` (pontos dentro do quadro), o que está inteiro fora do quadro não é desenhado: arame cinza fica só
    para o que deveria aparecer e o modelo não viu.
    """
    p, _ = cabeca_no_limite(p)
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    tronco = float(np.linalg.norm(ombros - quadril))
    subir = ombros - quadril
    eixos = md.triedro(subir, p[11] - p[12], 1.0)        # colunas: lado esquerdo, cima, peito
    x, y, z = eixos[:, 0], eixos[:, 1], eixos[:, 2]
    bacia = md.triedro(subir, p[23] - p[24], 1.0)
    bx, bz = bacia[:, 0], bacia[:, 2]
    largo_o = max(float(np.linalg.norm(p[11] - p[12])) / 2 * .92, .3 * tronco)
    largo_q = max(float(np.linalg.norm(p[23] - p[24])) / 2 * 1.35, .22 * tronco)
    meio = quadril + subir * .42
    torso_visto = bool(visto[[11, 12]].all() or visto[[11, 12, 23, 24]].sum() >= 3)
    bacia_vista = bool(visto[[23, 24]].any())
    partes = [
        ("peito", torso_visto, bloco(tampa(ombros, x, z, largo_o, .22 * tronco),
                                     tampa(meio, x, z, largo_q * .95, .17 * tronco)),
         [(linha(ombros + z * .23 * tronco, meio + z * .18 * tronco), z)]),
        ("cintura", bacia_vista, esfera(quadril + subir * .32, .13 * tronco), []),
        ("bacia", bacia_vista, bloco(tampa(quadril + subir * .22, bx, bz, largo_q, .18 * tronco),
                                     tampa(quadril - y * .1 * tronco, bx, bz, largo_q * .85, .19 * tronco), 4, 2),
         [(linha(quadril + subir * .22 + bz * .19 * tronco, quadril - y * .1 * tronco + bz * .2 * tronco, 3), bz)]),
    ]
    # cabeça: orelhas dão o lado, o nariz dá a frente
    orelhas = (p[7] + p[8]) / 2
    hx = md.unit(p[7] - p[8])
    frente = p[0] - orelhas
    hz = md.unit(frente - hx * (frente @ hx))
    hy = np.cross(hz, hx)
    if hy @ y < 0:
        hy = -hy
    centro = orelhas + hy * .03 * tronco
    alto, baixo = centro + hy * .25 * tronco, centro - hy * .23 * tronco
    cabeca_vista = bool(visto[[0, 7, 8]].sum() >= 2)
    face = centro + hz * .23 * tronco
    olhos = centro + hy * .03 * tronco + hz * .225 * tronco
    partes.append(("cabeca", cabeca_vista,
                   bloco(tampa(alto, hx, hz, .18 * tronco, .22 * tronco),
                         tampa(baixo, hx, hz, .15 * tronco, .19 * tronco)),
                   [(linha(alto + hz * .23 * tronco, baixo + hz * .2 * tronco), hz),
                    (linha(olhos - hx * .17 * tronco, olhos + hx * .17 * tronco), hz)]))
    raiz = face - hy * .03 * tronco
    partes.append(("nariz", cabeca_vista,
                   bloco(tampa(raiz + hy * .06 * tronco, hx, hy, .02 * tronco, .02 * tronco),
                         tampa(raiz - hy * .03 * tronco + hz * .07 * tronco, hx, hy, .035 * tronco, .02 * tronco), 1, 1), []))
    partes.append(("pescoco", cabeca_vista and torso_visto,
                   cilindro(ombros + y * .02 * tronco, baixo + hy * .03 * tronco, .1 * tronco, .09 * tronco, 10, 3), []))
    for nome, (i, j, ra, rb) in CILINDROS.items():
        partes.append((nome, bool(visto[i] and visto[j]), cilindro(p[i], p[j], ra * tronco, rb * tronco), []))
    for nome, (i, raio) in JUNTAS.items():
        partes.append((nome, bool(visto[i]), esfera(p[i], raio * tronco), []))
    for nome, (punho, ind, mind) in MAOS.items():
        ponta = (p[ind] + p[mind]) / 2
        eixo = md.unit(ponta - p[punho])
        larg = md.unit((p[ind] - p[mind]) - eixo * ((p[ind] - p[mind]) @ eixo))
        esp = np.cross(eixo, larg)
        fim = p[punho] + eixo * .24 * tronco
        partes.append((nome, bool(visto[punho] and visto[ind]),
                       bloco(tampa(p[punho] + eixo * .04 * tronco, larg, esp, .065 * tronco, .035 * tronco),
                             tampa(fim, larg, esp, .08 * tronco, .022 * tronco), 2, 2), []))
    for nome, (tornozelo, calcanhar, ponta) in PES.items():
        eixo = md.unit(p[ponta] - p[calcanhar])
        acima = p[tornozelo] - p[calcanhar]
        acima = md.unit(acima - eixo * (acima @ eixo))
        larg = np.cross(acima, eixo)
        partes.append((nome, bool(visto[tornozelo] and visto[ponta]),
                       bloco(tampa(p[calcanhar] - eixo * .03 * tronco, larg, acima, .08 * tronco, .07 * tronco),
                             tampa(p[ponta], larg, acima, .085 * tronco, .025 * tronco), 2, 2), []))
    if dentro is not None:
        partes = [parte for parte in partes if parte[1] or dentro[list(PONTOS_DA_PARTE[parte[0]])].any()]
    return partes, ((ombros + quadril) / 2, eixos, tronco)


def palito(p, visto, dentro=None):
    """O mesmo corpo em palitos (ossos finos, juntas e pé com calcanhar e ponta), para ler a perna sem volume.

    Mesmas partes, cores e vistas do manequim: muda só a espessura.
    """
    p, _ = cabeca_no_limite(p)
    ombros, quadril = (p[11] + p[12]) / 2, (p[23] + p[24]) / 2
    tronco = float(np.linalg.norm(ombros - quadril))
    eixos = md.triedro(ombros - quadril, p[11] - p[12], 1.0)

    def osso(*pontos):
        r = .03 * tronco
        return [q for a, b in zip(pontos, pontos[1:]) if np.linalg.norm(b - a) > 1e-6
                for q in cilindro(a, b, r, r, 6, 2)]

    cabeca = (p[7] + p[8]) / 2
    torso_visto = bool(visto[[11, 12]].all() or visto[[11, 12, 23, 24]].sum() >= 3)
    cabeca_vista = bool(visto[[0, 7, 8]].sum() >= 2)
    partes = [("peito", torso_visto, osso(p[11], p[12]) + osso(ombros, quadril), []),
              ("bacia", bool(visto[[23, 24]].any()), osso(p[23], p[24]), []),
              ("cabeca", cabeca_vista, esfera(cabeca, .14 * tronco, 8, 5), []),
              ("nariz", cabeca_vista, osso(cabeca, p[0]), []),
              ("pescoco", cabeca_vista and torso_visto, osso(ombros, cabeca), [])]
    for nome, (i, j, _, _) in CILINDROS.items():
        partes.append((nome, bool(visto[i] and visto[j]), osso(p[i], p[j]), []))
    for nome, (i, _) in JUNTAS.items():
        partes.append((nome, bool(visto[i]), esfera(p[i], .055 * tronco, 8, 4), []))
    for nome, (punho, ind, mind) in MAOS.items():
        partes.append((nome, bool(visto[punho] and visto[ind]), osso(p[punho], (p[ind] + p[mind]) / 2), []))
    for nome, (tornozelo, calcanhar, ponta) in PES.items():
        partes.append((nome, bool(visto[tornozelo] and visto[ponta]),
                       osso(p[tornozelo], p[calcanhar], p[ponta], p[tornozelo]), []))
    partes = [parte for parte in partes if parte[2]]
    if dentro is not None:
        partes = [parte for parte in partes if parte[1] or dentro[list(PONTOS_DA_PARTE[parte[0]])].any()]
    return partes, ((ombros + quadril) / 2, eixos, tronco)


LUZ = md.unit(np.array([-0.45, -0.65, -0.6]))            # de cima, da esquerda, do lado de quem olha


def faces_de_frente(quads, orientado=False):
    """Dos quadradinhos de uma peça (já na tela), os virados para quem olha e sua luz (0–1).

    Sem `orientado`, a peça precisa ser convexa (o lado de fora é deduzido do meio dela). Com `orientado`,
    os cantos já vêm em ordem com o lado de fora certo (malha humana)."""
    q = np.asarray(quads, float)
    meios = q.mean(1)
    n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    if not orientado:
        n[((meios - meios.mean(0)) * n).sum(1) < 0] *= -1   # sempre para fora, qualquer que seja a ordem dos cantos
    frente = n[:, 2] < 0
    return q[frente], np.clip(n[frente] @ LUZ, 0, 1)


def pintar(d, pessoas, projetar, eixos=True, opaco=False):
    """Desenha com `projetar(pontos 3D) → (x, y na tela, profundidade)`, do mais longe ao mais perto."""
    itens = []
    for partes, (_, _, tronco) in pessoas:
        for nome, visto, quads, marcas in partes:
            q = projetar(np.array(quads).reshape(-1, 3)).reshape(-1, 4, 3)
            faces, luz = faces_de_frente(q, marcas is None)
            for quad, brilho in zip(faces, luz):
                itens.append((float(quad[:, 2].mean()), "face", nome, visto, quad[:, :2], float(brilho)))
            if not visto:
                continue
            for segmentos, fora in marcas or ():
                pontos = projetar(np.array(segmentos).reshape(-1, 3)).reshape(-1, 2, 3)
                base = np.array(segmentos[0][0])
                direcao = projetar((base + fora * tronco)[None])[0] - projetar(base[None])[0]
                if direcao[2] >= 0:
                    continue                             # a frente está virada para longe
                folga = abs(direcao[2]) * .06 + np.linalg.norm(direcao) * .04
                for seg in pontos:
                    itens.append((float(seg[:, 2].mean()) - folga, "marca", nome, True, seg[:, :2], 1.0))
    for _, tipo, nome, visto, xy, brilho in sorted(itens, key=lambda f: -f[0]):
        pontos = [(float(a), float(b)) for a, b in xy]
        if tipo == "marca":
            d.line(pontos, fill=(255, 255, 255, 235), width=2)
        elif not visto:
            d.line(pontos + pontos[:1], fill=CINZA + (80,), width=1)
        else:
            cor = cor_de(nome)
            tom = tuple(int(c * (.45 + .55 * brilho)) for c in cor)
            grande = max(abs(pontos[0][0] - pontos[2][0]) + abs(pontos[0][1] - pontos[2][1]),
                         abs(pontos[1][0] - pontos[3][0]) + abs(pontos[1][1] - pontos[3][1])) > 7
            d.polygon(pontos, fill=tom + (255 if opaco else 170,),     # malha miúda sem contorno: senão vira borrão
                      outline=tuple(min(255, int(c * .55 + 70)) for c in cor) + (150,) if grande else None)
    if not eixos:
        return
    fonte = saida.fonte(18, True)
    for partes, (centro, matriz, tronco) in pessoas:
        if sum(visto for nome, visto, _, _ in partes if nome in ("peito", "bacia")) < 2:
            continue                                     # sem os quadris, a orientação do tronco é palpite
        o = projetar(centro[None])[0]
        for i, (cor, letra) in enumerate(EIXOS):
            ponta = projetar((centro + matriz[:, i] * tronco * .55)[None])[0]
            d.line([tuple(o[:2]), tuple(ponta[:2])], fill=cor + (255,), width=5)
            v = ponta[:2] - o[:2]
            n = np.linalg.norm(v)
            if n > 8:
                v /= n
                lat = np.array([-v[1], v[0]])
                d.polygon([tuple(ponta[:2] + v * 11), tuple(ponta[:2] + lat * 7), tuple(ponta[:2] - lat * 7)],
                          fill=cor + (255,))
            d.text(tuple(ponta[:2] + 8), letra, fill=cor + (255,), font=fonte, stroke_width=2, stroke_fill=(0, 0, 0, 255))


def girar_para(pontos, tipo):
    """Pontos (x direita, y baixo, z longe) vistos por outra câmera. Só giro, nunca espelho."""
    x, y, z = pontos[:, 0], pontos[:, 1], pontos[:, 2]
    if tipo == "lado":                                   # câmera à direita: direita da tela = mais longe
        return np.column_stack((z, y, -x))
    return np.column_stack((x, -z, y))                   # câmera em cima: topo da tela = mais longe


PES_INDICES = (27, 28, 29, 30, 31, 32)
ALTURA_DO_PAINEL_M = 2.3         # escala fixa da vista de lado: a pessoa não muda de tamanho entre quadros


def vista(pessoa, tipo, largura, altura, titulo, no_piso=None, pes=None, pe_m=None):
    """Painel com o corpo visto de lado (câmera à direita) ou de cima, sem perspectiva.

    Com `no_piso` (ver `chao.para_o_piso`) a vista é alinhada ao piso e em metros: linha do chão e escala fixas, a
    inclinação da câmera descontada, centrada na pessoa só na horizontal. `pes` são os pontos dos pés vistos (tela)
    e `pe_m` a altura medida do pé mais baixo: o desenho é assentado por ela, para bater com o número do vídeo.
    Sem `no_piso` não há chão: o corpo é só enquadrado, na vertical da tela.
    """
    img = Image.new("RGB", (largura, altura), saida.FUNDO)
    d = ImageDraw.Draw(img, "RGBA")
    for x in range(0, largura, 40):
        d.line([(x, 0), (x, altura)], fill=(255, 255, 255, 14))
    for y in range(0, altura, 40):
        d.line([(0, y), (largura, y)], fill=(255, 255, 255, 14))
    def rotular():
        d.rectangle([(0, 0), (largura, 36)], fill=saida.FUNDO)
        d.text((14, 8), titulo, fill=(225, 228, 238, 255), font=saida.fonte(20, True))

    rotular()
    if pessoa is None:
        d.text((14, 36), "a pessoa acompanhada não está neste quadro", fill=(150, 155, 170, 255), font=saida.fonte(18))
        return img
    partes, (centro, matriz, tronco) = pessoa
    if no_piso is None:
        meio = np.concatenate([np.array(q).reshape(-1, 3) for _, visto, q, _ in partes if visto] or [centro[None]])
        topo_, fundo_ = meio[:, 1].min(), meio[:, 1].max()
        meio = (meio.min(0) + meio.max(0)) / 2
        escala = min(altura * .27 / max(tronco, 1e-6), (altura - 80) / max(fundo_ - topo_, 1e-6))

        def projetar(pontos):
            tela = girar_para((pontos - meio) * escala, tipo)
            tela[:, :2] += (largura / 2, altura / 2 + 12)
            return tela
    else:
        base = no_piso(centro[None])[0]
        sobe = 0.0
        if pe_m is not None and pes is not None and len(pes):
            sobe = pe_m + no_piso(pes)[:, 1].max()           # y é para baixo: o maior y é o pé mais baixo
        linha_chao = altura - 34
        escala = (linha_chao - 46) / ALTURA_DO_PAINEL_M

        def projetar(pontos):
            m = no_piso(pontos) - (base[0], sobe, base[2])
            tela = girar_para(m * escala, tipo)
            tela[:, :2] += (largura / 2, linha_chao if tipo == "lado" else altura / 2 + 12)
            return tela

        if tipo == "lado":
            for metro in (0.5, 1.0, 1.5, 2.0):
                y = linha_chao - metro * escala
                d.line([(0, y), (largura, y)], fill=(255, 255, 255, 40))
                d.text((largura - 8, y), f"{metro:.1f}".replace(".", ",") + " m", fill=(150, 155, 170, 255),
                       font=saida.fonte(14), anchor="rb")
            d.line([(0, linha_chao), (largura, linha_chao)], fill=(90, 235, 255, 255), width=3)
            d.text((14, linha_chao + 6), "chão", fill=(90, 235, 255, 255), font=saida.fonte(18, True))
    pintar(d, [pessoa], projetar, opaco=True)
    rotular()                                            # o título fica por cima do que passar da borda
    return img
