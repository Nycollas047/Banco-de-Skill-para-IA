"""A câmera do jogo: como um clipe é visto de cima e inclinado, e o que se perde nessa vista.

O movimento continua físico (pé preso, sem atravessar); a câmera só muda o que aparece. Por isso a correção é de LEITURA:
abrir o gesto para o lado que a câmera vê, e não deformar o passo. `inclina` = graus para baixo (0 = de frente, 90 = de
cima). `virado` = para onde o personagem anda na tela (0 = vem para a câmera, 90 = para a direita da tela, 180 = vai embora).
Projeção sem perspectiva: vale para câmera distante; de perto, a cabeça ainda cresceria em relação aos pés.
"""
import numpy as np
from PIL import Image, ImageDraw

import clipe as cl
import saida

PONTAS = {"mão direita": "antebraco_d", "mão esquerda": "antebraco_e", "pé direito": "canela_d", "pé esquerdo": "canela_e"}
POUCO = 0.5               # fração do movimento que aparece; abaixo disto o gesto quase some
QUATRO = (0, 45, 90, 180)
CONFERIR = (0, 45, -45, 90, 180)


def matriz(inclina, virado):
    """Mundo do boneco → (direita da tela, cima da tela, na direção da câmera)."""
    c, s = np.cos(np.radians(virado)), np.sin(np.radians(virado))
    lado = np.array([[-c, 0, -s], [0, 1, 0], [s, 0, -c]])
    c, s = np.cos(np.radians(inclina)), np.sin(np.radians(inclina))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ lado


def _bate(origem, direcao, caixa):
    """A reta que sai da `origem` entra na caixa (centro, eixos, meias medidas)?"""
    c, r, m = caixa
    o, d = r.T @ (origem - c), r.T @ direcao
    with np.errstate(divide="ignore", invalid="ignore"):
        a, b = (-m - o) / d, (m - o) / d
    return float(np.nanmax(np.minimum(a, b))) < float(np.nanmin(np.maximum(a, b))) and float(np.nanmin(np.maximum(a, b))) > 0


def leitura(clipe, inclina, virado, n=48):
    """{ponta: {"aparece", "escondida", "sobre_o_corpo"}} de 0 a 1.

    aparece        quanto do caminho da ponta (em relação ao quadril) a câmera vê; o resto anda na direção dela
    escondida      tempo em que o tronco ou a cabeça a tapa
    sobre_o_corpo  tempo em que ela passa na frente do corpo, sem recorte contra o fundo"""
    import minecraft as mc
    import solido
    M = matriz(inclina, virado)
    camera = M[2]
    t = np.linspace(0, clipe["duracao_s"], n, endpoint=not clipe["ciclo"])
    p, tapa, frente = {k: [] for k in PONTAS}, {k: 0 for k in PONTAS}, {k: 0 for k in PONTAS}
    for v in cl.avaliar(clipe, t):
        pose = cl.para_rotacoes(v)
        P, caixas = mc.montar(pose[0]), solido.caixas((pose[0], np.zeros(3)))
        for nome, osso in PONTAS.items():
            x = mc.cantos(P, osso)[[0, 1, 4, 5]].mean(0)
            p[nome].append(x)
            corpo = [caixas[o] for o in ("corpo", "cabeca")]
            tapa[nome] += any(_bate(x, camera, c) for c in corpo)
            frente[nome] += any(_bate(x, -camera, c) for c in corpo)
    sai = {}
    for nome, x in p.items():
        d = np.diff(np.array(x), axis=0) @ M.T
        todo = np.linalg.norm(d, axis=1).sum()
        sai[nome] = {"aparece": round(float(np.linalg.norm(d[:, :2], axis=1).sum() / todo), 2) if todo > 1 else None,
                     "escondida": round(tapa[nome] / n, 2), "sobre_o_corpo": round(frente[nome] / n, 2)}
    return sai


def conselhos(clipe, inclina, direcoes=CONFERIR):
    """[frases] do que fica difícil de ler nesta câmera, e o que mexer sem estragar a física."""
    nomes = {0: "vindo para a câmera", 45: "na diagonal (para a direita da tela)", -45: "na diagonal (para a esquerda da tela)", 90: "de lado", 180: "indo embora"}
    sai = []
    for g in direcoes:
        for ponta, x in leitura(clipe, inclina, g).items():
            onde = nomes.get(g, f"virado {g}°")
            if x["escondida"] > 0.5:
                sai.append(f"{onde}: {ponta} fica escondida {x['escondida']:.0%} do tempo. Se o gesto é dela, espelhe-o para o "
                           "braço que a câmera vê (`lado` na camada) ou abra o membro (`abre` +10 a +25)")
            elif x["sobre_o_corpo"] > 0.6 and ponta.startswith("mão") and (x["aparece"] or 0) > 0:
                sai.append(f"{onde}: {ponta} passa {x['sobre_o_corpo']:.0%} do tempo na frente do próprio corpo, sem recorte; se o gesto "
                           "é dela, vire o personagem uns 90° ou espelhe (`lado`)")
            elif x["aparece"] is not None and x["aparece"] < POUCO:
                sai.append(f"{onde}: só {x['aparece']:.0%} do movimento da {ponta} aparece; some um pouco de `abre` ou `gira`, ou "
                           "aumente o arco (até 1,3×)")
    return sai


def _chao(d, M, meio, escala, anda, tamanho):
    """Grade de meio metro que passa sob os pés na velocidade do clipe: pé que desliza salta aos olhos."""
    w, h = tamanho
    f = anda * 16 % 8
    for k in np.arange(-48, 49, 8):
        for a, b in (((k, 0, -60), (k, 0, 60)), ((-60, 0, k + f), (60, 0, k + f))):
            (x0, y0, _), (x1, y1, _) = M @ a, M @ b
            d.line((meio[0] + x0 * escala, meio[1] - y0 * escala, meio[0] + x1 * escala, meio[1] - y1 * escala), fill=(52, 58, 68))


def painel(clipe, t, inclina, virado, tamanho=(300, 400), escala=8.0, curvas=None):
    from previa_mod import desenhar
    v = cl.avaliar(clipe, t)[0] if curvas is None else curvas
    M, (w, h) = matriz(inclina, virado), tamanho
    meio = (w / 2, h / 2 + 16 * np.cos(np.radians(inclina)) * escala)
    im = Image.new("RGB", tamanho, (24, 26, 32))
    d = ImageDraw.Draw(im)
    if inclina > 5:
        _chao(d, M, meio, escala, clipe.get("velocidade_m_s", 0) * t, tamanho)
        s = [M @ (5 * np.cos(a), 0, 4 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24)]
        d.polygon([(meio[0] + x * escala, meio[1] - y * escala) for x, y, _ in s], fill=(14, 15, 19))
    return desenhar(cl.para_rotacoes(v), float(v[cl.COLUNA["olhos", "fecha"]]), tamanho=tamanho, escala=escala, vista=M, fundo=im, meio=meio)


def gravar(clipe, destino, inclina, direcoes=QUATRO):
    """Um vídeo com o clipe nas quatro direções, sob a mesma câmera."""
    n = max(2, int(round(clipe["duracao_s"] * 30)))
    voltas = max(1, int(np.ceil(4.0 / clipe["duracao_s"])))

    def pinta(k):
        t = (k % n) / 30 + (k // n) * clipe["duracao_s"] * bool(clipe["ciclo"])
        im = Image.new("RGB", (300 * len(direcoes), 430), saida.FUNDO)
        d = ImageDraw.Draw(im)
        for i, g in enumerate(direcoes):
            im.paste(painel(clipe, t if clipe["ciclo"] else (k % n) / 30, inclina, g), (300 * i, 30))
        d.text((8, 7), f"{clipe['nome']} · câmera {inclina:.0f}° para baixo · grade de 0,5 m", fill=(240, 240, 245), font=saida.fonte(14, True))
        return im
    saida.gravar_video(destino, pinta, n * voltas, 30)
