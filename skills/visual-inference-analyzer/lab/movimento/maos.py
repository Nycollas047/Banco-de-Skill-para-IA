"""Mãos: dedos e punho no clipe, lidos de vídeo, e a mão do manequim que os mostra. EXPERIMENTAL.

    vídeo ─► 21 pontos por mão (modelo do MediaPipe) ─► mao_d / mao_e {polegar … mindinho, garra, abre} ─► clipe ─► mão do manequim
                                                    └► punho_d / punho_e {dobra, desvia, gira}

Um número por dedo: 0 esticado, 1 fechado. `garra` diz se fecha só a ponta (garra de monstro) ou o dedo todo (soco); `abre`
afasta os dedos. A conta é a mesma ida e volta: `esqueleto` desenha a partir dos números, `ler` devolve os números a partir dos
21 pontos.

Eixos da mão, iguais nas duas (a outra é o espelho): X para o lado do polegar, Y para a ponta dos dedos, Z para fora da palma.
Limite: a profundidade vem de uma câmera só. Dedo apontado para a câmera e mão de costas saem piores, e isso reduz o peso.
"""
from pathlib import Path

import numpy as np
from PIL import Image

import clipe as cl
import medidas as md

NOMES = ("polegar", "indicador", "medio", "anelar", "mindinho")
BASES = np.array([(0.27, 0.95, 0.0), (0.03, 1.0, 0.0), (-0.2, 0.94, 0.0), (-0.4, 0.83, 0.0)])
OSSOS = np.array([(0.43, 0.26, 0.21), (0.47, 0.29, 0.22), (0.44, 0.27, 0.22), (0.34, 0.2, 0.19)])
POLEGAR = (np.array((0.2, 0.18, 0.05)), (0.4, 0.33, 0.27))
DOBRA = np.array((85.0, 100.0, 65.0))         # graus de cada junta no punho fechado
LEQUE = np.array((13.0, 1.0, -11.0, -24.0))   # graus de cada dedo com `abre` = 1
BASE_SEM_GARRA = 0.85                         # com `garra` = 1 a base dobra só 15% do que dobraria
LIGA = [(0, 1), (1, 2), (2, 3), (3, 4), *[(a + i, a + i + 1) for a in (5, 9, 13, 17) for i in range(3)]]
GROSSURA = {**{i: 0.13 for i in range(21)}, 1: 0.17, 2: 0.15, 4: 0.115, 8: 0.095, 12: 0.1, 16: 0.095, 20: 0.08, 17: 0.115, 18: 0.1, 19: 0.09}


def esqueleto(v, lado):
    """Os 21 pontos da mão nos eixos dela (palma = 1), a partir do vetor de curvas do clipe."""
    g = lambda a: float(v[cl.COLUNA[f"mao_{lado}", a]])
    p = np.zeros((21, 3))
    garra, abre = g("garra"), g("abre")
    for d in range(4):
        fecha = g(NOMES[d + 1])
        base, a = np.radians(fecha * DOBRA * (1 - BASE_SEM_GARRA * garra, 1, 1)), np.radians(LEQUE[d] * abre * (1 - 0.8 * fecha))
        q, total = BASES[d], 0.0
        p[5 + 4 * d] = q
        for i in range(3):
            total += base[i]
            q = q + OSSOS[d, i] * np.array((np.sin(a) * np.cos(total), np.cos(a) * np.cos(total), np.sin(total)))
            p[6 + 4 * d + i] = q
    f = g("polegar")
    q, lado_, sobe = POLEGAR[0], 48 - 50 * f, 8 + 38 * f
    p[1] = q
    for i, c in enumerate(POLEGAR[1]):                              # cada junta leva a ponta mais para dentro da palma
        az, el = np.radians(lado_ - i * 42 * f), np.radians(sobe - i * 27 * f)               # a ponta deita sobre os dedos no punho
        q = q + c * np.array((np.sin(az) * np.cos(el), np.cos(az) * np.cos(el), np.sin(el)))
        p[2 + i] = q
    return p


def _tabela_do_polegar():
    f = np.linspace(0, 1, 41)
    v = np.zeros((41, len(cl.CURVAS)))
    v[:, cl.COLUNA["mao_d", "polegar"]] = f
    return f, np.array([_polegar(esqueleto(x, "d")) for x in v])


def _polegar(p):
    """Distância da ponta do polegar à base do mindinho, em palmas: cai sem voltar atrás enquanto ele fecha."""
    return float(np.linalg.norm(p[4] - p[17]) / np.linalg.norm(p[9] - p[0]))


FOLGA = 0.12        # o modelo de pontos lê mão reta com os dedos 10 a 25% fechados, em gente e no manequim


def _sem_folga(x, folga):
    return float(np.clip((x - folga) / (1 - folga), 0, 1))


def ler(p, folga=0.0):
    """{curva: valor} a partir dos 21 pontos 3D, em qualquer posição e tamanho. `folga`: o que descontar quando os pontos vêm de vídeo."""
    p = np.asarray(p, float)
    ang = lambda a, b: np.degrees(np.arccos(np.clip(md.unit(a) @ md.unit(b), -1, 1)))
    c, garras, nos = {}, [], []
    for d in range(4):
        i = 5 + 4 * d
        osso = [p[i + 1] - p[i], p[i + 2] - p[i + 1], p[i + 3] - p[i + 2]]
        palma = p[9] - p[0]                                          # a palma é plana: uma direção só para os quatro
        m, t = ang(palma, osso[0]) / DOBRA[0], (ang(osso[0], osso[1]) + ang(osso[1], osso[2])) / DOBRA[1:].sum()
        m = max(0.0, m - 0.16 * (1 - min(t, 1)))                      # leque dos dedos também dá ângulo com a palma
        c[NOMES[d + 1]] = _sem_folga(t if t >= m else (DOBRA[0] * m + DOBRA[1:].sum() * t) / DOBRA.sum(), folga)
        if t > 0.25:
            garras.append((1 - min(m / t, 1)) / BASE_SEM_GARRA)
        nos.append(osso[0])
    c["garra"] = float(np.clip((np.median(garras) - 0.35) / 0.5, 0, 1)) if len(garras) >= 2 else 0.0    # dedo relaxado já dobra mais na ponta
    n = md.unit(np.cross(p[5] - p[17], p[9] - p[0]))
    plano = [u - n * (u @ n) for u in (nos[0], nos[3])]
    esticado = 1 - max(c["indicador"], c["mindinho"])
    c["abre"] = float(np.clip((ang(*plano) - 2) / (LEQUE[0] - LEQUE[3]), 0, 1)) if esticado > 0.6 else 0.0
    f, tab = _TABELA
    c["polegar"] = float(np.interp(-_polegar(p), -tab, f))
    return c


_TABELA = _tabela_do_polegar()


def vista(gira=0.0, inclina=0.0, tomba=0.0, lado="d", palma=True):
    """Eixos da mão (colunas X, Y, Z) nos da imagem (x direita, y baixo, z longe). Palma para a câmera, dedos para cima.

    Mão direita de palma para a câmera tem o polegar à direita da imagem (levante a sua e olhe)."""
    s = (1.0 if lado == "d" else -1.0) * (1 if palma else -1)
    base = np.array([[s, 0, 0], [0, -1, 0], [0, 0, -1.0 if palma else 1.0]])
    a, b, c = np.radians((inclina, gira, tomba))
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx @ base


def _media(a, n):
    """Média numa janela quadrada de lado 2n + 1, por soma acumulada."""
    for eixo in (0, 1):
        c = np.cumsum(np.pad(a, [(n + 1, n) if e == eixo else (0, 0) for e in (0, 1)], mode="edge"), eixo)
        a = (np.take(c, range(2 * n + 1, c.shape[eixo]), eixo) - np.take(c, range(c.shape[eixo] - 2 * n - 1), eixo)) / (2 * n + 1)
    return a


def _capsulas(p):
    """[(ponta, ponta, grossura, grossura)] que formam a mão: dedos, palma e um pedaço do antebraço."""
    punho = p[0]
    cs = [(p[i], p[j], GROSSURA[i], GROSSURA[j]) for i, j in LIGA]
    cs += [(punho + 0.15 * (p[i] - punho), p[i], 0.19, 0.145) for i in (5, 9, 13, 17)]
    for f in (0.35, 0.6, 0.85):                                       # enche o vão entre os ossos da palma
        q = [punho + f * (p[i] - punho) for i in (5, 9, 13, 17)]
        cs += [(a, b, 0.16, 0.16) for a, b in zip(q, q[1:])]
    cs += [(punho, p[1], 0.2, 0.19), (p[1], punho + 0.6 * (p[5] - punho), 0.17, 0.15)]
    return [*cs, (punho - 1.2 * md.unit(p[9] - punho), punho, 0.25, 0.21)]


def iluminar(fundo_z, normal, k, cor, fundo):
    """Profundidade e normal de cada ponto → imagem, com luz de cima e sombra macia nos vincos."""
    h, w = fundo_z.shape
    mao = np.isfinite(fundo_z)
    luz = np.clip(normal @ md.unit((-0.45, -0.65, -0.75)), 0, 1)
    # sombra macia nos vincos: ponto bem mais fundo que a vizinhança fica escuro, e os dedos se separam da palma
    perto = max(2, int(k * 0.07))
    soma = lambda a: _media(np.where(mao, a, 0.0), perto)
    borra = soma(fundo_z) / np.maximum(_media(mao.astype(float), perto), 1e-6)
    z = np.where(mao, fundo_z, 0.0)
    vinco = np.clip(1 - np.maximum(z - borra, 0) / (0.22 * k), 0.6, 1)
    tom = ((0.42 + 0.62 * luz) * vinco)[..., None]
    tela = np.where(mao[..., None], np.clip(np.array(cor) * tom * (1, 0.97 + 0 * luz.mean(), 0.95), 0, 255), np.array(fundo))
    return Image.fromarray(tela.astype(np.uint8))


PASTA = Path(__file__).parent / "modelos"          # onde procurar a malha; via_mov.py troca pelo --modelos


def desenhar(v, lado, eixos, tamanho=(420, 420), escala=None, centro=None, cor=(224, 172, 142), fundo=(24, 26, 32), simples=False):
    """A mão do manequim humano, se a malha foi baixada; senão, a simples, de cápsulas. `escala` = pixels por palma."""
    import mao3d
    if not simples and mao3d.tem_malha(PASTA):
        return mao3d.desenhar(mao3d.carregar(lado, str(PASTA)), v, eixos, tamanho, escala, centro, fundo=fundo)
    w, h = tamanho
    k = escala or min(w, h) / 2.75
    p = esqueleto(v, lado) @ np.asarray(eixos).T
    meio = np.array(centro, float) if centro is not None else np.array((w, h)) / 2 - (p[9, :2] * 0.9) * k
    fundo_z = np.full((h, w), np.inf)
    normal = np.zeros((h, w, 3))
    for a, b, ra, rb in _capsulas(p):
        a2, b2 = a[:2] * k + meio, b[:2] * k + meio
        r = max(ra, rb) * k + 1
        x0, y0 = np.maximum(np.floor(np.minimum(a2, b2) - r), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(np.maximum(a2, b2) + r), (w, h)).astype(int)
        if x0 >= x1 or y0 >= y1:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1].astype(float)
        u = b2 - a2
        t = np.clip(((gx - a2[0]) * u[0] + (gy - a2[1]) * u[1]) / max(u @ u, 1e-9), 0, 1)
        raio = (ra + (rb - ra) * t) * k
        dx, dy = gx - a2[0] - t * u[0], gy - a2[1] - t * u[1]
        d2 = raio ** 2 - dx ** 2 - dy ** 2
        dz = np.sqrt(np.maximum(d2, 0))
        z = (a[2] + (b[2] - a[2]) * t) * k - dz
        perto = (d2 > 0) & (z < fundo_z[y0:y1, x0:x1])
        fundo_z[y0:y1, x0:x1][perto] = z[perto]
        normal[y0:y1, x0:x1][perto] = (np.stack((dx, dy, -dz), -1) / raio[..., None])[perto]
    return iluminar(fundo_z, normal, k, cor, fundo)


# ---------------------------------------------------------------- vídeo

def punho(eixos, neutro):
    """{dobra, desvia, gira} em graus em relação ao instante `neutro`, nos eixos da própria mão, que já são espelhados: o sinal é o
    mesmo nas duas. O giro do antebraço vem primeiro, e só ele passa de 90 graus: é assim que o punho de verdade se mexe."""
    r = np.asarray(neutro).T @ np.asarray(eixos)
    return {"dobra": float(np.degrees(np.arcsin(np.clip(-r[1, 2], -1, 1)))), "gira": float(np.degrees(np.arctan2(r[0, 2], r[2, 2]))),
            "desvia": -float(np.degrees(np.arctan2(r[1, 0], r[1, 1])))}


def eixos_do_punho(c):
    """A volta de `punho`: rotação nos eixos da mão."""
    import minecraft as mc
    return mc.de_euler((0, c.get("gira", 0.0), 0)) @ mc.de_euler((c.get("dobra", 0.0), 0, 0)) @ mc.de_euler((0, 0, -c.get("desvia", 0.0)))


def capturar(quadros, modelos, lado=None, inicio=None, neutro=0):
    """Vídeo de uma mão de perto → (curvas (F, CURVAS), pesos, avisos, lado, leituras, eixos)."""
    import rastreio
    modelo = rastreio.Modelo("mao", modelos)
    rs = rastreio.rastrear(modelo, quadros, inicio)
    rs = rs[0] if isinstance(rs, tuple) else rs
    vistos = np.array([r["presenca"] >= 0.5 for r in rs])
    if vistos.mean() < 0.3:
        raise SystemExit(f"Só achei a mão em {vistos.mean():.0%} do trecho; nada foi gravado. Filme de perto, com a mão inteira no quadro.")
    avisos = []
    if lado is None:
        lado = "e" if np.median([r["lateral"] for r, x in zip(rs, vistos) if x]) < 0.5 else "d"
        avisos.append(f"lado adivinhado: mão {'direita' if lado == 'd' else 'esquerda'}; se estiver trocado, use --lado")
    F = len(quadros)
    v, peso, eixos = np.zeros((F, len(cl.CURVAS))), np.zeros(F), [None] * F
    nome = "esquerda" if lado == "e" else "direita"
    for k, r in enumerate(rs):
        if not vistos[k]:
            continue
        p = md.alinhar_no_plano(r["mundo"], r["pontos"])
        eixos[k] = md.triedro_mao(p, nome)
        for a, x in ler(p, FOLGA).items():
            v[k, cl.COLUNA[f"mao_{lado}", a]] = x
        peso[k] = float(np.clip(r["presenca"], 0, 1)) * (1.0 if eixos[k][2, 2] < -0.25 else 0.45)      # dorso ou de lado vale menos
    ks = np.nonzero(vistos)[0]
    k0 = int(ks[np.abs(ks - neutro).argmin()])
    ant = np.zeros(3)
    for k in ks:
        c = punho(eixos[k], eixos[k0])
        x = np.array([c["dobra"], c["desvia"], c["gira"]])
        x[2] += 360 * np.round((ant[2] - x[2]) / 360)                 # o giro não pula de 180 para -180
        ant = x
        v[k, [cl.COLUNA[f"punho_{lado}", a] for a in ("dobra", "desvia", "gira")]] = x
    if (eixos[k0][2, 2] > -0.25):
        avisos.append("no instante neutro a palma não está de frente: o giro do punho sai em relação àquela posição")
    duvida = float(np.mean([e is not None and e[2, 2] > -0.25 for e in eixos]))
    if duvida > 0.3:
        avisos.append(f"{duvida:.0%} do trecho mostra o dorso ou a mão de lado: dedos menos confiáveis ali")
    if vistos.mean() < 0.9:
        avisos.append(f"mão medida em {vistos.mean():.0%} do trecho")
    return v, {f"mao_{lado}": peso, f"punho_{lado}": peso}, avisos, lado, rs, eixos, k0


def no_corpo(quadros, pontos_px, pesos, modelos):
    """Dedos das duas mãos de quem foi filmado de corpo inteiro → ({coluna: (F,)}, {junta: peso}, avisos). Só os dedos: o giro do punho
    precisa da mão de perto."""
    import dedos
    m = dedos.rastrear(quadros, pontos_px, pesos, modelos)
    curvas, peso, avisos = {}, {}, []
    for i, l in enumerate("ed"):
        visto = m["presenca"][:, i] >= 0.5
        lido = [ler(p, FOLGA) if ok else None for p, ok in zip(m["mundo"][:, i], visto)]
        for a in cl.LIMITES["mao"]:
            curvas[cl.COLUNA[f"mao_{l}", a]] = np.array([x[a] if x else 0.0 for x in lido])
        peso[f"mao_{l}"] = np.where(visto, m["presenca"][:, i], 0.0)
        if visto.mean() < 0.35:
            avisos.append(f"mao_{l}: vista em {visto.mean():.0%} do trecho; ficou aberta e parada")
    return curvas, peso, avisos
