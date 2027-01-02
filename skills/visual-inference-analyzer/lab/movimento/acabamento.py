"""Acabamento de uma animação PRONTA, em .glb, no esqueleto dela mesma. EXPERIMENTAL.

    personagem.glb (Mixamo, Unreal ou o nosso) ─► quem é cada osso ─► efeitos ─► pé preso ─► o mesmo .glb com a animação "NOME_acabada" a mais

A animação original continua no arquivo. Malha, textura e os ossos que não mudam não são tocados. Não precisa de vídeo.

    pe        pé apoiado não desliza (foot locking, com o joelho resolvido por dois ossos)
    contra    o peito gira ao contrário das pernas (counter rotation); se a animação já gira, só completa o que falta
    atraso    antebraço, mão e cabeça chegam um pouco depois (overlapping action)
    antecipa  recuo antes e sobra depois do gesto (anticipation, follow-through)
    inclina   tronco inclinado para a frente, somado ao que existe (additive lean)
    preparo   agacha um pouco mais antes de sair do chão (anticipation com o corpo todo); só em pulo
    pouso     absorve a queda como mola amortecida, na medida da velocidade com que chega ao chão (landing recovery); só em pulo
    pairar    fica mais tempo no alto do pulo (hang time). Quebra a gravidade de propósito

Estilo não é erro: tudo menos `pe` é gosto, e alguém tem de olhar. Só `pe` corrige um defeito medido.
"""
import json
import re
import struct
from pathlib import Path

import numpy as np

import glb

FPS = 30
EFEITOS = {"contra": 5.0, "inclina": 4.0, "atraso": 1.0, "antecipa": 1.0, "preparo": 1.0, "pouso": 1.0, "pe": 1.0, "pairar": 1.0}     # ordem de aplicação e quanto é "1×"
ATRASOS = {"antebraco": 0.035, "mao": 0.07, "cabeca": 0.03}                              # s
ENTRA = 0.10                                                                             # s para o pé ser levado ao lugar e solto dele
_L = {"e": ("left", "l"), "d": ("right", "r")}
NOMES = {"quadril": ("hips", "pelvis"), "cabeca": ("head",), "pescoco": ("neck", "neck01", "neck1"),
         **{f"{p}_{l}": (f"{a}{m}", f"{u}{c}") for l, (a, c) in _L.items() for p, m, u in (
             ("ombro", "shoulder", "clavicle"), ("braco", "arm", "upperarm"), ("antebraco", "forearm", "lowerarm"), ("mao", "hand", "hand"),
             ("coxa", "upleg", "thigh"), ("canela", "leg", "calf"), ("pe", "foot", "foot"), ("ponta", "toebase", "ball"))}}
COLUNA = re.compile(r"spine0?\d*$")
PRECISA = ("quadril", "coxa_d", "coxa_e", "canela_d", "canela_e", "pe_d", "pe_e")


def _rot(q):
    """(..., 4) x y z w → (..., 3, 3)."""
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).reshape(*x.shape, 3, 3)


def _vezes(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack((aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz), -1)


_volta = lambda q: q * (-1, -1, -1, 1)


def _eixo(eixo, graus):
    """(F, 4): giro de `graus` (F,) em volta de `eixo` (3,) ou (F, 3)."""
    a = np.radians(np.atleast_1d(graus)) / 2
    e = np.broadcast_to(np.asarray(eixo, float) / np.linalg.norm(eixo, axis=-1, keepdims=True), (len(a), 3))
    return np.column_stack((e * np.sin(a)[:, None], np.cos(a)))


def _menor(a, b):
    """(F, 4): o menor giro que leva a direção `a` à `b`, (F, 3) cada."""
    a, b = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (a, b))
    q = np.column_stack((np.cross(a, b), 1 + (a * b).sum(-1)))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


class Animacao:
    """Uma animação do arquivo, em quadros iguais. `q`, `t`, `s` (F, nós, ·) = local de cada nó; `mundo()` = onde cada um está."""

    def __init__(self, caminho, nome=None):
        self.caminho = Path(caminho)
        try:
            self.g, tabela = glb.ler(caminho)
        except (ValueError, OSError, struct.error, KeyError) as e:
            raise SystemExit(f"{caminho}: não consegui ler como .glb ({e}). Exporte como glTF binário (.glb).") from None
        animacoes = self.g.get("animations", [])
        if not animacoes:
            raise SystemExit(f"{caminho} não tem animação dentro.")
        nomes = [a.get("name", f"animacao_{i}") for i, a in enumerate(animacoes)]
        if nome is None and len(nomes) > 1:
            raise SystemExit(f"{caminho} tem várias animações; escolha com --animacao: {', '.join(nomes)}")
        if nome is not None and nome not in nomes:
            raise SystemExit(f"não há animação '{nome}'; existem: {', '.join(nomes)}")
        self.indice = nomes.index(nome) if nome else 0
        self.nome, a = nomes[self.indice], animacoes[self.indice]
        nos = self.g["nodes"]
        self.pai = np.full(len(nos), -1)
        for i, n in enumerate(nos):
            for f in n.get("children", []):
                self.pai[f] = i
        self.ordem = []
        while len(self.ordem) < len(nos):
            self.ordem += [i for i in range(len(nos)) if i not in self.ordem and (self.pai[i] < 0 or self.pai[i] in self.ordem)]
        entradas = {s["input"]: tabela(s["input"]) for s in a["samplers"]}
        self.inicio = min(float(x[0]) for x in entradas.values())
        self.dura = max(float(x[-1]) for x in entradas.values()) - self.inicio
        if self.dura < 3 / FPS:
            raise SystemExit(f"'{self.nome}' é uma pose parada, não uma animação.")
        F = int(round(self.dura * FPS)) + 1
        self.tempo = np.linspace(0, self.dura, F)
        base = lambda campo, padrao: np.repeat(np.array([n.get(campo, padrao) for n in nos], float)[None], F, 0)
        self.t, self.q, self.s = base("translation", (0, 0, 0)), base("rotation", (0, 0, 0, 1)), base("scale", (1, 1, 1))
        if any("matrix" in nos[i] for i in range(len(nos))):
            for i, n in enumerate(nos):
                if "matrix" in n:
                    m = np.array(n["matrix"], float).reshape(4, 4).T
                    escala = np.linalg.norm(m[:3, :3], axis=0)
                    self.t[:, i], self.s[:, i], self.q[:, i] = m[:3, 3], escala, glb.quat(m[:3, :3] / escala)
        for c in a["channels"]:
            campo, no = c["target"]["path"], c["target"].get("node")
            if no is None or campo == "weights":
                continue
            s = a["samplers"][c["sampler"]]
            x, y = entradas[s["input"]] - self.inicio, tabela(s["output"]).astype(float)
            if s.get("interpolation") == "CUBICSPLINE":
                y = y[1::3]
            if campo == "rotation":
                for k in range(1, len(y)):
                    if y[k] @ y[k - 1] < 0:
                        y[k] *= -1
            if s.get("interpolation") == "STEP":
                v = y[np.clip(np.searchsorted(x, self.tempo, "right") - 1, 0, len(x) - 1)]
            else:
                v = np.column_stack([np.interp(self.tempo, x, y[:, k]) for k in range(y.shape[1])])
            {"translation": self.t, "rotation": self.q, "scale": self.s}[campo][:, no] = v
        self.q /= np.linalg.norm(self.q, axis=-1, keepdims=True)
        self.original, self.t_original, self.relogio = self.q.copy(), self.t.copy(), None
        self._papeis()
        # repete? a última pose é a primeira (o lugar do quadril não conta: pode andar)
        dif = 2 * np.degrees(np.arccos(np.clip(np.abs((self.q[0] * self.q[-1]).sum(-1)), 0, 1)))
        self.ciclo = bool(max(dif[i] for i in self.osso.values()) < 6)

    def _papeis(self):
        nos, self.osso = self.g["nodes"], {}
        juntas = set(j for s in self.g.get("skins", []) for j in s["joints"]) or set(range(len(nos)))
        limpo = {i: re.sub(r"[^a-z0-9]", "", nos[i].get("name", "").split(":")[-1].lower()) for i in juntas}
        for papel, nomes in NOMES.items():
            achou = [i for i in juntas if limpo[i].removeprefix("mixamorig") in nomes]
            if achou:
                self.osso[papel] = achou[0]
        self.coluna = [i for i in self.ordem if i in juntas and COLUNA.fullmatch(limpo[i].removeprefix("mixamorig"))]
        falta = [p for p in PRECISA if p not in self.osso]
        if falta:
            raise SystemExit(f"{self.caminho.name}: não reconheci {', '.join(falta)}. Entendo os nomes do Mixamo (LeftUpLeg...), do Unreal (thigh_l...) e os "
                             f"nossos. Ossos do arquivo: {', '.join(nos[i].get('name', '?') for i in sorted(juntas))[:400]}")

    def mundo(self):
        """(rotações (F, nós, 4), posições (F, nós, 3))."""
        F, n = self.q.shape[:2]
        R, P, S = np.zeros((F, n, 4)), np.zeros((F, n, 3)), np.ones((F, n, 3))
        for i in self.ordem:
            p = self.pai[i]
            if p < 0:
                R[:, i], P[:, i], S[:, i] = self.q[:, i], self.t[:, i], self.s[:, i]
            else:
                R[:, i], S[:, i] = _vezes(R[:, p], self.q[:, i]), S[:, p] * self.s[:, i]
                P[:, i] = P[:, p] + (_rot(R[:, p]) @ (S[:, p] * self.t[:, i])[..., None])[..., 0]
        return R, P

    def girar(self, no, giro, R=None):
        """Gira o osso `no` (e o que pende dele) pelo giro de mundo `giro` (F, 4)."""
        R = self.mundo()[0] if R is None else R
        pai = R[:, self.pai[no]] if self.pai[no] >= 0 else np.tile((0, 0, 0, 1.0), (len(self.q), 1))
        self.q[:, no] = _vezes(_volta(pai), _vezes(giro, R[:, no]))

    def mover(self, no, d):
        """Desloca o osso `no` (e o que pende dele) por `d` (F, 3), no mundo."""
        R, escala, p = self.mundo()[0], np.ones((len(self.q), 3)), self.pai[no]
        k = p
        while k >= 0:
            escala, k = escala * self.s[:, k], self.pai[k]
        self.t[:, no] += d / escala if p < 0 else (_rot(_volta(R[:, p])) @ d[..., None])[..., 0] / escala

    def frente(self, P):
        """(frente, esquerda) do personagem no chão, média da animação. glTF: Y é para cima."""
        lado = (P[:, self.osso["coxa_e"]] - P[:, self.osso["coxa_d"]]).mean(0) * (1, 0, 1)
        lado /= np.linalg.norm(lado)
        return np.cross(lado, (0, 1.0, 0)), lado

    def perna(self, P):
        o = self.osso
        return float(np.median(np.linalg.norm(P[:, o["coxa_d"]] - P[:, o["canela_d"]], axis=1) + np.linalg.norm(P[:, o["canela_d"]] - P[:, o["pe_d"]], axis=1)))


# ---------------------------------------------------------------- pé no chão

def apoios(a, P):
    """{lado: (F,) apoiado?}, ponto que apoia de cada lado e a velocidade do chão (esteira) em unidades/s no plano."""
    perna, sola = a.perna(P), {l: P[:, a.osso.get(f"ponta_{l}", a.osso[f"pe_{l}"])] for l in "de"}
    dt = a.tempo[1]
    baixo = min(np.percentile(s[:, 1], 5) for s in sola.values())
    vel = {l: np.gradient(s, dt, axis=0) for l, s in sola.items()}
    perto = {l: sola[l][:, 1] - baixo < 0.05 * perna for l in "de"}
    juntos = np.vstack([vel[l][perto[l]][:, [0, 2]] for l in "de"])
    chao = np.zeros(2)
    if len(juntos) >= 6:
        chao = np.median(juntos, 0)
        for _ in range(10):                                              # a velocidade mais comum entre os pés baixos
            d = np.linalg.norm(juntos - chao, axis=1)
            chao = np.median(juntos[d <= max(np.percentile(d, 60), 1e-6)], 0)
    if not a.ciclo and np.linalg.norm(chao) <= 0.25 * perna:
        chao = np.zeros(2)                                                 # não é esteira: era a média do próprio escorregão
    if np.linalg.norm(chao) <= 0.25 * perna:                               # parado, a junta da ponta fica mais alta ou mais baixa conforme o pé inclina
        perto = {l: sola[l][:, 1] - baixo < 0.10 * perna for l in "de"}
    toca = {}
    for l in "de":
        # chão parado: o pé que apoia pode patinar bastante e ainda ser apoio; o que passa no ar vai a mais de 1 perna por segundo
        limite = 0.55 * np.linalg.norm(chao) if np.linalg.norm(chao) > 0.25 * perna else 1.1 * perna
        c = perto[l] & (np.linalg.norm(vel[l][:, [0, 2]] - chao, axis=1) < limite) & (np.abs(vel[l][:, 1]) < 0.9 * perna)
        for falha in (1, 2):                                             # piscada de um ou dois quadros no meio do apoio não o parte em dois
            volta = np.roll if a.ciclo else lambda x, k: np.concatenate((np.zeros(k, bool), x[:-k])) if k > 0 else np.concatenate((x[-k:], np.zeros(-k, bool)))
            c = c | (volta(c, falha) & volta(c, -1)) | (volta(c, 1) & volta(c, -falha))
        toca[l] = c
    return toca, sola, chao


def trechos(c, ciclo, minimo=3):
    """[índices] de cada apoio seguido; no ciclo, o que passa da ponta continua do começo (o último quadro é o primeiro)."""
    n = len(c) - 1 if ciclo else len(c)
    sai, ini = [], None
    if ciclo and c[:n].all():
        return [np.arange(n)]
    comeco = next(k for k in range(n) if not c[k - 1]) if ciclo and c[:n].any() else 0
    for k in range(comeco, comeco + n + (not ciclo)):
        v = c[k % n] if ciclo else (k < n and c[k])
        if v and ini is None:
            ini = k
        if not v and ini is not None:
            sai.append(np.arange(ini, k))
            ini = None
    if ini is not None:
        sai.append(np.arange(ini, comeco + n))
    return [x for x in sai if len(x) >= minimo]


def escorrega(a):
    """cm que o pé apoiado desliza, média por apoio, com a perna valendo 0,85 m (o arquivo pode estar em qualquer unidade)."""
    P = a.mundo()[1]
    toca, sola, chao = apoios(a, P)
    return _escorrega(a, P, toca, sola, chao)


def _escorrega(a, P, toca, sola, chao):
    soma = [np.abs(np.diff(_sem_chao(a, sola[l], k, chao), axis=0)).sum() for l in "de" for k in trechos(toca[l], a.ciclo)]
    return round(float(np.mean(soma)) / a.perna(P) * 85, 1) if soma else None


def _sem_chao(a, p, k, chao):
    """Caminho do pé no trecho `k`, descontada a esteira."""
    n = len(p) - 1 if a.ciclo else len(p)
    return p[k % n][:, [0, 2]] - chao * (k * a.tempo[1])[:, None]


def prender(a, quanto=1.0):
    """O pé apoiado fica num ponto só do chão. Coxa e joelho acompanham; o pé continua virado como estava."""
    R, P = a.mundo()
    toca, sola, chao = apoios(a, P)
    F, n = len(a.tempo), len(a.tempo) - 1 if a.ciclo else len(a.tempo)
    usados, entra = 0, max(1, int(round(ENTRA * FPS)))
    for l in "de":
        falta = np.zeros((F, 3))
        lista = trechos(toca[l], a.ciclo)
        nos, valores = [], []
        for k in lista:
            x = _sem_chao(a, sola[l], k, chao)
            nos += list(k)
            valores += list(np.median(x, 0) - x)
            usados += 1
        if not nos:
            continue
        nos, valores = np.array(nos), np.array(valores)
        # no ar a correção some em `entra` quadros; entre dois apoios próximos ela passa de uma para a outra
        if a.ciclo:
            nos, valores = np.concatenate((nos - n, nos, nos + n)), np.tile(valores, (3, 1))
        o = np.argsort(nos)
        nos, valores = nos[o], valores[o]
        for k in range(F):
            i = np.searchsorted(nos, k)
            if i < len(nos) and nos[i] == k:
                falta[k, [0, 2]] = valores[i]
                continue
            antes, depois = nos[max(i - 1, 0)], nos[min(i, len(nos) - 1)]
            p = []
            for j, d in ((min(i, len(nos) - 1), abs(depois - k)), (max(i - 1, 0), abs(k - antes))):
                u = max(0.0, 1 - d / (entra + 1))
                p.append((u * u * (3 - 2 * u), valores[j]))
            total = sum(x for x, _ in p)
            falta[k, [0, 2]] = (sum(x * v for x, v in p) / max(total, 1.0)) if total else 0
        _levar(a, l, falta * quanto)
    return usados


def _levar(a, l, falta):
    """Dois ossos (coxa, canela) levam o tornozelo a onde estava + `falta`, com o joelho no mesmo plano."""
    R, P = a.mundo()
    c, j, p = (a.osso[f"{x}_{l}"] for x in ("coxa", "canela", "pe"))
    q, jo, t = P[:, c], P[:, j], P[:, p]
    alvo = t + falta
    L1, L2 = np.linalg.norm(jo - q, axis=1), np.linalg.norm(t - jo, axis=1)
    d = alvo - q
    dist = np.linalg.norm(d, axis=1)
    novo = np.clip(dist, np.abs(L1 - L2) * 1.001, np.maximum(np.linalg.norm(t - q, axis=1), (L1 + L2) * 0.999))
    eixo = np.cross(jo - q, t - jo)
    reto = np.linalg.norm(eixo, axis=1) < 1e-4 * L1 * L2
    eixo[reto] = a.frente(P)[1]
    ang = lambda x, y, z: np.degrees(np.arccos(np.clip((x * x + y * y - z * z) / (2 * x * y), -1, 1)))      # ângulo entre os lados x e y
    dobra = ang(L1, L2, np.linalg.norm(t - q, axis=1)) - ang(L1, L2, novo)
    a.girar(j, _eixo(eixo, dobra), R)
    R2, P2 = a.mundo()
    a.girar(c, _menor(P2[:, p] - q, d), R2)
    R3, _ = a.mundo()
    a.q[:, p] = _vezes(_volta(R3[:, a.pai[p]]), R[:, p])                 # o pé não gira


# ---------------------------------------------------------------- estilo

def ritmo(a, P):
    """(F,) de -1 a 1: quanto o pé esquerdo está à frente do direito, e o tamanho do passo em pernas."""
    frente, _ = a.frente(P)
    x = (P[:, a.osso["pe_e"]] - P[:, a.osso["pe_d"]]) @ frente
    x = x - (x.max() + x.min()) / 2
    return x / max(np.abs(x).max(), 1e-9), float(np.ptp(x) / 2 / a.perna(P))


def contra(a, graus):
    """O peito gira contra as pernas até `graus` para cada lado; conta o que a animação já tem."""
    if not a.coluna or "ombro_d" not in a.osso and "braco_d" not in a.osso:
        return "sem coluna ou ombros reconhecidos"
    R, P = a.mundo()
    x, passo = ritmo(a, P)
    if passo < 0.15:
        return "as pernas não andam nesta animação"
    frente, lado = a.frente(P)
    ponta = "braco" if "braco_d" in a.osso else "ombro"
    o = (P[:, a.osso[f"{ponta}_e"]] - P[:, a.osso[f"{ponta}_d"]]) * (1, 0, 1)
    tem = np.degrees(np.arctan2(-(o @ frente), o @ lado))
    ja = float(np.polyfit(x, tem - tem.mean(), 1)[0])
    falta = graus - ja
    if falta <= 0.5:
        return f"já gira {ja:.0f}°; nada a somar"
    for i, no in enumerate(a.coluna):
        a.girar(no, _eixo((0, 1.0, 0), falta * x / len(a.coluna)))
    if "pescoco" in a.osso:
        a.girar(a.osso["pescoco"], _eixo((0, 1.0, 0), -falta * x))          # o rosto continua olhando para a frente
    return f"girava {ja:.0f}°, agora {graus:.0f}° para cada lado"


def inclina(a, graus):
    if not a.coluna:
        return "sem coluna reconhecida"
    _, lado = a.frente(a.mundo()[1])
    for no in a.coluna:
        a.girar(no, _eixo(lado, np.full(len(a.tempo), graus / len(a.coluna))))
    if "pescoco" in a.osso:
        a.girar(a.osso["pescoco"], _eixo(lado, np.full(len(a.tempo), -0.7 * graus)))
    return f"{graus:.0f}° para a frente"


def atraso(a, quanto):
    """Cada osso da ponta lê a própria curva um pouco antes: a mão termina depois do braço."""
    feitos = []
    for papel, s in ATRASOS.items():
        for no in [a.osso[p] for p in (papel, f"{papel}_d", f"{papel}_e") if p in a.osso]:
            t = a.tempo - s * quanto
            t = t % a.dura if a.ciclo else np.clip(t, 0, None)
            q = a.q[:, no].copy()
            for k in range(1, len(q)):
                if q[k] @ q[k - 1] < 0:
                    q[k] *= -1
            if a.ciclo and q[0] @ q[-1] < 0:
                continue                                                 # não dá para emendar as pontas: fica como estava
            v = np.column_stack([np.interp(t, a.tempo, q[:, c]) for c in range(4)])
            a.q[:, no] = v / np.linalg.norm(v, axis=1, keepdims=True)
            feitos.append(papel)
    return f"{', '.join(dict.fromkeys(feitos))}: até {max(ATRASOS.values()) * quanto * 1000:.0f} ms depois" if feitos else "sem braços reconhecidos"


def antecipa(a, quanto):
    """x − A·(aceleração alisada): recua antes de partir e passa um pouco ao chegar. Braços e tronco."""
    sigma = 0.09 * FPS
    r = np.arange(-int(4 * sigma), int(4 * sigma) + 1)
    g = np.exp(-r ** 2 / (2 * sigma ** 2))
    g = (r ** 2 / sigma ** 2 - 1) * g / g.sum()                            # segunda derivada do sino, sem unidade
    g -= g.mean()
    for no in [*a.coluna, *(a.osso[p] for p in a.osso if p.startswith(("braco", "antebraco")))]:
        q = a.q[:, no].copy()
        for k in range(1, len(q)):
            if q[k] @ q[k - 1] < 0:
                q[k] *= -1
        m = len(r) // 2
        if a.ciclo and q[0] @ q[-1] > 0:
            cheio = np.stack([q[k % (len(q) - 1)] for k in range(-m, len(q) + m)])
        else:
            cheio = np.pad(q, ((m, m), (0, 0)), mode="edge")
        v = q - 0.6 * quanto * np.column_stack([np.convolve(cheio[:, c], g, "valid") for c in range(4)])
        a.q[:, no] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return "recuo antes e sobra depois, em braços e tronco"


# ---------------------------------------------------------------- pulo: precisa saber onde está o chão

def voos(a, P):
    """[(quadro em que sai, quadro em que chega)] dos pulos inteiros. Chão = a altura mais baixa em que os pés ficam."""
    baixo = np.min([P[:, a.osso[x]][:, 1] - np.percentile(P[:, a.osso[x]][:, 1], 10) for l in "de" for x in (f"ponta_{l}", f"pe_{l}") if x in a.osso], 0)
    return [(k[0] - 1, k[-1] + 1) for k in trechos(baixo > 0.03 * a.perna(P), False, 4) if k[0] > 0 and k[-1] < len(baixo) - 1]


def _baixar(a, quanto):
    """O quadril desce `quanto` (F,) e os pés ficam onde estavam: quem dobra são os joelhos."""
    d = np.zeros((len(quanto), 3))
    d[:, 1] = -quanto
    a.mover(a.osso["quadril"], d)
    for l in "de":
        _levar(a, l, -d)


def _agachar(a, soma):
    """Baixa sem passar de 35% da perna nem chegar perto de encostar a coxa na canela."""
    P = a.mundo()[1]
    alto = np.min([np.linalg.norm(P[:, a.osso[f"coxa_{l}"]] - P[:, a.osso[f"pe_{l}"]], axis=1) for l in "de"], 0)
    _baixar(a, np.minimum(soma, np.clip(alto - 0.55 * a.perna(P), 0, 0.35 * a.perna(P))))


def preparo(a, quanto):
    P = a.mundo()[1]
    v, soma = voos(a, P), np.zeros(len(a.tempo))
    for sai, _ in v:
        ini = max(0, sai - int(0.9 * FPS))
        if sai - ini > 6:                                                # aprofunda o agachamento que já existe; sem nenhum, cria um no meio
            q = P[ini:sai + 1, a.osso["quadril"], 1]
            fundo = ini + int(q.argmin()) if 2 < q.argmin() < len(q) - 3 else (ini + sai) // 2
            x = np.interp(np.arange(ini, sai + 1), (max(ini, fundo - int(0.35 * FPS)), fundo, min(sai, fundo + int(0.35 * FPS))), (0, 0.5, 1))
            soma[ini:sai + 1] += 0.07 * quanto * a.perna(P) * np.sin(np.pi * x) ** 2
    _agachar(a, soma)
    return f"agacha mais antes de {len(v)} pulo(s)" if v else "nenhum pulo: nada mudou"


def pouso(a, quanto):
    """Mola com amortecimento crítico: quem chega a `v` afunda v·t·e^(−t/τ). Queda maior, joelho mais dobrado."""
    P = a.mundo()[1]
    v, soma, tau, m = voos(a, P), np.zeros(len(a.tempo)), 0.11, a.perna(P) / 0.85
    for i, (_, chega) in enumerate(v):
        fim = v[i + 1][0] if i + 1 < len(v) else len(a.tempo) - 1
        q = P[:, a.osso["quadril"], 1]
        cai = np.clip((q[max(chega - 3, 0)] - q[chega]) / (min(3, chega) * a.tempo[1]), 0, 6 * m)
        s = np.arange(fim - chega + 1) * a.tempo[1]
        x = cai * s * np.exp(-s / tau) * quanto
        soma[chega:fim + 1] += x * np.clip((s[-1] - s) / 0.1, 0, 1)
    _agachar(a, soma)
    return f"absorve a queda de {len(v)} pulo(s)" if v else "nenhum pulo: nada mudou"


def pairar(a, quanto):
    """Estica o tempo no alto do pulo: as poses são as mesmas, mostradas mais devagar no meio do voo."""
    v, ritmo = voos(a, a.mundo()[1]), np.ones(len(a.tempo))
    for sai, chega in v:
        ritmo[sai:chega + 1] += 0.5 * quanto * np.sin(np.pi * np.linspace(0, 1, chega - sai + 1)) ** 2
    if not v:
        return "nenhum pulo: nada mudou"
    a.relogio = np.concatenate(([0.0], np.cumsum((ritmo[1:] + ritmo[:-1]) / 2 * a.tempo[1])))
    return f"{a.relogio[-1] - a.dura:.2f} s a mais no ar em {len(v)} pulo(s); a queda deixa de ser a da gravidade, de propósito"


# ---------------------------------------------------------------- tudo junto

def ler_efeitos(texto, ciclo):
    """ "pe,contra=8" → {efeito: quanto}. Vazio = o que costuma servir para o tipo de animação."""
    if not texto:
        return {"contra": EFEITOS["contra"], "atraso": 1.0, "pe": 1.0} if ciclo else {"atraso": 1.0, "antecipa": 1.0, "pe": 1.0}
    sai = {}
    for p in texto.split(","):
        nome, _, v = p.strip().partition("=")
        if nome not in EFEITOS:
            raise SystemExit(f"efeito '{nome}' não existe; use {', '.join(EFEITOS)}, com =número se quiser (contra=8, inclina=3)")
        try:
            sai[nome] = float(v) if v else EFEITOS[nome]
        except ValueError:
            raise SystemExit(f"'{p}': depois do = vai um número") from None
        teto = {"contra": 20, "inclina": 30}.get(nome, 3)
        if not 0 <= sai[nome] <= teto:
            raise SystemExit(f"{nome} vai de 0 a {teto}")
    return sai


def acabar(caminho, nome=None, efeitos=""):
    """(animação com os efeitos, recibo)."""
    a = Animacao(caminho, nome)
    pedido, recibo = ler_efeitos(efeitos, a.ciclo), {"animacao": a.nome, "duracao_s": round(a.dura, 2), "repete": a.ciclo, "efeitos": {}}
    P = a.mundo()[1]
    contato = apoios(a, P)
    recibo["escorrega_cm_por_apoio"] = {"antes": _escorrega(a, P, *contato)}
    for e in EFEITOS:
        if e in pedido and e not in ("pe", "pairar"):
            recibo["efeitos"][e] = {"contra": contra, "inclina": inclina, "atraso": atraso, "antecipa": antecipa,
                                      "preparo": preparo, "pouso": pouso}[e](a, pedido[e])
    if pedido.get("pe"):
        n = prender(a, min(pedido["pe"], 1.0))
        recibo["efeitos"]["pe"] = f"{n} apoio(s) presos" if n else "nenhum apoio claro no chão; pernas não mudaram"
    if "pairar" in pedido:
        recibo["efeitos"]["pairar"] = pairar(a, pedido["pairar"])
    P = a.mundo()[1]
    sola = {l: P[:, a.osso.get(f"ponta_{l}", a.osso[f"pe_{l}"])] for l in "de"}
    recibo["escorrega_cm_por_apoio"]["depois"] = _escorrega(a, P, contato[0], sola, contato[2])      # nos mesmos quadros de antes
    return a, recibo


def gravar(a, destino, trocar=False):
    """O arquivo de entrada com uma animação a mais, ou com ela no lugar da original (`trocar`). Só os giros que mudaram são números novos."""
    b = a.caminho.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    dados = b[28 + n:28 + n + struct.unpack("<I", b[20 + n:24 + n])[0]]
    g = json.loads(json.dumps(a.g))
    P = glb.Pacote()
    P.dados, P.vistas, P.acessos = dados[:g["buffers"][0]["byteLength"]], g["bufferViews"], g["accessors"]
    velha = g["animations"][a.indice]
    amostras, canais = list(velha["samplers"]), []
    mudou = [i for i in range(len(g["nodes"])) if np.abs(np.abs((a.q[:, i] * a.original[:, i]).sum(-1)) - 1).max() > 1e-7]
    relogio = a.tempo if a.relogio is None else a.relogio
    tempo = P.por(relogio + a.inicio, "SCALAR", 5126, None, True)
    andou = [i for i in range(len(g["nodes"])) if np.abs(a.t[:, i] - a.t_original[:, i]).max() > 1e-9]
    for i in mudou:
        q = a.q[:, i].copy()
        for k in range(1, len(q)):
            if q[k] @ q[k - 1] < 0:
                q[k] *= -1
        amostras.append({"input": tempo, "output": P.por(q, "VEC4"), "interpolation": "LINEAR"})
        canais.append({"sampler": len(amostras) - 1, "target": {"node": i, "path": "rotation"}})
    for i in andou:
        amostras.append({"input": tempo, "output": P.por(a.t[:, i], "VEC3"), "interpolation": "LINEAR"})
        canais.append({"sampler": len(amostras) - 1, "target": {"node": i, "path": "translation"}})
    novos = {(c["target"]["node"], c["target"]["path"]) for c in canais}
    fica = [c for c in velha["channels"] if (c["target"].get("node"), c["target"]["path"]) not in novos]
    if a.relogio is not None:                                            # o que não mudou de pose também segue o relógio novo
        ler = glb.ler(a.caminho)[1]
        for j in sorted({c["sampler"] for c in fica}):
            x = np.interp(ler(velha["samplers"][j]["input"]).ravel() - a.inicio, a.tempo, relogio) + a.inicio
            amostras[j] = {**amostras[j], "input": P.por(x, "SCALAR", 5126, None, True)}
    canais += fica
    usadas = sorted({c["sampler"] for c in canais})
    nomes, novo = {x.get("name") for x in g["animations"]}, f"{a.nome}_acabada"
    while novo in nomes:
        novo += "_2"
    pronta = {"name": a.nome if trocar else novo, "samplers": [amostras[i] for i in usadas], "channels": [{**c, "sampler": usadas.index(c["sampler"])} for c in canais]}
    if trocar:
        g["animations"][a.indice] = pronta
    else:
        g["animations"].append(pronta)
    return P.gravar(destino, g), pronta["name"]
