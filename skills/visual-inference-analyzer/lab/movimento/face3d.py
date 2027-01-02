"""O rosto do manequim: a malha humana do MPFB (CC0) movida pelas curvas de rosto do clipe. EXPERIMENTAL.

    curvas do clipe (boca, olhos, sobrancelha, nariz) ─► formas de expressão (CC0) ─► vértices ─► desenho

Cada forma é um deslocamento de vértices feito por artistas do MakeHuman, para três grupos de traços; aqui vale a média
dos três. O desenho é simples de propósito: serve para conferir movimento, não para parecer alguém.
"""
import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# sobrancelha: as formas em 1 são discretas; gente levanta mais, e por isso 1 aqui vale cerca de 2 delas
GRUPOS = ("african", "asian", "caucasian")
# curva do clipe: (formas quando positiva, formas quando negativa). {l} = lado no MakeHuman
L = {"d": "right", "e": "left"}
RECEITA = {
    ("boca", "abre"): ({"mouth-open": 1.0}, None),
    ("boca", "sorri"): ({"mouth-corner-puller": 1.0}, {"mouth-depression": 1.0}),
    ("boca", "bico"): ({"mouth-protusion": 0.6, "mouth-pursing": 0.6}, None),
    ("boca", "estica"): ({"mouth-retraction": 1.0}, None),
    ("boca", "dentes"): ({"mouth-elevation": 1.0}, None),
    ("nariz", "franze"): ({"nose-left-elevation": 0.8, "nose-right-elevation": 0.8, "nose-compression": 0.4}, None),
    ("olhos", "arregala"): ({"eye-left-opened-up": 1.0, "eye-right-opened-up": 1.0}, None),
    **{(f"olho_{l}", "fecha"): ({f"eye-{n}-closure": 1.0}, None) for l, n in L.items()},
    **{(f"sobrancelha_{l}", "sobe"): ({f"eyebrows-{n}-up": 2.0}, {f"eyebrows-{n}-down": 1.6}) for l, n in L.items()},
    **{(f"sobrancelha_{l}", "dentro"): ({f"eyebrows-{n}-inner-up": 1.8}, None) for l, n in L.items()}}
PELE, LABIO, SOBRANCELHA = np.array((206, 176, 156.0)), np.array((176, 104, 100.0)), np.array((70, 52, 44.0))
OLHO_MAX = (28.0, 20.0)      # graus que o olho gira com lado = 1 e alto = 1


class Rosto3D:
    def __init__(self, pasta):
        pasta = Path(pasta)
        if not (pasta / "base.obj").is_file() or not any((pasta / "expressoes").glob("*.gz")):
            raise SystemExit(f"Falta a malha ou as expressões em {pasta}. Rode: python obter_modelos.py {pasta}")
        vertices, faces, grupo = [], {}, ""
        for linha in (pasta / "base.obj").read_text(encoding="utf-8").splitlines():
            t = linha.split()
            if not t:
                continue
            if t[0] == "v":
                vertices.append([float(x) for x in t[1:4]])
            elif t[0] == "g":
                grupo = t[1]
            elif t[0] == "f":
                faces.setdefault(grupo, []).append([int(x.split("/")[0]) - 1 for x in t[1:]])
        v = np.array(vertices)                                            # x: esquerda dele, y: cima, z: frente
        self.formas = {}
        for g in GRUPOS:
            for f in sorted((pasta / "expressoes").glob(f"{g}.*.target.gz")):
                nome = f.name.split(".")[1]
                d = self.formas.setdefault(nome, np.zeros_like(v))
                for linha in gzip.decompress(f.read_bytes()).decode("utf-8").splitlines():
                    if linha and not linha.startswith("#"):
                        i, x, y, z = linha.split()
                        d[int(i)] += np.array((float(x), float(y), float(z))) / len(GRUPOS)
        corpo = np.array(faces["body"])
        topo = v[corpo][:, :, 1].mean(1).max()
        olho = {s: np.array(faces[f"helper-{s}-eye"]) for s in "lr"}
        self.centro_olho = {s: (v[np.unique(f)].min(0) + v[np.unique(f)].max(0)) / 2 for s, f in olho.items()}
        self.raio_olho = {s: float(np.ptp(v[np.unique(f)], axis=0).max() / 2) for s, f in olho.items()}
        altura = topo - self.centro_olho["l"][1]                          # do olho ao alto da cabeça
        perto = v[corpo][:, :, 1].mean(1) > self.centro_olho["l"][1] - 1.45 * altura
        perto &= np.abs(v[corpo][:, :, 0].mean(1)) < 0.95 * altura
        self.quads = [("pele", corpo[perto])] + [("olho", f) for f in olho.values()] + \
            [("dente", np.array(faces[f"helper-{n}-teeth"])) for n in ("upper", "lower")] + [("lingua", np.array(faces["helper-tongue"]))]
        self.v, self.altura = v, altura
        meio = (self.centro_olho["l"] + self.centro_olho["r"]) / 2
        self.centro = np.array([0.0, meio[1] - 0.2 * altura, meio[2] - 0.6 * altura])
        self._pintar()

    def _pintar(self):
        """Cor de cada vértice: lábios e sobrancelhas saem de onde as formas mais mexem."""
        n = lambda nome: np.linalg.norm(self.formas[nome], axis=1)
        self.cor = np.repeat(PELE[None], len(self.v), 0)
        labio = n("mouth-eversion") + n("mouth-compression")
        self.cor += np.clip(1.6 * labio / labio.max() - 0.75, 0, 1)[:, None] * (LABIO - PELE)
        for s in ("left", "right"):
            m = n(f"eyebrows-{s}-up")
            self.cor += np.clip(m / (0.6 * m.max()) - 0.55, 0, 1)[:, None] * (SOBRANCELHA - self.cor)

    def deformar(self, curvas):
        """`curvas` = {(junta, ângulo): valor}. Devolve os vértices, de frente."""
        v = self.v.copy()
        c = dict(curvas)
        fecha = float(c.pop(("olhos", "fecha"), 0.0))                     # os dois olhos; cada lado pode fechar mais
        for l in "de":
            c[f"olho_{l}", "fecha"] = max(fecha, float(c.get((f"olho_{l}", "fecha"), 0.0)))
        for curva, x in c.items():
            if curva in RECEITA and abs(x) > 1e-3:
                mais, menos = RECEITA[curva]
                for nome, k in ((mais if x > 0 else menos) or {}).items():
                    v += abs(x) * k * self.formas[nome]
        return v

    def _iris(self, lado, olhar):
        """Anéis [(quads, cor)] da íris e da pupila, sobre a esfera do olho."""
        a, b = np.radians(olhar[0] * OLHO_MAX[0]), np.radians(olhar[1] * OLHO_MAX[1])
        f = np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
        x = np.cross((0, 1.0, 0), f)
        x /= np.linalg.norm(x)
        y = np.cross(f, x)
        t = np.linspace(0, 2 * np.pi, 17)
        anel = lambda g: self.centro_olho[lado] + self.raio_olho[lado] * 1.03 * (
            np.cos(np.radians(g)) * f + np.sin(np.radians(g)) * (np.cos(t)[:, None] * x + np.sin(t)[:, None] * y))
        sai = []
        for g0, g1, cor in ((0, 11, (18, 14, 14)), (11, 27, (92, 66, 46)), (27, 30, (40, 30, 26))):
            p, q = anel(g0), anel(g1)
            sai += [(np.array([p[i], p[i + 1], q[i + 1], q[i]]), cor) for i in range(16)]
        return sai

    def projetar(self, v, rot, tamanho):
        """(x, y na tela, profundidade na direção da câmera). `rot` gira a cabeça (colunas: esquerda dele, cima, frente)."""
        w, h = tamanho
        k = h / (2.75 * self.altura)
        p = (v - self.centro) @ rot.T
        return np.column_stack((w / 2 + p[:, 0] * k, h * 0.5 - p[:, 1] * k, p[:, 2]))

    def desenhar(self, curvas, virar=0.0, erguer=0.0, tombar=0.0, tamanho=(420, 420), fundo=(24, 26, 32), vertices=None):
        """Imagem do rosto. Ângulos da cabeça como no rosto.py (positivo: esquerda dele, queixo para cima, tomba à esquerda dele)."""
        v = self.deformar(curvas) if vertices is None else vertices
        rot = rotacao(virar, erguer, tombar)
        im = Image.new("RGB", tamanho, fundo)
        d = ImageDraw.Draw(im)
        tela = self.projetar(v, rot, tamanho)
        luz = np.array((0.0, 0.5, 0.866))                                   # de frente: luz de lado fazia o rastreador ver pior um dos olhos
        lista = []
        for tipo, q in self.quads:
            a = (v[q] @ rot.T)
            n = np.cross(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            frente = n[:, 2] > 0.0
            claro = 0.42 + 0.58 * np.clip(n @ luz, 0, 1)
            cor = {"pele": None, "olho": (232, 230, 226), "dente": (226, 220, 206), "lingua": (150, 70, 74)}[tipo]
            fundo_z = tela[q][:, :, 2].mean(1) - (0.0 if tipo == "pele" else 0.02 * self.altura if tipo != "olho" else 0.05 * self.altura)
            for i in np.nonzero(frente)[0]:
                c = self.cor[q[i]].mean(0) if cor is None else np.array(cor, float)
                lista.append((fundo_z[i], tela[q[i], :2], c * (claro[i] if tipo != "olho" else 0.75 + 0.25 * claro[i])))
        olhar = (float(curvas.get(("olhos", "lado"), 0)), float(curvas.get(("olhos", "alto"), 0)))
        for s in "lr":
            for pts, cor in self._iris(s, olhar):
                p = self.projetar(pts, rot, tamanho)
                lista.append((p[:, 2].mean() - 0.035 * self.altura, p[:, :2], np.array(cor, float)))
        for _, p, c in sorted(lista, key=lambda t: t[0]):
            c = tuple(int(min(255, x)) for x in c)
            d.polygon([tuple(x) for x in p], fill=c, outline=c)
        return im


def rotacao(virar, erguer, tombar):
    """Cabeça nos eixos da malha (x: esquerda dele, y: cima, z: frente), ângulos em graus."""
    a, b, c = np.radians((virar, -erguer, -tombar))
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return rz @ ry @ rx
