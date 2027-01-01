"""As duas mãos do manequim humano (MakeHuman/MPFB, CC0), separadas do corpo e movidas pelos números do clipe. EXPERIMENTAL.

    base.obj + rig + pesos ─► Mao3D(lado): só a mão e um pedaço do antebraço ─► deformar(números) ─► desenho ou .glb com ossos e animação

Cada mão tem 16 ossos: a palma e três por dedo. O tamanho dos ossos é o da malha; os ângulos vêm de `maos.esqueleto`, então o
mesmo clipe serve para a mão simples, para esta e para outro boneco. Dados CC0; o código do MPFB (GPL) não é usado.
"""
import functools
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

import clipe as cl
import malha
import maos
import medidas as md

DEDOS = ("thumb", "index", "middle", "ring", "pinky")
OSSOS = ("mao", *(f"{d}_{i}" for d in DEDOS for i in (1, 2, 3)))
PAI = [-1] + [0 if i == 0 else 3 * d + i for d in range(5) for i in range(3)]
NOMES = ("palma", *(f"{d}_{i}" for d in ("polegar", "indicador", "medio", "anelar", "mindinho") for i in (1, 2, 3)))
PELE = np.array((222, 176, 150.0))


@functools.lru_cache(maxsize=2)
def _dados(pasta):
    pasta, v, faces, grupo = Path(pasta), [], {}, ""
    for linha in (pasta / "base.obj").read_text(encoding="utf-8").splitlines():
        t = linha.split()
        if not t:
            continue
        if t[0] == "v":
            v.append([float(x) for x in t[1:4]])
        elif t[0] == "g":
            grupo = t[1]
        elif t[0] == "f":
            faces.setdefault(grupo, []).append([int(x.split("/")[0]) - 1 for x in t[1:]])
    v = np.array(v)
    juntas = {n: v[np.unique(np.array(f))].mean(0) for n, f in faces.items() if n.startswith("joint-")}
    pesos = json.loads((pasta / "weights.game_engine.json").read_text(encoding="utf-8"))["weights"]
    return v, np.array(faces["body"]), juntas, pesos


def tem_malha(pasta):
    return all((Path(pasta) / n).is_file() for n in ("base.obj", "weights.game_engine.json"))


class Mao3D:
    """`v` vértices nos eixos da mão (X polegar, Y dedos, Z fora da palma; palma = 1), `quads`, `pesos` (V, 16), `juntas` (16, 3)."""

    def __init__(self, lado, pasta):
        v, corpo, juntas, pesos = _dados(str(pasta))
        s = {"d": "r", "e": "l"}[lado]
        self.lado = lado
        p = np.zeros((21, 3))                                           # os 21 pontos na pose de descanso da malha
        p[0] = juntas[f"joint-{s}-hand"]
        for d in range(5):
            for i in range(4):
                p[1 + 4 * d + i] = juntas[f"joint-{s}-finger-{d + 1}-{i + 1}"]
        eixos = md.triedro_mao(p, "direita" if lado == "d" else "esquerda")
        self.palma = float(np.linalg.norm(p[9] - p[0]))                   # em unidades da malha (1 = 10 cm)
        para = lambda q: (q - p[0]) @ eixos / self.palma
        self.p = para(p)
        W = np.zeros((len(v), 17))
        for i, n in enumerate((f"hand_{s}", *(f"{d}_0{k}_{s}" for d in DEDOS for k in (1, 2, 3)), f"lowerarm_{s}")):
            for k, x in pesos[n]:
                W[int(k), i] = x
        q = para(v)
        fica = (W[:, :16].sum(1) > 0.02) | ((W[:, 16] > 0.3) & (q[:, 1] > -0.95))
        quads = corpo[fica[corpo].all(1)]
        usados, self.quads = np.unique(quads, return_inverse=True)
        self.quads = self.quads.reshape(-1, 4)
        self.v = q[usados]
        W = W[usados]
        W[:, 0] += W[:, 16]                                            # o antebraço acompanha a palma: aqui ele é só o toco
        self.pesos = W[:, :16] / W[:, :16].sum(1, keepdims=True)
        self.juntas = np.vstack([self.p[0], *(self.p[1 + 4 * d + i] for d in range(5) for i in range(3))])
        if np.sign(np.linalg.det(eixos)) < 0:                          # mão esquerda: os eixos são espelhados, as faces também
            self.quads = self.quads[:, ::-1]
        self._tampar()

    def _tampar(self):
        """Corte reto no antebraço, com tampa: sem ela o arquivo sai oco e a borda, serrilhada."""
        arestas = np.vstack([self.quads[:, [i, (i + 1) % 4]] for i in range(4)])
        ida = {(int(a), int(b)) for a, b in arestas if a != b}
        borda = [(a, b) for a, b in ida if (b, a) not in ida]
        if not borda:
            return
        pontos = sorted({a for par in borda for a in par})
        corte = float(self.v[pontos, 1].max())
        self.v[:, 1] = np.maximum(self.v[:, 1], corte)                     # o que passa do corte vai para o plano dele
        centro = len(self.v)
        self.v = np.vstack((self.v, self.v[pontos].mean(0)))
        self.pesos = np.vstack((self.pesos, np.eye(16)[:1]))
        self.quads = np.vstack((self.quads, [(centro, b, a, a) for a, b in borda]))

    def rotacoes(self, curvas):
        """(16, 3, 3): quanto cada osso gira em relação ao descanso da malha, nos eixos da mão."""
        alvo, R = maos.esqueleto(curvas, self.lado), np.repeat(np.eye(3)[None], 16, 0)
        for d in range(5):
            pai = np.eye(3)
            for i in range(3):
                a = 1 + 4 * d + i
                osso, quer = pai @ (self.p[a + 1] - self.p[a]), alvo[a + 1] - alvo[a]
                pai = malha.giro_minimo(osso, quer) @ pai                # o menor giro a partir de onde o osso anterior o deixou
                R[1 + 3 * d + i] = pai
        return R

    def deformar(self, curvas):
        R = self.rotacoes(curvas)
        T = np.repeat(self.juntas[:1], 16, 0)
        for b in range(1, 16):
            T[b] = T[PAI[b]] + R[PAI[b]] @ (self.juntas[b] - self.juntas[PAI[b]])
        saida = np.zeros_like(self.v)
        for b in range(16):
            saida += self.pesos[:, b:b + 1] * ((self.v - self.juntas[b]) @ R[b].T + T[b])
        return saida


@functools.lru_cache(maxsize=4)
def carregar(lado, pasta):
    return Mao3D(lado, pasta)


def normais(v, quads):
    n = np.cross(v[quads[:, 2]] - v[quads[:, 0]], v[quads[:, 3]] - v[quads[:, 1]])
    s = np.zeros_like(v)
    for i in range(4):
        np.add.at(s, quads[:, i], n)
    return s / np.maximum(np.linalg.norm(s, axis=1, keepdims=True), 1e-12)


def desenhar(mao, curvas, eixos, tamanho=(420, 420), escala=None, centro=None, cor=PELE, fundo=(24, 26, 32)):
    """A malha com profundidade e luz ponto a ponto. Mesmos argumentos de `maos.desenhar`."""
    w, h = tamanho
    k = escala or min(w, h) / 2.75
    eixos = np.asarray(eixos)
    v = mao.deformar(curvas)
    q = mao.quads if np.linalg.det(eixos) > 0 else mao.quads[:, ::-1]     # eixos espelhados viram a face do avesso
    p = v @ eixos.T
    n = normais(p, q)
    meio = np.array(centro, float) if centro is not None else np.array((w, h)) / 2 - (eixos @ (0, 0.9, 0))[:2] * k
    tela, z = p[:, :2] * k + meio, p[:, 2] * k
    prof, N = np.full((h, w), np.inf), np.zeros((h, w, 3))
    tri = np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]]))
    a, b, c = (tela[tri[:, i]] for i in range(3))
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)), 0).astype(int).T
    x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)) + 1, (w, h)).astype(int).T
    for t in np.nonzero((np.abs(area) > 1e-9) & (x0 < x1) & (y0 < y1))[0]:
        gy, gx = np.mgrid[y0[t]:y1[t], x0[t]:x1[t]]
        u = ((b[t, 0] - gx) * (c[t, 1] - gy) - (b[t, 1] - gy) * (c[t, 0] - gx)) / area[t]
        s = ((c[t, 0] - gx) * (a[t, 1] - gy) - (c[t, 1] - gy) * (a[t, 0] - gx)) / area[t]
        r = 1 - u - s
        i, j, m = tri[t]
        zz = u * z[i] + s * z[j] + r * z[m]
        d = prof[y0[t]:y1[t], x0[t]:x1[t]]
        ok = (u >= -1e-6) & (s >= -1e-6) & (r >= -1e-6) & (zz < d)
        if ok.any():
            d[ok] = zz[ok]
            N[y0[t]:y1[t], x0[t]:x1[t]][ok] = (u[..., None] * n[i] + s[..., None] * n[j] + r[..., None] * n[m])[ok]
    return maos.iluminar(prof, N, k, cor, fundo)


# ---------------------------------------------------------------- arquivo para outros programas

def _quat(R):
    """Rotação → (x, y, z, w)."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(K, "L")[1][:, -1]


def gravar_glb(mao, caminho, clipe=None, fps=30):
    """A mão em glTF binário, em metros, com pele presa aos 16 ossos e, se houver `clipe`, a animação. Abre em Blender, Godot, Unity
    (com importador) e Unreal. Eixos do arquivo: Y para a ponta dos dedos, palma para +Z."""
    metros, espelho = mao.palma / 10, np.array((1.0, 1.0, 1.0)) if mao.lado == "d" else np.array((-1.0, 1.0, 1.0))      # esquerda: X volta do espelho
    v, j = (mao.v - mao.juntas[0]) * espelho * metros, (mao.juntas - mao.juntas[0]) * espelho * metros
    M = np.diag(espelho)
    q = mao.quads if mao.lado == "d" else mao.quads[:, ::-1]
    ordem = np.argsort(-mao.pesos, 1)[:, :4]
    pesos = np.take_along_axis(mao.pesos, ordem, 1)
    pesos = (pesos / pesos.sum(1, keepdims=True)).astype(np.float32)
    dados, vistas, acessos = b"", [], []

    def por(a, tipo, comp, alvo=None, limites=False):
        nonlocal dados
        dados += b"\0" * (-len(dados) % 4)
        bruto = a.tobytes()
        vistas.append({"buffer": 0, "byteOffset": len(dados), "byteLength": len(bruto), **({"target": alvo} if alvo else {})})
        dados += bruto
        acessos.append({"bufferView": len(vistas) - 1, "componentType": comp, "count": len(a) if tipo != "SCALAR" else a.size, "type": tipo,
                        **({"min": np.atleast_1d(a.min(0)).astype(float).tolist(), "max": np.atleast_1d(a.max(0)).astype(float).tolist()} if limites else {})})
        return len(acessos) - 1
    f32 = lambda a: np.asarray(a, np.float32)
    pos = por(f32(v), "VEC3", 5126, 34962, True)
    nor = por(f32(normais(v, q)), "VEC3", 5126, 34962)
    jun = por(ordem.astype(np.uint8), "VEC4", 5121, 34962)
    pes = por(pesos, "VEC4", 5126, 34962)
    ind = por(np.vstack((q[:, [0, 1, 2]], q[:, [0, 2, 3]])).astype(np.uint16).ravel(), "SCALAR", 5123, 34963)
    solta = np.repeat(np.eye(4)[None], 16, 0)
    solta[:, 3, :3] = -j                                                 # por colunas, como o glTF pede
    inv = por(f32(solta.reshape(16, 16)), "MAT4", 5126)
    nos = [{"name": NOMES[b], "translation": (j[b] - (j[PAI[b]] if b else 0)).astype(float).tolist(),
            **({"children": [c for c in range(16) if PAI[c] == b]} if b in PAI else {})} for b in range(16)]
    nome = "mao_direita" if mao.lado == "d" else "mao_esquerda"
    nos.append({"name": nome, "mesh": 0, "skin": 0})
    g = {"asset": {"version": "2.0", "generator": "VIA Movimento (malha CC0 do MakeHuman)"}, "scene": 0, "scenes": [{"nodes": [0, 16]}], "nodes": nos,
         "meshes": [{"name": nome, "primitives": [{"attributes": {"POSITION": pos, "NORMAL": nor, "JOINTS_0": jun, "WEIGHTS_0": pes}, "indices": ind, "material": 0}]}],
         "materials": [{"name": "pele", "pbrMetallicRoughness": {"baseColorFactor": [*((PELE / 255) ** 2.2).round(3).tolist(), 1], "metallicFactor": 0, "roughnessFactor": 0.65}}],
         "skins": [{"joints": list(range(16)), "inverseBindMatrices": inv, "skeleton": 0}]}
    if clipe:
        F = max(2, int(round(clipe["duracao_s"] * fps)) + 1)
        t = np.linspace(0, clipe["duracao_s"], F)
        quats = np.zeros((16, F, 4))
        instantes = np.append(t[:-1], t[-1] if not clipe["ciclo"] else 0.0)
        for k, c in enumerate(cl.avaliar(clipe, instantes)):
            R = mao.rotacoes(c)
            punho = maos.eixos_do_punho({a: c[cl.COLUNA[f"punho_{mao.lado}", a]] for a in cl.LIMITES["punho"]})
            for b in range(16):
                local = punho if b == 0 else R[PAI[b]].T @ R[b]
                x = _quat(M @ local @ M)
                quats[b, k] = x if k == 0 or x @ quats[b, k - 1] >= 0 else -x
        tempo = por(f32(t), "SCALAR", 5126, None, True)
        canais = [por(f32(quats[b]), "VEC4", 5126) for b in range(16)]
        g["animations"] = [{"name": clipe["nome"], "samplers": [{"input": tempo, "output": c, "interpolation": "LINEAR"} for c in canais],
                            "channels": [{"sampler": b, "target": {"node": b, "path": "rotation"}} for b in range(16)]}]
    dados += b"\0" * (-len(dados) % 4)
    g.update(accessors=acessos, bufferViews=vistas, buffers=[{"byteLength": len(dados)}])
    texto = json.dumps(g, ensure_ascii=False).encode("utf-8")
    texto += b" " * (-len(texto) % 4)
    Path(caminho).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(texto) + len(dados)) + struct.pack("<I4s", len(texto), b"JSON") + texto +
                              struct.pack("<I4s", len(dados), b"BIN\0") + dados)
    return Path(caminho)
