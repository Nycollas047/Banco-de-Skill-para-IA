"""glTF binário (.glb) escrito só com NumPy: o que mao3d.py e corpo3d.py têm em comum. E a leitura, para conferir o que foi gravado."""
import json
import struct
from pathlib import Path

import numpy as np

TIPOS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NUMEROS = {5120: np.int8, 5122: np.int16, 5125: np.uint32, 5121: np.uint8, 5123: np.uint16, 5126: np.float32}


def quat(R):
    """Rotação → (x, y, z, w)."""
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0], [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)]]) / 3
    return np.linalg.eigh(K, "L")[1][:, -1]


def quats(Rs):
    """(F, 3, 3) → (F, 4) sem trocar de sinal entre quadros (a interpolação daria a volta pelo lado comprido)."""
    q = np.array([quat(R) for R in Rs])
    for k in range(1, len(q)):
        if q[k] @ q[k - 1] < 0:
            q[k] *= -1
    return q


def matriz(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Pacote:
    """Junta tabelas de números e devolve o índice de cada uma."""

    def __init__(self):
        self.dados, self.vistas, self.acessos = b"", [], []

    def por(self, a, tipo, comp=5126, alvo=None, limites=False):
        a = np.ascontiguousarray(a, NUMEROS[comp])
        self.dados += b"\0" * (-len(self.dados) % 4)
        bruto = a.tobytes()
        self.vistas.append({"buffer": 0, "byteOffset": len(self.dados), "byteLength": len(bruto), **({"target": alvo} if alvo else {})})
        self.dados += bruto
        fim = lambda f: np.atleast_1d(f(0)).astype(float).tolist()
        self.acessos.append({"bufferView": len(self.vistas) - 1, "componentType": comp, "count": a.size // TIPOS[tipo], "type": tipo,
                             **({"min": fim(a.min), "max": fim(a.max)} if limites else {})})
        return len(self.acessos) - 1

    def gravar(self, caminho, g):
        dados = self.dados + b"\0" * (-len(self.dados) % 4)
        g = {**g, "accessors": self.acessos, "bufferViews": self.vistas, "buffers": [{"byteLength": len(dados)}]}
        texto = json.dumps(g, ensure_ascii=False).encode("utf-8")
        texto += b" " * (-len(texto) % 4)
        Path(caminho).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(texto) + len(dados)) + struct.pack("<I4s", len(texto), b"JSON") + texto +
                                  struct.pack("<I4s", len(dados), b"BIN\0") + dados)
        return Path(caminho)


def inversas(juntas):
    """Matriz que leva o vértice ao osso no descanso, por colunas como o glTF pede. Ossos sem giro próprio no descanso."""
    m = np.repeat(np.eye(4)[None], len(juntas), 0)
    m[:, 3, :3] = -np.asarray(juntas)
    return m.reshape(-1, 16)


def maiores_pesos(pesos):
    """(ossos (V, 4), pesos (V, 4)): os quatro que mais mandam em cada vértice, somando 1."""
    ordem = np.argsort(-pesos, 1, kind="stable")[:, :4]
    w = np.take_along_axis(pesos, ordem, 1).astype(np.float32)
    w /= w.sum(1, keepdims=True)
    return np.where(w > 0, ordem, 0), w


def ler(caminho):
    """(json, tabela): `tabela(i)` devolve os números do acessor i."""
    b = Path(caminho).read_bytes()
    marca, versao, total = struct.unpack("<4sII", b[:12])
    if marca != b"glTF" or versao != 2 or total != len(b):
        raise ValueError(f"{caminho} não é um .glb inteiro")
    n = struct.unpack("<I", b[12:16])[0]
    g, dados = json.loads(b[20:20 + n]), b[28 + n:]

    def tabela(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        k = TIPOS[a["type"]]
        tipo, inicio, passo = np.dtype(NUMEROS[a["componentType"]]), v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", 0)
        if passo and passo != tipo.itemsize * k:                          # números entremeados com os de outra tabela
            x = np.ndarray((a["count"], k), tipo, dados, inicio, (passo, tipo.itemsize)).copy()
        else:
            x = np.frombuffer(dados, tipo, a["count"] * k, inicio)
        return x.reshape(-1, k) if k > 1 else x
    return g, tabela
