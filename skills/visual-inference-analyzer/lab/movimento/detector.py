"""Acha várias pessoas num quadro com o detector do MediaPipe Pose, varrendo o quadro em blocos.

O detector foi feito para quem está perto da câmera e de frente. Os blocos ampliam quem está longe,
mas gente de costas, encoberta ou muito pequena continua escapando.
"""
from pathlib import Path

import numpy as np
from PIL import Image

LADO = 224


def ancoras():
    """2254 centros do SSD do detector: grades 28×28 (2 por célula), 14×14 (2) e 7×7 (6)."""
    saida = []
    for grade, repetir in ((28, 2), (14, 2), (7, 6)):
        for y in range(grade):
            for x in range(grade):
                saida += [((x + 0.5) / grade, (y + 0.5) / grade)] * repetir
    return np.array(saida)


def blocos(largura, altura, niveis):
    """Quadrados sobrepostos: o nível n tem lado = largura / n, com metade de sobreposição."""
    for n in niveis:
        lado = largura / n
        xs = np.arange(0, largura - lado + 1, lado / 2)
        ys = np.arange(0, max(altura - lado, 0) + 1, lado / 2)
        if ys[-1] < altura - lado - 1:
            ys = np.append(ys, altura - lado)
        for y in ys:
            for x in xs:
                yield float(x), float(y), float(lado)


class Detector:
    def __init__(self, pasta):
        from ai_edge_litert.interpreter import Interpreter
        caminho = Path(pasta) / "pose_detection.tflite"
        if not caminho.is_file():
            raise SystemExit(f"Falta {caminho}. Rode: python obter_modelos.py {pasta}")
        self.it = Interpreter(str(caminho))
        self.it.allocate_tensors()
        self.entrada = self.it.get_input_details()[0]["index"]
        self.saidas = {d["name"]: d["index"] for d in self.it.get_output_details()}
        self.ancoras = ancoras()

    def no_bloco(self, imagem, x, y, lado, limiar):
        recorte = imagem.crop((int(x), int(y), int(x + lado), int(y + lado))).resize((LADO, LADO), Image.BILINEAR)
        self.it.set_tensor(self.entrada, np.asarray(recorte, np.float32)[None] / 127.5 - 1.0)
        self.it.invoke()
        nota = 1 / (1 + np.exp(-np.clip(self.it.get_tensor(self.saidas["Identity_1"])[0, :, 0], -30, 30)))
        bruto = self.it.get_tensor(self.saidas["Identity"])[0]
        for i in np.nonzero(nota >= limiar)[0]:
            ponto = bruto[i, 4:8].reshape(2, 2) / LADO + self.ancoras[i]        # quadril e tamanho do corpo
            centro, alvo = ponto * lado + (x, y)
            v = alvo - centro
            raio = float(np.linalg.norm(v))
            if raio < 4:
                continue
            yield {"nota": float(nota[i]), "centro": centro, "lado": raio * 2.5,
                   "angulo": float(np.degrees(np.arctan2(v[0], -v[1])))}

    def pessoas(self, imagem, niveis=(1, 2, 4), limiar=0.5):
        achados = []
        for x, y, lado in blocos(*imagem.size, niveis):
            achados += self.no_bloco(imagem, x, y, lado, limiar)
        return sem_repetidas(achados)


def sem_repetidas(achados, fracao=0.35):
    """Fica com a melhor nota entre detecções cujos centros estão a menos de `fracao` do tamanho."""
    ficam = []
    for a in sorted(achados, key=lambda d: -d["nota"]):
        if all(np.linalg.norm(a["centro"] - b["centro"]) > fracao * min(a["lado"], b["lado"]) for b in ficam):
            ficam.append(a)
    return ficam
