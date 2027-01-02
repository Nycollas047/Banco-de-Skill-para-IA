"""Lê o vídeo (FFmpeg) e rastreia mão ou corpo com os modelos TFLite do MediaPipe, em CPU."""
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image


LADO_MAXIMO = 1280        # quadros maiores são reduzidos, para caber na memória
BYTES_MAXIMOS = 2.5e9     # memória dos quadros decodificados; trechos maiores pedem --de/--ate


def ler_video(caminho, de=0.0, ate=None):
    """Quadros RGB do trecho, taxa de quadros e fator de redução. Mantém os quadros repetidos do arquivo."""
    if not Path(caminho).is_file():
        raise SystemExit(f"Vídeo não encontrado: {caminho}")
    if de < 0 or (ate is not None and ate <= de):
        raise SystemExit(f"Trecho inválido: de {de} a {ate} s. O fim vem depois do começo.")
    info = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,avg_frame_rate:format=duration", "-of", "json", str(caminho)],
                          check=True, capture_output=True, text=True).stdout
    info = json.loads(info)
    faixa = info["streams"][0]
    num, den = faixa["avg_frame_rate"].split("/")
    fps = float(num) / float(den)
    duracao = float(info["format"]["duration"])
    fator = min(1.0, LADO_MAXIMO / max(faixa["width"], faixa["height"]))
    previstos = ((min(ate, duracao) if ate is not None else duracao) - de) * fps
    if previstos * faixa["width"] * faixa["height"] * fator * fator * 3 > BYTES_MAXIMOS:
        raise SystemExit("Trecho grande demais para a memória. Escolha um pedaço com --de e --ate.")
    reduzir = ["-vf", f"scale=trunc(iw*{fator}/2)*2:-2"] if fator < 1 else []
    corte = ["-ss", str(de)] + (["-t", str(ate - de)] if ate is not None else [])
    proc = subprocess.run(["ffmpeg", "-v", "error", *corte, "-i", str(caminho), "-f", "image2pipe",
                           "-fps_mode", "passthrough", *reduzir, "-c:v", "ppm", "-"], check=True, capture_output=True)
    dados, pos, quadros = proc.stdout, 0, []
    while pos < len(dados):
        fim = dados.index(b"255\n", pos) + 4
        largura, altura = map(int, dados[pos:fim].split()[1:3])
        tam = largura * altura * 3
        quadros.append(np.frombuffer(dados, np.uint8, tam, fim).reshape(altura, largura, 3))
        pos = fim + tam
    if len(quadros) < 2:
        raise SystemExit(f"O trecho de {de} a {ate if ate is not None else duracao:g} s tem {len(quadros)} quadro(s); o vídeo dura {duracao:.1f} s.")
    return quadros, fps, fator


class Modelo:
    """Um modelo de pontos sobre um recorte girado. `tipo` = 'mao' (21 pontos) ou 'corpo' (33 pontos)."""

    def __init__(self, tipo, pasta, variante="full"):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError as erro:
            raise SystemExit("Falta a biblioteca opcional: pip install ai-edge-litert") from erro
        nome = "hand_landmark_full.tflite" if tipo == "mao" else f"pose_landmark_{variante}.tflite"
        caminho = Path(pasta) / nome
        if not caminho.is_file():
            raise SystemExit(f"Falta {caminho}. Rode: python obter_modelos.py {pasta}")
        self.tipo = tipo
        self.lado_px = 224 if tipo == "mao" else 256
        self.it = Interpreter(str(caminho))
        self.it.allocate_tensors()
        self.entrada = self.it.get_input_details()[0]["index"]
        self.saidas = {d["name"]: d["index"] for d in self.it.get_output_details()}

    def rodar(self, imagem, centro, lado, angulo):
        """`angulo` em graus, sentido horário na tela: a direção que deve ficar para cima no recorte."""
        n = self.lado_px
        a = np.radians(angulo)
        c, s = np.cos(a), np.sin(a)
        k = lado / n
        # mapa do recorte (saída) para a imagem (entrada)
        m = np.array([[c * k, -s * k], [s * k, c * k]])
        t = np.asarray(centro, float) - m @ np.array([n / 2, n / 2])
        recorte = imagem.transform((n, n), Image.AFFINE, (m[0, 0], m[0, 1], t[0], m[1, 0], m[1, 1], t[1]),
                                   resample=Image.BILINEAR)
        self.it.set_tensor(self.entrada, np.asarray(recorte, np.float32)[None] / 255.0)
        self.it.invoke()
        saida = {nome: self.it.get_tensor(i).copy() for nome, i in self.saidas.items()}
        pres = float(saida["Identity_1"].ravel()[0])
        if self.tipo == "mao":
            p = saida["Identity"].reshape(21, 3)
            mundo = saida["Identity_3"].reshape(21, 3)
            visivel = np.ones(21)
            lateral = float(saida["Identity_2"].ravel()[0])
        else:
            bruto = saida["Identity"].reshape(39, 5)
            p = bruto[:, :3]
            mundo = saida["Identity_4"].reshape(39, 3)[:33]
            visivel = 1 / (1 + np.exp(-bruto[:33, 3]))
            lateral = 0.0
        pontos = p[:, :2] @ m.T + t
        resultado = {"pontos": pontos, "mundo": mundo.astype(float), "presenca": pres,
                     "visivel": visivel, "lateral": lateral}
        if self.tipo == "corpo" and "Identity_2" in saida:
            # silhueta no recorte, com o mapa recorte → imagem (ver roupa.py)
            logito = np.clip(saida["Identity_2"][0, ..., 0], -30, 30)
            resultado["silhueta"] = ((255 / (1 + np.exp(-logito))).astype(np.uint8), m, t)
        return resultado

    def proxima_regiao(self, r):
        """Centro, lado e ângulo do recorte do quadro seguinte, a partir do resultado atual."""
        p = r["pontos"]
        if self.tipo == "corpo":
            centro, alvo = p[33], p[34]
            v = alvo - centro
            return centro, float(np.linalg.norm(v) * 2.5), float(np.degrees(np.arctan2(v[0], -v[1])))
        v = p[9] - p[0]
        ang = float(np.degrees(np.arctan2(v[0], -v[1])))
        base = p[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]]
        lo, hi = base.min(0), base.max(0)
        u = v / max(np.linalg.norm(v), 1e-6)
        return (lo + hi) / 2 + u * 0.1 * max(hi - lo), float(max(hi - lo) * 2.0), ang


def procurar(modelo, imagem):
    """Sem região inicial: testa recortes em grade e devolve o de maior presença."""
    largura, altura = imagem.size
    menor = min(largura, altura)
    melhor = (-1.0, None)
    angulos = (0, 90, -90, 180) if modelo.tipo == "mao" else (0,)
    for fator in (1.0, 0.7, 0.5):
        lado = menor * fator if modelo.tipo == "mao" else altura * fator
        for fx in (0.35, 0.5, 0.65):
            for fy in (0.35, 0.5, 0.65):
                for ang in angulos:
                    centro = (largura * fx, altura * fy)
                    r = modelo.rodar(imagem, centro, lado, ang)
                    if r["presenca"] > melhor[0]:
                        melhor = (r["presenca"], (np.array(centro), float(lado), float(ang)))
    return melhor[1]


def rastrear(modelo, quadros, inicio=None):
    """Segue o alvo quadro a quadro. `inicio` = (x, y, lado) em pixels do vídeo, opcional."""
    imagens = [Image.fromarray(q) for q in quadros]
    if inicio:
        partida = (np.array(inicio[:2], float), float(inicio[2]), 0.0)
    else:
        partida = procurar(modelo, imagens[0])
    regiao, resultados = partida, []
    for imagem in imagens:
        r = modelo.rodar(imagem, *regiao)
        if r["presenca"] < 0.5 and len(resultados) % 3 == 0:   # perdeu o alvo: procura no quadro inteiro
            r = modelo.rodar(imagem, *procurar(modelo, imagem))
        if r["presenca"] >= 0.5:
            r = modelo.rodar(imagem, *modelo.proxima_regiao(r))
        largura, altura = imagem.size
        p = r["pontos"][:len(r["visivel"])]
        r["dentro"] = (p[:, 0] >= 0) & (p[:, 0] < largura) & (p[:, 1] >= 0) & (p[:, 1] < altura)
        resultados.append(r)
        regiao = modelo.proxima_regiao(r) if r["presenca"] >= 0.5 else partida
    return resultados
