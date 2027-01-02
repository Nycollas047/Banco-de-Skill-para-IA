"""Segunda testemunha do giro da cabeça: a rede WHENet (Huawei, BSD-3-Clause), que olha o recorte da cabeça.

De frente até uns 60° ela é bem melhor que os pontos; de perfil ela falha. Por isso roda em seis recortes (três tamanhos e o espelho de cada um):
quando eles concordam, o quadro serve de âncora para `cabeca.py`; quando discordam, não é usada.

    python rede_cabeca.py WHENet.h5 whenet.onnx        converte os pesos publicados (precisa de onnx e h5py)

Opcional: sem `whenet.onnx` na pasta de modelos ou sem onnxruntime, a cabeça sai só pelas orelhas, e a captura diz isso.
Os pesos foram treinados pelos autores com 300W-LP e CMU Panoptic, bases de uso acadêmico: confira antes de uso comercial.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

LADOS = (0.21, 0.24, 0.28)                                                 # metros do recorte, em volta do meio das orelhas


def converter(h5, onnx_saida):
    """Monta a EfficientNet-B0 dos autores em ONNX com os pesos do arquivo deles."""
    import h5py
    import onnx
    from onnx import TensorProto as T, helper as H, numpy_helper as N
    d = lambda x: x.decode() if isinstance(x, bytes) else x
    with h5py.File(h5) as f:
        g = f["model_weights"] if "model_weights" in f else f
        W = {d(x): [g[d(x)][d(y)][()] for y in g[d(x)].attrs["weight_names"]] for x in g.attrs["layer_names"]}
    nos, pesos, n = [], [], {"conv2d": 0, "depthwise_conv2d": 0, "batch_normalization": 0, "nome": 0}

    def proximo(tipo):
        n[tipo] += 1
        return W[f"{tipo}_{n[tipo]}"]

    def fixo(a):
        n["nome"] += 1
        pesos.append(N.from_array(np.asarray(a), f"w{n['nome']}"))
        return pesos[-1].name

    def op(tipo, *entradas, **a):
        n["nome"] += 1
        nos.append(H.make_node(tipo, list(entradas), [f"t{n['nome']}"], **a))
        return f"t{n['nome']}"

    def conv(x, k=1, s=1):
        w = proximo("conv2d")
        return op("Conv", x, fixo(w[0].transpose(3, 2, 0, 1)), *(fixo(b) for b in w[1:]), strides=[s, s], kernel_shape=[k, k], auto_pad="SAME_UPPER")

    def por_canal(x, k, s):
        w = proximo("depthwise_conv2d")[0]
        return op("Conv", x, fixo(w.transpose(2, 3, 0, 1)), strides=[s, s], kernel_shape=[k, k], group=w.shape[2], auto_pad="SAME_UPPER")

    normal = lambda x: op("BatchNormalization", x, *(fixo(w) for w in proximo("batch_normalization")), epsilon=1e-3)
    swish = lambda x: op("Mul", x, op("Sigmoid", x))
    x = op("Sub", op("Div", "imagem", fixo(np.float32(255))), fixo(np.float32([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)))
    x = swish(normal(conv(op("Div", x, fixo(np.float32([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))), 3, 2)))
    for vezes, k, s, abre in ((1, 3, 1, 1), (2, 3, 2, 6), (2, 5, 2, 6), (3, 3, 2, 6), (3, 5, 1, 6), (4, 5, 2, 6), (1, 3, 1, 6)):
        for j in range(vezes):
            y = x if abre == 1 else swish(normal(conv(x)))
            y = swish(normal(por_canal(y, k, 1 if j else s)))
            y = op("Mul", y, op("Sigmoid", conv(swish(conv(op("GlobalAveragePool", y))))))
            y = normal(conv(y))
            x = op("Add", y, x) if j else y
    x = op("Flatten", op("GlobalAveragePool", swish(normal(conv(x)))))
    for nome in ("yaw", "pitch", "roll"):
        nos.append(H.make_node("Gemm", [x, *(fixo(w) for w in W[nome + "_new"])], [nome]))
    sai = [H.make_tensor_value_info(nome, T.FLOAT, ["n", q]) for nome, q in (("yaw", 120), ("pitch", 66), ("roll", 66))]
    grafo = H.make_graph(nos, "whenet", [H.make_tensor_value_info("imagem", T.FLOAT, ["n", 3, 224, 224])], sai, pesos)
    m = H.make_model(grafo, opset_imports=[H.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, str(onnx_saida))


def matriz(virar, erguer, tombar):
    """Os três ângulos da rede, em graus, no combinado de `cabeca.py`: (F, 3, 3), identidade = de frente para a câmera."""
    y, p, r = -np.radians(virar), np.radians(erguer), np.radians(tombar)
    z, u = np.zeros_like(y), np.ones_like(y)
    m = lambda *l: np.stack([np.stack(q, -1) for q in l], -2)
    R = m((u, z, z), (z, np.cos(p), -np.sin(p)), (z, np.sin(p), np.cos(p)))
    R = R @ m((np.cos(y), z, np.sin(y)), (z, u, z), (-np.sin(y), z, np.cos(y)))
    R = R @ m((np.cos(r), -np.sin(r), z), (np.sin(r), np.cos(r), z), (z, z, u))
    S = np.diag((1.0, 1.0, -1.0))
    return S @ R @ S


def media(Rs):
    """(rotação média (F,3,3), discordância mediana em graus (F,)) de (N, F, 3, 3)."""
    u, _, w = np.linalg.svd(Rs.mean(0))
    D = np.repeat(np.eye(3)[None], len(u), 0)
    D[:, 2, 2] = np.linalg.det(u @ w)
    R = u @ D @ w
    return R, np.median(np.degrees(np.arccos(np.clip((np.einsum("nfij,fij->nf", Rs, R) - 1) / 2, -1, 1))), 0)


class Rede:
    def __init__(self, pasta):
        import onnxruntime
        self.sessao = onnxruntime.InferenceSession(str(Path(pasta) / "whenet.onnx"), providers=["CPUExecutionProvider"])

    def olhar(self, recortes):
        x = np.stack([np.asarray(i.convert("RGB").resize((224, 224), Image.BILINEAR), np.float32) for i in recortes]).transpose(0, 3, 1, 2)
        partes = [self.sessao.run(None, {"imagem": x[k:k + 16]}) for k in range(0, len(x), 16)]
        sai = []
        for j, (n, meio) in enumerate(((120, 180), (66, 99), (66, 99))):
            a = np.concatenate([p[j] for p in partes])
            e = np.exp(a - a.max(1, keepdims=True))
            e /= e.sum(1, keepdims=True)
            g = np.arange(n) * 3.0 - meio
            # o giro dá a volta: média no círculo, senão 179° e -179° viram 0°
            sai.append(np.degrees(np.angle((e * np.exp(1j * np.radians(g))).sum(1))) if n == 120 else e @ g)
        return matriz(*sai)

    def video(self, quadros, centro, escala):
        """`quadros` (F, H, W, 3), `centro` (F, 2) px no meio das orelhas, `escala` px por metro → (R, discordância)."""
        espelho, Rs = np.diag((-1.0, 1, 1)), []
        for lado in LADOS:
            h = lado * escala / 2
            im = [Image.fromarray(q).crop((x - h, y - h, x + h, y + h)) for q, (x, y) in zip(quadros, centro)]
            Rs += [self.olhar(im), espelho @ self.olhar([i.transpose(Image.FLIP_LEFT_RIGHT) for i in im]) @ espelho]
        return media(np.stack(Rs))


if __name__ == "__main__":
    converter(*sys.argv[1:3])
