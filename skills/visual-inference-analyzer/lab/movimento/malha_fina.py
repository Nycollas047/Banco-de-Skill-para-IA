"""O modelo refinado do rosto (Face Mesh com atenção, MediaPipe, Apache-2.0) sem instalar o MediaPipe.

    imagem ─► [parte A] ─► 468 pontos ─► recorte girado dos lábios e de cada olho (feito aqui, em NumPy)
                   └─► mapas ──────────────┘ ─► [parte B] ─► lábios, pálpebras, sobrancelhas e íris refinados

O arquivo .tflite usa três operações que o interpretador comum não conhece. `partir` separa o modelo nos pontos em que
elas aparecem e as contas delas ficam em Python. Conferido contra o pacote oficial: ver testes e HISTORICO.md.
"""
import numpy as np

from via_normal import precisa


def _opcoes(bruto):
    """O dicionário das opções de uma operação própria (formato flexbuffer)."""
    flexbuffers = precisa("flatbuffers.flexbuffers", "flatbuffers")
    return flexbuffers.Loads(bytes(bytearray(bruto)))


def partir(dados):
    """Bytes do .tflite → (modelo A, modelo B, modelo C, plano), com as operações próprias de fora."""
    flatbuffers = precisa("flatbuffers")
    S = precisa("ai_edge_litert.schema_py_generated", "ai-edge-litert")
    ler = lambda: S.ModelT.InitFromPackedBuf(dados, 0)
    m = ler()
    g = m.subgraphs[0]
    nome = lambda o: bytes(m.operatorCodes[o.opcodeIndex].customCode or b"").decode() if \
        m.operatorCodes[o.opcodeIndex].customCode is not None else ""
    tipo = [nome(o) for o in g.operators]
    proprias = {t: [i for i, x in enumerate(tipo) if x == t] for t in
                ("Landmarks2TransformMatrix", "TransformTensorBilinear", "TransformLandmarks")}
    sem = {i for v in proprias.values() for i in v}
    constantes = {i for i, t in enumerate(g.tensors) if m.buffers[t.buffer].data is not None and len(m.buffers[t.buffer].data)}

    def alcance(entradas, ops):
        """As operações que só dependem de `entradas` e de constantes."""
        tem, fica = set(entradas) | constantes | {-1}, []
        for i in ops:
            if i not in sem and all(int(x) in tem for x in g.operators[i].inputs):
                fica.append(i)
                tem |= {int(x) for x in g.operators[i].outputs}
        return fica

    entra = lambda t, k=None: [int(x) for i in proprias[t] for x in (g.operators[i].inputs if k is None else [g.operators[i].inputs[k]])]
    sai = lambda t: [int(g.operators[i].outputs[0]) for i in proprias[t]]
    todas = range(len(g.operators))
    a = alcance([int(x) for x in g.inputs], todas)
    dos_a = {int(x) for i in a for x in g.operators[i].outputs}
    b = [i for i in alcance(sai("Landmarks2TransformMatrix") + sai("TransformTensorBilinear") + sorted(dos_a), todas) if i not in a]
    dos_b = {int(x) for i in b for x in g.operators[i].outputs}
    c = [i for i in alcance(sai("TransformLandmarks"), todas) if i not in a and i not in b]
    saidas = [int(x) for x in g.outputs]

    def montar(ops, entradas, fim):
        n = ler()
        h = n.subgraphs[0]
        h.operators = [h.operators[i] for i in ops]
        h.inputs, h.outputs = np.array(entradas, np.int32), np.array(fim, np.int32)
        n.signatureDefs, n.metadata = None, None
        f = flatbuffers.Builder(1024)
        f.Finish(n.Pack(f), b"TFL3")
        return bytes(f.Output())
    usa = lambda ops: {int(x) for i in ops for x in g.operators[i].inputs}
    matrizes, recortes = sai("Landmarks2TransformMatrix"), sai("TransformTensorBilinear")
    fim_a = sorted(({*entra("Landmarks2TransformMatrix"), *entra("TransformTensorBilinear", 0), *saidas} | (usa(b) & dos_a)) & dos_a)
    fim_b = sorted({*entra("TransformLandmarks")} & dos_b)
    ent_b = sorted(usa(b) & (set(matrizes) | set(recortes) | dos_a))
    plano = {"entrada": int(g.inputs[0]), "saidas": saidas,
             "matriz": [(int(g.operators[i].inputs[0]), int(g.operators[i].outputs[0]), _opcoes(g.operators[i].customOptions))
                        for i in proprias["Landmarks2TransformMatrix"]],
             "recorte": [(*(int(x) for x in g.operators[i].inputs), int(g.operators[i].outputs[0]), _opcoes(g.operators[i].customOptions))
                         for i in proprias["TransformTensorBilinear"]],
             "pontos": [(*(int(x) for x in g.operators[i].inputs), int(g.operators[i].outputs[0])) for i in proprias["TransformLandmarks"]]}
    return montar(a, [int(x) for x in g.inputs], fim_a), montar(b, ent_b, fim_b), \
        montar(c, sorted(usa(c) & set(sai("TransformLandmarks"))), sorted({int(x) for i in c for x in g.operators[i].outputs} & set(saidas))), plano


def matriz_do_recorte(p, o):
    """Quadrado girado em volta dos pontos escolhidos, alinhado pelos cantos: leva pixels do recorte aos do mapa."""
    a, b = p[o["left_rotation_idx"], :2], p[o["right_rotation_idx"], :2]
    giro = o["target_rotation_radians"] - np.arctan2(b[1] - a[1], b[0] - a[0])
    c, s = np.cos(giro), np.sin(giro)
    r = np.array([[c, -s], [s, c]])
    q = p[list(o["subset_idxs"]), :2] @ r.T
    lo, hi = q.min(0), q.max(0)
    centro = r.T @ ((lo + hi) / 2)
    w, h = o["output_width"], o["output_height"]
    escala = np.array([o["scale_x"] * (hi - lo)[0] / w, o["scale_y"] * (hi - lo)[1] / h])
    m = np.eye(4, dtype=np.float32)
    m[:2, :2] = r.T * escala
    m[:2, 3] = centro - m[:2, :2] @ (w / 2, h / 2)
    return m


def recortar(mapa, m, h, w):
    """(h, w, canais) do mapa (H, W, canais) lido pela matriz, bilinear, com zero fora."""
    H, W, _ = mapa.shape
    x, y = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    u = m[0, 0] * x + m[0, 1] * y + m[0, 3] - 0.5
    v = m[1, 0] * x + m[1, 1] * y + m[1, 3] - 0.5
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fora = np.zeros((h, w, mapa.shape[2]), np.float32)
    for dy in (0, 1):
        for dx in (0, 1):
            i, j = v0 + dy, u0 + dx
            peso = (1 - np.abs(u - j)) * (1 - np.abs(v - i))
            ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            fora[ok] += peso[ok, None] * mapa[i[ok], j[ok]]
    return fora


# a que ponto da malha de 468 corresponde cada ponto refinado (tabela publicada no MediaPipe, conferida em teste)
LABIOS = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409, 78, 95, 88, 178, 87, 14, 317, 402,
          318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415, 76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306, 184, 74, 73, 72,
          11, 302, 303, 304, 408, 62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292, 183, 42, 41, 38, 12, 268, 271, 272, 407)
OLHO_D = (33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173, 130, 25, 110, 24, 23, 22, 26, 112, 243, 247, 30,
          29, 27, 28, 56, 190, 226, 31, 228, 229, 230, 231, 232, 233, 244, 113, 225, 224, 223, 222, 221, 189, 35, 124, 46, 53, 52, 65,
          143, 111, 117, 118, 119, 120, 121, 128, 245, 156, 70, 63, 105, 66, 107, 55, 193)
OLHO_E = (263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398, 359, 255, 339, 254, 253, 252, 256, 341, 463,
          467, 260, 259, 257, 258, 286, 414, 446, 261, 448, 449, 450, 451, 452, 453, 464, 342, 445, 444, 443, 442, 441, 413, 265, 353,
          276, 283, 282, 295, 372, 340, 346, 347, 348, 349, 350, 357, 465, 383, 300, 293, 334, 296, 336, 285, 417)


def juntar(s):
    """Saídas do modelo → (478, 3): a malha com lábios e olhos trocados pelos refinados, e 5 pontos por íris no fim."""
    p = s["output_mesh_identity"].reshape(468, 3).copy()
    for nome, lugar in (("output_lips", LABIOS), ("output_left_eye", OLHO_D), ("output_right_eye", OLHO_E)):
        p[list(lugar), :2] = s[nome].reshape(-1, 2)
    iris = []
    for nome, canto in (("output_left_iris", (33, 133)), ("output_right_iris", (263, 362))):
        q = s[nome].reshape(5, 2)
        iris.append(np.column_stack((q, np.full(5, p[list(canto), 2].mean()))))
    return np.concatenate([p, *iris])


class MalhaFina:
    def __init__(self, caminho):
        interprete = precisa("ai_edge_litert.interpreter", "ai-edge-litert")
        Interpreter, OpResolverType = interprete.Interpreter, interprete.OpResolverType
        a, b, c, self.plano = partir(open(caminho, "rb").read())
        self.partes = []
        for x in (a, b, c):
            it = Interpreter(model_content=x, num_threads=2,
                             experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
            it.allocate_tensors()
            self.partes.append((it, {d["name"]: d["index"] for d in it.get_input_details()}, {d["name"]: d["index"] for d in it.get_output_details()}))
        S = precisa("ai_edge_litert.schema_py_generated", "ai-edge-litert")
        g = S.ModelT.InitFromPackedBuf(open(caminho, "rb").read(), 0).subgraphs[0]
        self.nome = [t.name.decode() for t in g.tensors]

    def _rodar(self, k, valores):
        it, entra, sai = self.partes[k]
        for n, i in entra.items():
            it.set_tensor(i, np.asarray(valores[n], np.float32))
        it.invoke()
        return {n: it.get_tensor(i).copy() for n, i in sai.items()}

    def __call__(self, imagem):
        """`imagem` (192, 192, 3) de 0 a 1 → {nome da saída: valores}, em pixels do recorte de 192."""
        n, p = self.nome, self.plano
        v = {n[p["entrada"]]: np.asarray(imagem, np.float32)[None]}
        v.update(self._rodar(0, v))
        for entra, sai, o in p["matriz"]:
            v[n[sai]] = matriz_do_recorte(v[n[entra]][0], o)[None]
        for mapa, m, sai, o in p["recorte"]:
            v[n[sai]] = recortar(v[n[mapa]][0], v[n[m]][0], o["output_height"], o["output_width"])[None]
        v.update(self._rodar(1, v))
        for pts, m, sai in p["pontos"]:
            q, t = v[n[pts]][0], v[n[m]][0]
            v[n[sai]] = (q @ t[:2, :2].T + t[:2, 3])[None].astype(np.float32)
        v.update(self._rodar(2, v))
        return {n[i]: v[n[i]].reshape(-1) for i in p["saidas"]}
