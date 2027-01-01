"""Manequim padrão, como um asset de animação: esqueleto fixo, só rotações e deformação que aguenta torção.

Como as partes se encaixam:
    33 pontos (mundo) ─► malha.Molde.movimentos (já testado) ─► só a ROTAÇÃO de cada osso
        └─► Boneco: esqueleto de tamanho constante (cinemática direta) + perfil de proporções
              ├─► malha da mesma topologia: dual quaternion nos braços (o punho não "torce como papel de bala"),
              │     mistura simples no resto (no quadril e no joelho o dual quaternion estufa)
              └─► BVH (hierarquia + rotações), para levar a um programa de animação ou jogo

O boneco NÃO encaixa exatamente sobre a pessoa do vídeo: ele tem o tamanho dele. As medidas continuam vindo dos
pontos; isto é o personagem que repete o movimento. A posição no espaço não é medida (o mundo do modelo de pose é
centrado no quadril), então o quadril só sobe e desce para o pé mais baixo ficar no chão: pulo não aparece.
Os perfis "anime" e "cartoon" são proporções escolhidas por mim, não medidas de nenhum desenho.
"""
import numpy as np

import medidas as md

# pais antes dos filhos
PAIS = {"pelvis": None, "spine_01": "pelvis", "spine_02": "spine_01", "spine_03": "spine_02",
        "neck_01": "spine_03", "head": "neck_01"}
for _l in "lr":
    PAIS.update({f"clavicle_{_l}": "spine_03", f"upperarm_{_l}": f"clavicle_{_l}",
                 f"lowerarm_{_l}": f"upperarm_{_l}", f"hand_{_l}": f"lowerarm_{_l}",
                 f"thigh_{_l}": "pelvis", f"calf_{_l}": f"thigh_{_l}", f"foot_{_l}": f"calf_{_l}"})
FILHO = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck_01",
         "neck_01": "head"}
for _l in "lr":
    FILHO.update({f"clavicle_{_l}": f"upperarm_{_l}", f"upperarm_{_l}": f"lowerarm_{_l}",
                  f"lowerarm_{_l}": f"hand_{_l}", f"thigh_{_l}": f"calf_{_l}", f"calf_{_l}": f"foot_{_l}"})
# pontos do BlazePose que precisam ser vistos para o osso mudar de pose (senão fica como estava no pai)
PONTOS = {"clavicle_l": (11,), "upperarm_l": (11, 13), "lowerarm_l": (13, 15), "hand_l": (15, 19),
          "clavicle_r": (12,), "upperarm_r": (12, 14), "lowerarm_r": (14, 16), "hand_r": (16, 20),
          "thigh_l": (23, 25), "calf_l": (25, 27), "foot_l": (27, 31),
          "thigh_r": (24, 26), "calf_r": (26, 28), "foot_r": (28, 32), "neck_01": (0, 7, 8), "head": (0, 7, 8)}

METROS_POR_UNIDADE = 0.1       # a malha do MakeHuman está em decímetros

# (comprimento, grossura) por osso, sem o lado. O que não aparece fica 1. São escolhas de desenho.
PERFIS = {
    "realista": {},
    "anime": {"head": (1.16, 1.16), "neck_01": (1.08, 0.80), "pelvis": (0.95, 0.84), "spine_01": (0.95, 0.80),
              "spine_02": (0.95, 0.84), "spine_03": (0.95, 0.88), "upperarm": (1.02, 0.82), "lowerarm": (1.04, 0.82),
              "thigh": (1.12, 0.88), "calf": (1.16, 0.84), "foot": (0.90, 0.90)},
    "cartoon": {"head": (1.75, 1.75), "neck_01": (0.70, 0.95), "pelvis": (0.85, 1.08), "spine_01": (0.82, 1.10),
                "spine_02": (0.85, 1.08), "spine_03": (0.88, 1.05), "upperarm": (0.90, 1.10),
                "lowerarm": (0.92, 1.15), "hand": (1.45, 1.45), "thigh": (0.72, 1.12), "calf": (0.70, 1.15),
                "foot": (1.30, 1.30)},
}


def rotacao_de(matriz):
    """A rotação mais próxima de um movimento com escala (decomposição polar)."""
    u, _, vt = np.linalg.svd(matriz)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def quaternio(r):
    """(w, x, y, z) de uma matriz de rotação."""
    t = np.trace(r)
    q = np.array([1 + t, 1 + 2 * r[0, 0] - t, 1 + 2 * r[1, 1] - t, 1 + 2 * r[2, 2] - t])
    i = int(q.argmax())
    s = 2 * np.sqrt(max(q[i], 1e-12))
    a = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
    b = (r[0, 1] + r[1, 0], r[0, 2] + r[2, 0], r[1, 2] + r[2, 1])          # xy, xz, yz
    if i == 0:
        v = (s / 4, a[0] / s, a[1] / s, a[2] / s)
    elif i == 1:
        v = (a[0] / s, s / 4, b[0] / s, b[1] / s)
    elif i == 2:
        v = (a[1] / s, b[0] / s, s / 4, b[2] / s)
    else:
        v = (a[2] / s, b[1] / s, b[2] / s, s / 4)
    return np.array(v) / np.linalg.norm(v)


def matriz(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _produto(a, b):
    """Produto de quatérnios em lote (..., 4)."""
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]
    return np.concatenate((aw * bw - (av * bv).sum(-1, keepdims=True),
                           aw * bv + bw * av + np.cross(av, bv)), -1)


def mistura_linear(vertices, pesos, rotacoes, translacoes):
    """A mistura simples (LBS): a média das posições que cada osso daria."""
    saida = np.zeros_like(vertices)
    for i, (r, t) in enumerate(zip(rotacoes, translacoes)):
        usados = np.nonzero(pesos[:, i])[0]
        saida[usados] += pesos[usados, i, None] * (vertices[usados] @ r.T + t)
    return saida


def dual_quaternion(vertices, pesos, rotacoes, translacoes):
    """Deforma `vertices` (N, 3) pela mistura de dual quaternions. `pesos` (N, B); `rotacoes` (B, 3, 3);
    `translacoes` (B, 3), com ponto' = R ponto + t."""
    qr = np.array([quaternio(r) for r in rotacoes])
    t = np.c_[np.zeros(len(qr)), translacoes]
    qd = 0.5 * _produto(t, qr)
    dominante = pesos.argmax(1)
    sinal = np.where((qr[dominante] @ qr.T) < 0, -1.0, 1.0)        # q e −q são a mesma rotação: alinha antes de somar
    w = pesos * sinal
    r, d = w @ qr, w @ qd
    n = np.linalg.norm(r, axis=1, keepdims=True)
    r, d = r / n, d / n
    s, v = r[:, :1], r[:, 1:]
    girado = vertices + 2 * np.cross(v, np.cross(v, vertices) + s * vertices)
    desloc = 2 * (s * d[:, 1:] - d[:, :1] * v + np.cross(v, d[:, 1:]))
    return girado + desloc


class Boneco:
    def __init__(self, molde, perfil="realista"):
        if perfil not in PERFIS:
            raise ValueError(f"perfil desconhecido: {perfil}; use um de {', '.join(PERFIS)}")
        self.molde, self.perfil = molde, perfil
        self.ossos = list(PAIS)
        ordem = [molde.ossos.index(n) for n in self.ossos]
        self.pesos = molde.pesos[:, ordem]
        junta = {n: np.asarray(molde.junta[n], float) for n in self.ossos}
        ponta = {n: (junta[FILHO[n]] if n in FILHO else np.asarray(molde.ponta.get(f"ball_{n[-1]}" if n.startswith("foot")
                 else n, junta[n]), float)) for n in self.ossos}

        escala = {}
        for n in self.ossos:
            chave = n[:-2] if n[-2:] in ("_l", "_r") else n
            comprimento, grossura = PERFIS[perfil].get(n, PERFIS[perfil].get(chave, (1.0, 1.0)))
            eixo = md.unit(ponta[n] - junta[n]) if np.linalg.norm(ponta[n] - junta[n]) > 1e-6 else np.array([0, -1.0, 0])
            escala[n] = grossura * np.eye(3) + (comprimento - grossura) * np.outer(eixo, eixo)

        # juntas do perfil: cada filho anda pela escala do pai; a mesma escala move os vértices
        novas = {"pelvis": junta["pelvis"]}
        for n in self.ossos[1:]:
            pai = PAIS[n]
            novas[n] = novas[pai] + escala[pai] @ (junta[n] - junta[pai])
        v = np.zeros_like(molde.v)
        for i, n in enumerate(self.ossos):
            usados = np.nonzero(self.pesos[:, i])[0]
            v[usados] += self.pesos[usados, i, None] * (novas[n] + (molde.v[usados] - junta[n]) @ escala[n].T)
        self.v, self.junta = v, novas
        self.ponta = {n: novas[n] + escala[n] @ (ponta[n] - junta[n]) for n in self.ossos}
        self.quads = molde.quads
        # dual quaternion só nos braços, onde há torção; no quadril e no joelho ele estufa a dobra, fica a mistura simples
        bracos = [i for i, n in enumerate(self.ossos) if n.startswith(("upperarm", "lowerarm", "hand"))]
        self.torce = np.clip(self.pesos[:, bracos].sum(1), 0.0, 1.0)[:, None]

    def rotacoes(self, mundo, visivel=None, anterior=None, suavizar=0.0):
        """{osso: rotação global} para os 33 pontos `mundo`. Osso não visto mantém a pose que tinha em relação ao
        pai. `suavizar` (0–1) mistura com o quadro anterior."""
        mundo = np.asarray(mundo, float)
        visto = np.ones(33, bool) if visivel is None else np.asarray(visivel)[:33] >= 0.5
        mov = self.molde.movimentos(mundo, visto)
        r = {}
        for n in self.ossos:
            pai = PAIS[n]
            if all(visto[i] for i in PONTOS.get(n, ())):
                alvo = rotacao_de(mov[n][0])
            else:
                relativa = np.eye(3) if anterior is None or pai is None else anterior[pai].T @ anterior[n]
                alvo = (r[pai] if pai else np.eye(3)) @ relativa
            if anterior is not None and suavizar > 0:
                a, b = quaternio(anterior[n]), quaternio(alvo)
                alvo = matriz(suavizar * a * (1.0 if a @ b >= 0 else -1.0) + (1 - suavizar) * b)
            r[n] = alvo
        return r

    def posar(self, rotacoes, chao=True):
        """(vértices, {junta: posição}) em unidades da malha. Com `chao`, o ponto mais baixo fica em y = 0."""
        p = {"pelvis": np.zeros(3)}
        for n in self.ossos[1:]:
            pai = PAIS[n]
            p[n] = p[pai] + rotacoes[pai] @ (self.junta[n] - self.junta[pai])
        r = np.array([rotacoes[n] for n in self.ossos])
        t = np.array([p[n] - rotacoes[n] @ self.junta[n] for n in self.ossos])
        v = (self.torce * dual_quaternion(self.v, self.pesos, r, t)
             + (1 - self.torce) * mistura_linear(self.v, self.pesos, r, t))
        if chao:
            base = np.array([0.0, v[:, 1].max(), 0.0])              # y cresce para baixo
            v = v - base
            p = {n: q - base for n, q in p.items()}
        return v, p

    def partes(self, vertices, visivel=None):
        """No formato de `volumes.pintar`: (nome, visto, quadriláteros, None). Parte cujos pontos não são vistos sai
        só em linhas, como no resto do laboratório."""
        import volumes
        from malha import PARTE
        visto = np.ones(33, bool) if visivel is None else np.asarray(visivel)[:33] >= 0.5
        grupos = {}
        for f, osso in enumerate(self.molde.osso_da_face):
            grupos.setdefault("olho" if self.molde.olhos[f] else PARTE[osso], []).append(f)
        return [(nome, bool(visto[list(volumes.PONTOS_DA_PARTE["cabeca" if nome == "olho" else nome])].mean() >= 0.5),
                 vertices[self.quads[faces]], None) for nome, faces in grupos.items()]


# ---------------------------------------------------------------- BVH
_C = np.diag((1.0, -1.0, -1.0))        # daqui (y para baixo, z longe) para o BVH (y para cima, z para quem olha)


def euler_zxy(r):
    """Ângulos (z, x, y) em graus com r = Rz · Rx · Ry."""
    x = np.arcsin(np.clip(r[2, 1], -1, 1))
    if abs(r[2, 1]) < 0.99999:
        z, y = np.arctan2(-r[0, 1], r[1, 1]), np.arctan2(-r[2, 0], r[2, 2])
    else:
        z, y = np.arctan2(r[1, 0], r[0, 0]), 0.0
    return np.degrees([z, x, y])


def gravar_bvh(caminho, boneco, quadros, fps, deslocamento=None):
    """`quadros` = lista de {osso: rotação global}. Unidades em cm. A posição da raiz é só a altura do quadril,
    a menos que venha `deslocamento` (F, 2) em metros no piso (direita, para longe): aí o quadril também anda."""
    cm = METROS_POR_UNIDADE * 100
    filhos = {n: [f for f in boneco.ossos if PAIS[f] == n] for n in boneco.ossos}
    ordem, linhas = [], ["HIERARCHY"]

    def escrever(n, nivel):
        ordem.append(n)
        rec = "  " * nivel
        pai = PAIS[n]
        o = np.zeros(3) if pai is None else _C @ (boneco.junta[n] - boneco.junta[pai]) * cm
        linhas.extend([f"{rec}{'ROOT' if pai is None else 'JOINT'} {n}", rec + "{",
                       f"{rec}  OFFSET {o[0]:.4f} {o[1]:.4f} {o[2]:.4f}"])
        linhas.append(f"{rec}  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"
                      if pai is None else f"{rec}  CHANNELS 3 Zrotation Xrotation Yrotation")
        for f in filhos[n]:
            escrever(f, nivel + 1)
        if not filhos[n]:
            e = _C @ (boneco.ponta[n] - boneco.junta[n]) * cm
            linhas.extend([rec + "  End Site", rec + "  {", f"{rec}    OFFSET {e[0]:.4f} {e[1]:.4f} {e[2]:.4f}",
                           rec + "  }"])
        linhas.append(rec + "}")

    escrever("pelvis", 0)
    linhas.extend(["MOTION", f"Frames: {len(quadros)}", f"Frame Time: {1 / fps:.6f}"])
    for k, r in enumerate(quadros):
        _, p = boneco.posar(r)
        raiz = _C @ p["pelvis"] * cm
        if deslocamento is not None:                      # BVH: z para quem olha, o contrário de "para longe"
            raiz = raiz + (deslocamento[k][0] * 100, 0.0, -deslocamento[k][1] * 100)
        valores = list(raiz)
        for n in ordem:
            pai = PAIS[n]
            local = r[n] if pai is None else r[pai].T @ r[n]
            valores.extend(euler_zxy(_C @ local @ _C))
        linhas.append(" ".join(f"{v:.4f}" for v in valores))
    with open(caminho, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas) + "\n")


def ler_bvh(caminho):
    """Leitor mínimo do que `gravar_bvh` escreve: (nomes, pais, offsets, posições por quadro). Serve à conferência."""
    nomes, pais, offsets, pilha, fim = [], [], [], [], False
    with open(caminho, encoding="utf-8") as arquivo:
        linhas = iter(arquivo.read().split("\n"))
    for linha in linhas:
        t = linha.split()
        if not t:
            continue
        if t[0] in ("ROOT", "JOINT"):
            pais.append(pilha[-1] if pilha else None)
            nomes.append(t[1])
            pilha.append(len(nomes) - 1)
        elif t[0] == "End":
            fim = True
        elif t[0] == "OFFSET" and not fim:
            offsets.append(np.array([float(x) for x in t[1:]]))
        elif t[0] == "}":
            if fim:
                fim = False
            else:
                pilha.pop()
        elif t[0] == "MOTION":
            break
    total = int(next(linhas).split()[1])
    next(linhas)

    def rz(a):
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    def rx(a):
        return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])

    def ry(a):
        return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])

    quadros = []
    for _ in range(total):
        v = [float(x) for x in next(linhas).split()]
        rot, pos, k = [], [], 3
        for i, pai in enumerate(pais):
            z, x, y = np.radians(v[k:k + 3])
            k += 3
            local = rz(z) @ rx(x) @ ry(y)
            rot.append(local if pai is None else rot[pai] @ local)
            pos.append(np.array(v[:3]) if pai is None else pos[pai] + rot[pai] @ offsets[i])
        quadros.append(np.array(pos))
    return nomes, pais, offsets, quadros


# ---------------------------------------------------------------- vídeo comparativo
PAINEL = (300, 520)


def painel(partes, titulo, vista, k=None, altura=None):
    """Um corpo de frente ("frente") ou de lado ("lado"), chão em y = 0, escala fixa para todos."""
    from PIL import Image, ImageDraw

    import saida
    import volumes
    largura = PAINEL[0]
    altura = altura or PAINEL[1]
    img = Image.new("RGB", (largura, altura), saida.FUNDO)
    d = ImageDraw.Draw(img, "RGBA")
    chao_y, k = altura - 20, k or (altura - 70) / 22.0
    d.line([(10, chao_y), (largura - 10, chao_y)], fill=(255, 255, 255, 60), width=2)

    def projetar(pontos):
        q = volumes.girar_para(pontos, "lado") if vista == "lado" else pontos
        return np.column_stack((largura / 2 + q[:, 0] * k, chao_y + q[:, 1] * k, q[:, 2]))

    if partes:
        volumes.pintar(d, [(partes, (None, None, 0.0))], projetar, eixos=False, opaco=True)
    d.text((8, 6), titulo, fill=(235, 235, 240), font=saida.fonte(15, True))
    return img


def atual_no_lugar(molde, pontos_px, visivel, unidades_por_px):
    """O manequim em malha de hoje (estica para seguir os pontos), posto na mesma escala e no mesmo chão."""
    visto = np.asarray(visivel)[:33] >= 0.5
    partes, _ = molde.corpo(pontos_px, visto)
    if not partes:
        return []
    quadril = (pontos_px[23] + pontos_px[24]) / 2
    todos = np.concatenate([q.reshape(-1, 3) for _, _, q, _ in partes])
    origem = np.array([quadril[0], todos[:, 1].max(), quadril[2]])
    return [(n, v, (q - origem) * unidades_por_px, m) for n, v, q, m in partes]


def main(argv=None):
    import argparse
    from pathlib import Path

    from PIL import Image, ImageDraw

    import detector
    import malha
    import rastreio
    import saida
    import volumes
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--saida", required=True)
    p.add_argument("--de", type=float, default=0.0)
    p.add_argument("--ate", type=float)
    p.add_argument("--suavizar", type=float, default=0.35, help="0 = cru; mistura cada rotação com a do quadro anterior")
    p.add_argument("--lento", type=float, default=3.0, help="quantas vezes mais lento o vídeo comparativo")
    p.add_argument("--modelos", default=str(Path(__file__).parent / "modelos"))
    a = p.parse_args(argv)
    quadros, fps, _ = rastreio.ler_video(a.video, a.de, a.ate)
    achados = detector.DetectorYolox(a.modelos).caixas(Image.fromarray(quadros[0]))
    inicio = None
    if achados:
        x0, y0, x1, y1 = max((c for _, c in achados), key=lambda c: (c[2] - c[0]) * (c[3] - c[1]))
        inicio = ((x0 + x1) / 2, (y0 + y1) / 2, 1.25 * max(x1 - x0, y1 - y0))
    res = rastreio.rastrear(rastreio.Modelo("corpo", a.modelos, "heavy"), quadros, inicio=inicio)
    molde = malha.Molde(a.modelos)
    bonecos = {n: Boneco(molde, n) for n in PERFIS}
    px = [volumes.pontos_3d(r) for r in res]
    torso_px = [np.linalg.norm((q[11] + q[12]) / 2 - (q[23] + q[24]) / 2) for q in px]
    # o modelo devolve o 3D "endireitado" (no giro do recorte): volta para a posição que o corpo tem na imagem
    mundos = [md.alinhar_no_plano(r["mundo"], r["pontos"][:33, :2].astype(float)) for r in res]
    base = bonecos["realista"].junta
    torso = np.linalg.norm(base["upperarm_l"] / 2 + base["upperarm_r"] / 2 - (base["thigh_l"] + base["thigh_r"]) / 2)
    rotacoes, anterior = [], None
    for r, mundo in zip(res, mundos):
        anterior = bonecos["realista"].rotacoes(mundo, r["visivel"], anterior, a.suavizar)
        rotacoes.append(anterior)
    pasta = Path(a.saida)
    pasta.mkdir(parents=True, exist_ok=True)
    for nome, b in bonecos.items():
        gravar_bvh(pasta / f"movimento_{nome}.bvh", b, rotacoes, fps)

    # recorte fixo do vídeo em volta da pessoa em todo o trecho, para ela não sair miúda no painel
    todos = np.concatenate([q[:, :2] for q in px])
    (x0, y0), (x1, y1) = todos.min(0), todos.max(0)
    folga = 0.12 * max(x1 - x0, y1 - y0)
    alt_q, larg_q = quadros[0].shape[:2]
    janela = (int(max(x0 - folga, 0)), int(max(y0 - folga, 0)), int(min(x1 + folga, larg_q)), int(min(y1 + folga, alt_q)))

    def corpos(k):
        # o atual é acertado pelo tronco em CADA quadro, para a comparação mostrar a proporção e não a distância
        atual = atual_no_lugar(molde, px[k], res[k]["visivel"], torso / max(torso_px[k], 1.0))
        return [("atual (estica)", atual)] + [(n, b.partes(b.posar(rotacoes[k])[0], res[k]["visivel"]))
                                              for n, b in bonecos.items()]

    todos_os_corpos = [corpos(k) for k in range(len(quadros))]
    # uma escala só para o trecho inteiro, a maior em que ninguém sai cortado, sem sobra em cima
    v = np.concatenate([q.reshape(-1, 3) for c in todos_os_corpos for _, partes in c for _, _, q, _ in partes])
    topo, meia = float(-v[:, 1].min()), float(np.abs(v[:, [0, 2]]).max())
    escala = min((PAINEL[0] / 2 - 8) / meia, (PAINEL[1] - 60) / topo)
    alto = max(int(topo * escala) + 60, 260)

    def desenhar(k):
        largura, altura = PAINEL[0], alto
        tela = Image.new("RGB", (largura * 5, altura * 2), saida.FUNDO)
        foto = Image.fromarray(quadros[k]).crop(janela)
        f = min(largura / foto.width, altura * 2 / foto.height)
        menor = foto.resize((int(foto.width * f), int(foto.height * f)), Image.Resampling.BILINEAR)
        tela.paste(menor, ((largura - menor.width) // 2, (altura * 2 - menor.height) // 2))
        ImageDraw.Draw(tela).text((8, 6), "vídeo", fill=(255, 255, 0), font=saida.fonte(15, True))
        for i, (titulo, partes) in enumerate(todos_os_corpos[k], 1):
            tela.paste(painel(partes, f"{titulo} · frente", "frente", escala, altura), (i * largura, 0))
            tela.paste(painel(partes, f"{titulo} · lado", "lado", escala, altura), (i * largura, altura))
        return tela

    saida.gravar_video(pasta / "manequins.mp4", desenhar, len(quadros), fps / a.lento)
    saida.folha(pasta / "folha.png", desenhar, list(np.linspace(0, len(quadros) - 1, 6).astype(int)))
    print(f"{len(quadros)} quadros; saída em {pasta}")
    return res, rotacoes


if __name__ == "__main__":
    main()
