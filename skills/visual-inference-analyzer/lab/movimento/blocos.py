"""Rastreador para personagem de blocos (estilo Minecraft), que os modelos feitos para gente não enxergam. EXPERIMENTAL.

    pose ─► nosso boneco desenhado com as cores do vídeo ─► diferença para o quadro ─► ajusta a pose ─► repete

A forma das peças é conhecida, então não há o que adivinhar: procura-se o ângulo em que o desenho coincide com a imagem.
As cores de cada face são aprendidas do próprio vídeo. Funciona melhor com fundo liso ou de cor diferente da roupa.
O que uma peça tapa da outra continua sem ser visto: ali vale a pose vizinha. Braço que aponta para a câmera ou que muda de lugar
em um ou dois quadros pode ser perdido: confira a folha.
"""
import numpy as np
from PIL import Image, ImageDraw

import clipe as cl
import minecraft as mc

# peça pintada: (osso do boneco, origem, tamanho, cor). As divisões são as da roupa, não as das juntas.
PECAS = []
for _l, _x in (("d", 4.0), ("e", -8.0)):
    PECAS += [(f"braco_{_l}", (_x, 20, -2), (4, 4, 4), "camisa"), (f"braco_{_l}", (_x, 18, -2), (4, 2, 4), "pele"),
              (f"antebraco_{_l}", (_x, 12, -2), (4, 6, 4), "pele")]
for _l, _x in (("d", -0.1), ("e", -3.9)):
    PECAS += [(f"coxa_{_l}", (_x, 6, -2), (4, 6, 4), "calca"), (f"canela_{_l}", (_x, 2, -2), (4, 4, 4), "calca"),
              (f"canela_{_l}", (_x, 0, -2), (4, 2, 4), "sapato")]
PECAS += [("corpo", (-4, 13.5, -2), (8, 10.5, 4), "camisa"), ("corpo", (-4, 12, -2), (8, 1.5, 4), "calca"),
          ("cabeca", (-4, 24, -4), (8, 8, 8), "pele")]
FACES = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
NORMAIS = np.array(((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)), float)
_CANTOS = np.array([[i >> 2 & 1, i >> 1 & 1, i & 1] for i in range(8)], float)
_LOCAL = np.array([np.array(o) + np.array(t) * _CANTOS - mc.OSSOS[b][1] for b, o, t, _ in PECAS])
FUNDO = 255
TETO = 60.0               # diferença de cor a partir da qual um ponto já é "errado de todo" (reflexo, sujeira, pixel da textura)


class Camera:
    """virado (0 = de frente, 90 = anda para a direita da tela), inclina (para baixo), escala (pixels por pixel de bloco),
    centro do quadril na tela e distância (pixels de bloco; perto = mais perspectiva)."""

    def __init__(self, virado, inclina, distancia):
        import camera_jogo
        self.m, self.virado, self.inclina, self.distancia = camera_jogo.matriz(inclina, virado), virado, inclina, distancia

    def projetar(self, p, escala, x, y):
        q = (p - (0, 12, 0)) @ self.m.T
        k = escala * self.distancia / np.maximum(self.distancia - q[..., 2], 20.0)
        return np.stack((x + q[..., 0] * k, y - q[..., 1] * k, q[..., 2]), -1)


def desenhar(v, camera, escala, x, y, tamanho):
    """(mapa de peças: índice da peça × 6 + face, ou FUNDO) do boneco na pose `v`, sem altura automática: o quadril é o centro."""
    P = mc.montar(cl.para_rotacoes(v)[0])
    R = np.array([P[b][0] for b, *_ in PECAS])
    T = np.array([P[b][1] for b, *_ in PECAS])
    w = np.einsum("nij,nkj->nki", R, _LOCAL) + T[:, None]
    tela = camera.projetar(w, escala, x, y)
    n = np.einsum("nij,fj->nfi", R, NORMAIS)
    meio = w[:, np.array(FACES)].mean(2)
    olho = np.array([0, 12, 0]) + camera.m[2] * camera.distancia
    vista = np.einsum("nfi,nfi->nf", n, olho - meio) > 0
    lista = sorted((tela[i, list(FACES[f]), 2].mean(), i, f) for i, f in zip(*np.nonzero(vista)))
    im = Image.new("L", tamanho, FUNDO)
    d = ImageDraw.Draw(im)
    for _, i, f in lista:
        d.polygon([tuple(t) for t in tela[i, list(FACES[f]), :2]], fill=int(i * 6 + f))
    return np.asarray(im)


def sentir(a):
    """RGB → (matiz em três canais, claridade a um terço): textura e sombra mudam a claridade, e a peça continua a mesma."""
    l = a.mean(-1, keepdims=True)
    return np.concatenate((a - l, 0.35 * l), -1)


class Rastreador:
    """Ajusta a pose quadro a quadro. `livres` = [(junta, ângulo)] que podem mudar; o resto fica como em `inicio`."""

    def __init__(self, quadros, camera, livres, fundo, cores, passo_px=6):
        self.passo = passo_px
        self.q = [np.asarray(Image.fromarray(q).resize((q.shape[1] // passo_px, q.shape[0] // passo_px), Image.BOX), float) for q in quadros]
        self.camera, self.livres = camera, [cl.COLUNA[c] for c in livres]
        self.lim = np.array([cl.LIMITES[j.split("_")[0]][a] for j, a in livres], float)
        self.fundo = fundo                                     # função quadro → custo por ponto de ser fundo
        self.cor = np.zeros((FUNDO + 1, 3))
        for i, (*_, c) in enumerate(PECAS):
            for f in range(6):
                self.cor[i * 6 + f] = np.array(cores[c]) * (1.0 if f in (4, 5) else 0.85 if f in (0, 1) else 1.1 if f == 3 else 0.6)
        self.custo_fundo = [np.asarray(fundo(q)) for q in self.q]
        self.s, self.scor = [sentir(q) for q in self.q], sentir(self.cor)
        # de frente, dobrar para a frente só encurta o desenho: sem puxar para "em pé", perna esticada vira perna sentada
        raso = np.cos(np.radians(camera.virado)) ** 2
        puxa = {"coluna": (.004, .02), "cabeca": (.004, .006), "perna": (.0003, .005), "joelho": (.0003, .004), "braco": (0.0, .0015),
                "cotovelo": (0.0, .0005)}
        self.normal = np.array([(lambda p: p[0] + p[1] * raso)(puxa[j.split("_")[0]]) if a in ("frente", "inclina", "dobra") else
                                .002 if a == "gira" else .004 + .02 * (1 - raso) for j, a in livres])      # de lado, abrir e tombar é que não aparecem
        self.tamanho = (self.q[0].shape[1], self.q[0].shape[0])

    def mapa(self, z):
        v = np.zeros(len(cl.CURVAS))
        v[self.livres] = z[3:]
        return desenhar(v, self.camera, z[0], z[1], z[2], self.tamanho)

    def custo(self, k, z, antes=None, peso=None):
        m = self.mapa(z)
        dentro = m != FUNDO
        c = np.minimum(np.abs(self.s[k] - self.scor[m]).sum(2) * 0.55, TETO)
        # em "pontos errados por cada mil do corpo", para o freio pesar igual perto e longe
        total = np.where(dentro, c, self.custo_fundo[k]).sum() / ((z if antes is None else antes)[0] ** 2 * 12) + float((self.normal * z[3:] ** 2).sum())
        if antes is not None:
            total += float((((z - antes) * peso) ** 2).sum())
        return total

    def ajustar(self, k, z, antes=None, peso=None, passos=(12.0, 6.0, 3.0, 1.5)):
        """Busca por coordenada: cada número sobe ou desce enquanto o desenho melhora."""
        z = z.copy()
        melhor = self.custo(k, z, antes, peso)
        unidade = np.concatenate(((0.02 * z[0], 0.12 * z[0], 0.12 * z[0]), np.ones(len(z) - 3)))
        for p in passos:
            for _ in range(6):
                mudou = False
                for i in range(len(z)):
                    for s in (p, -p):
                        y = z.copy()
                        y[i] += s * unidade[i]
                        if i >= 3:
                            y[i] = np.clip(y[i], *self.lim[i - 3])
                        c = self.custo(k, y, antes, peso)
                        if c < melhor - 1e-4:
                            z, melhor, mudou = y, c, True
                            break
                if not mudou:
                    break
        return z, melhor

    def aprender_cores(self, ks, zs):
        """Cor de cada face = mediana do que ela cobre no vídeo."""
        soma = {}
        for k, z in zip(ks, zs):
            m = self.mapa(z)
            for i in np.unique(m):
                if i != FUNDO:
                    soma.setdefault(int(i), []).append(self.q[k][m == i])
        for i, x in soma.items():
            x = np.concatenate(x)
            if len(x) >= 30:
                self.cor[i] = np.median(x, 0)
        self.scor = sentir(self.cor)


CORES = {"camisa": (10, 115, 118), "calca": (50, 42, 120), "pele": (80, 110, 52), "sapato": (75, 75, 77)}
LIVRES = [("coluna", "inclina"), ("coluna", "tomba"), ("coluna", "gira"), ("cabeca", "inclina"), ("cabeca", "tomba"), ("cabeca", "gira"),
          *[(f"{j}_{l}", a) for l in "de" for j, a in (("braco", "frente"), ("braco", "abre"), ("braco", "gira"), ("cotovelo", "dobra"),
                                                      ("perna", "frente"), ("perna", "abre"), ("joelho", "dobra"))]]
# quanto custa mudar de um quadro para o outro (por grau ao quadrado): giro e abertura aparecem pouco, então mudam menos
FREIO = {"frente": .012, "abre": .03, "gira": .03, "dobra": .012, "inclina": .015, "tomba": .02}


def custo_de_fundo(cores=CORES, base=10.0, pele=44.0):
    """Função quadro → custo de chamar cada ponto de fundo: alto onde a cor é da roupa ou da pele.

    `pele` menor (uns 22) quando o cenário tem a cor da pele do personagem, como musgo atrás de um zumbi."""
    alvo = {n: np.array(c, float) for n, c in cores.items()}
    matiz = lambda a: a / np.maximum(a.sum(-1, keepdims=True), 30.0)

    def f(q):
        sat = (q.max(2) - q.min(2)) / np.maximum(q.max(2), 25)
        perto = lambda n: np.clip(1 - np.abs(matiz(q) - matiz(alvo[n])).sum(2) / 0.22, 0, 1) * np.clip(sat / 0.35, 0, 1)
        return base + np.maximum(46 * np.maximum(perto("camisa"), perto("calca")), pele * perto("pele"))
    return f


def seguir(quadros, partida, virado, topo, pe, x, inclina=0.0, distancia=120.0, cores=CORES, livres=LIVRES, pose=None, passo_px=6, pele=44.0, avisar=print):
    """(curvas (F, CURVAS), relato, função que desenha a conferência).

    `partida` = quadro em que a pessoa deu a caixa do personagem: `topo` da cabeça, `pe` e `x` do quadril, em pixels do vídeo;
    `virado` como em Camera. `pose` = {(junta, ângulo): graus} de partida, quando ele não está parado de braços soltos."""
    F = len(quadros)
    escala = (pe - topo) / 32 / passo_px
    z = np.concatenate(([escala, x / passo_px, pe / passo_px - 12 * escala], np.array([(pose or {}).get(c, 0.0) for c in livres], float)))
    fundo = custo_de_fundo(cores, pele=pele)
    freio = np.array([FREIO[a] for _, a in livres])
    perto = np.concatenate(([3.0, .05, .05], 0.15 * freio))              # a pose dada puxa um pouco: evita trocar o tronco de lugar
    melhor = None
    for v in (virado - 12, virado, virado + 12):                      # a pessoa dá o lado de olho; aqui se afina
        r = Rastreador(quadros[partida:partida + 1], Camera(v, inclina, distancia), livres, fundo, cores, passo_px)
        y, c = r.ajustar(0, z, z, perto, passos=(8, 4, 2))
        y, c = r.ajustar(0, y, z, perto, passos=(16, 6, 2))
        if melhor is None or c < melhor[0]:
            melhor = (c, v, y)
    _, v, z = melhor
    r = Rastreador(quadros, Camera(v, inclina, distancia), livres, fundo, cores, passo_px)
    for _ in range(2):
        r.aprender_cores([partida], [z])
        z, _ = r.ajustar(partida, z, z, perto, passos=(8, 4, 2))
    peso = np.concatenate(([6.0, .15, .15], freio))
    Z = {partida: z}
    for s in (1, -1):
        for k in range(partida + s, F if s > 0 else -1, s):
            a, b = Z[k - s], Z.get(k - 2 * s, Z[k - s])
            y = a + 0.5 * (a - b)
            y[3:] = np.clip(y[3:], r.lim[:, 0], r.lim[:, 1])
            Z[k], _ = r.ajustar(k, y, y, peso, passos=(10, 4, 1.5))
    Z = np.array([Z[k] for k in range(F)])
    curvas = np.zeros((F, len(cl.CURVAS)))
    curvas[:, r.livres] = Z[:, 3:]
    acordo = np.array([_acordo(r, k, Z[k]) for k in range(F)])
    avisar(f"virado {v:.0f}°, acordo mediano {np.median(acordo):.0%}, pior {acordo.min():.0%}")

    def conferir(k):
        m, a = r.mapa(Z[k]), r.q[k].astype(np.uint8)
        b = r.cor[m]
        b[m == FUNDO] = a[m == FUNDO] * 0.35
        return Image.fromarray(np.concatenate([a, b.clip(0, 255).astype(np.uint8)], 1))
    return curvas, {"virado": float(v), "acordo": acordo, "Z": Z}, conferir


def _acordo(r, k, z):
    """De 0 a 1, a pior das três cores: onde o desenho põe camisa, calça e pele, o vídeo tem a mesma cor, e vice-versa?

    A média das três enganava: com tronco e pernas certos ela dava 84% mesmo com a cabeça desenhada no peito."""
    m = r.mapa(z)
    nomes = np.array([c for *_, c in PECAS] + [""])
    quem = np.where(m == FUNDO, len(PECAS), m // 6)
    notas = []
    for c in ("camisa", "calca", "pele"):
        ref = sentir(np.median(np.array([r.cor[i * 6 + f] for i, n in enumerate(nomes[:-1]) if n == c for f in (1, 4)]), 0))
        no_video = (np.abs(r.s[k][..., :3] - ref[:3]).sum(2) < 42) & (r.custo_fundo[k] > 22)
        no_desenho = nomes[quem] == c
        perto = no_desenho | (no_video & _vizinho(m != FUNDO, 4))
        notas.append((no_desenho & no_video).sum() / max(perto.sum(), 1))
    return float(min(notas))


def _vizinho(m, n):
    """`m` alargada em `n` pontos."""
    for _ in range(n):
        m = m | np.roll(m, 1, 0) | np.roll(m, -1, 0) | np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


def confianca(rel):
    """(pesos para o clipe, avisos) do relato de `seguir`."""
    avisos, pesos = [f"acordo com o vídeo: {np.median(rel['acordo']):.0%} (pior quadro {rel['acordo'].min():.0%})"], None
    if abs(np.cos(np.radians(rel["virado"]))) > 0.8:
        # a perna que avança só encurta o desenho: não há o que medir, e perna inventada é pior que perna parada
        pesos = {f"{j}_{l}": np.zeros(len(rel["acordo"])) for j in ("perna", "joelho") for l in "de"}
        avisos.append("filmado de frente: as pernas ficaram neutras, e o quanto tronco e braços vão para a frente é estimativa fraca")
    return pesos, avisos
